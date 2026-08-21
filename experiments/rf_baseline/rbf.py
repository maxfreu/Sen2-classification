"""Radial basis function interpolation of irregular satellite time series.

Follows the approach of the FORCE toolbox' time series interpolation (TSI): an ensemble of
Gaussian kernels of different widths is evaluated at every target date, and the kernels are
combined weighted by how much data each of them actually saw. Wide kernels therefore carry
the estimate in periods with sparse observations, while narrow kernels dominate where the
time series is dense.

Checked against FORCE's own implementation, `src/modules/higher-level/interpolate-hl.c`: sigma
enters the Gaussian directly as a standard deviation (the docs' "full-width-at-half-maximum"
wording notwithstanding), the cutoff determines `max_ce` and `max_w` the same way, and the
kernels are combined the same way.

`/home/max/dr/extract_sentinel_pixels/rbf_interp.jl` sketches the same algorithm, but it was
never tested and its accumulators are allocated outside the loop over target dates and never
reset, so weights bleed from one target date into all following ones. FORCE resets them per
interpolation date (`sum_yw[k] = sum_w[k] = 0.0`), so this is an artefact of that port. This
module is written from the algorithm rather than ported from it, and `reference_interpolate`
exists to check the fast implementation against an obvious one.
"""

import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id

# Gaussian widths (days) and kernel cutoff recommended by the FORCE docs.
SIGMAS = (8.0, 16.0, 32.0)
CUTOFF = 0.995


def build_kernel_tables(sigmas=SIGMAS, cutoff=CUTOFF):
    """Discretize the Gaussian kernels on a daily grid.

    The kernels are symmetric, so only the non-negative half is tabulated: `kernel[k, dt]`
    holds the weight for a temporal distance of `dt` days.

    `cutoff` says which share of the Gaussian to retain, so `max_ce[k]` is the largest
    distance whose one-sided cumulative weight still fits in `cutoff / 2`, and observations
    further away than that are ignored. `max_w[k]` is the total weight of a fully populated
    kernel; dividing by it puts kernels of different widths on a common scale so they can be
    combined by data availability.

    Returns:
        kernel: float64 array (n_kernels, max(max_ce) + 1) of weights.
        max_ce: int64 array, per-kernel cutoff distance in days.
        max_w: float64 array, per-kernel weight sum of a fully populated kernel.
    """
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if sigmas.ndim != 1 or len(sigmas) == 0:
        raise ValueError("sigmas must be a non-empty 1d sequence")
    if not (0.0 < cutoff < 1.0):
        raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")

    dt = np.arange(int(np.ceil(6 * sigmas.max())) + 1)
    max_ce = np.empty(len(sigmas), dtype=np.int64)
    max_w = np.empty(len(sigmas), dtype=np.float64)
    weights = []
    for k, sigma in enumerate(sigmas):
        w = np.exp(-0.5 * (dt / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
        significant = np.flatnonzero(np.cumsum(w) <= cutoff / 2.0)
        # A kernel narrower than a day can exceed the cutoff at dt = 0 already; keep that
        # single bin rather than producing an empty kernel.
        max_ce[k] = significant[-1] if len(significant) else 0
        max_w[k] = 2.0 * np.cumsum(w)[max_ce[k]]
        weights.append(w)

    kernel = np.ascontiguousarray(np.stack(weights)[:, : max_ce.max() + 1])
    return kernel, max_ce, max_w


@njit(cache=True, parallel=True)
def _interpolate_groups(days, values, offsets, targets, kernel, max_ce, max_w, buf_yw, buf_w, out):
    n_groups = offsets.shape[0] - 1
    n_kernels = kernel.shape[0]
    n_bands = values.shape[1]
    n_targets = targets.shape[0]

    ce_max = 0
    for k in range(n_kernels):
        if max_ce[k] > ce_max:
            ce_max = max_ce[k]

    for g in prange(n_groups):
        thread = get_thread_id()
        sum_yw = buf_yw[thread]
        sum_w = buf_w[thread]
        start = offsets[g]
        stop = offsets[g + 1]

        # Targets ascend, so the left edge of the widest window only ever moves forward.
        left = start
        for ti in range(n_targets):
            target = targets[ti]
            for k in range(n_kernels):
                sum_w[k] = 0.0
                for b in range(n_bands):
                    sum_yw[k, b] = 0.0

            while left < stop and target - days[left] > ce_max:
                left += 1

            i = left
            while i < stop and days[i] - target <= ce_max:
                dt = days[i] - target
                if dt < 0:
                    dt = -dt
                for k in range(n_kernels):
                    if dt <= max_ce[k]:
                        w = kernel[k, dt]
                        sum_w[k] += w
                        for b in range(n_bands):
                            sum_yw[k, b] += w * values[i, b]
                i += 1

            for b in range(n_bands):
                num = 0.0
                den = 0.0
                for k in range(n_kernels):
                    if sum_w[k] > 0.0:
                        num += sum_yw[k, b] / max_w[k]
                        den += sum_w[k] / max_w[k]
                out[g, ti, b] = num / den if den > 0.0 else np.nan


def interpolate_groups(days, values, offsets, targets, sigmas=SIGMAS, cutoff=CUTOFF, out=None):
    """Interpolate many time series onto a common grid of target dates.

    All series live in one pair of flat arrays: `days[offsets[g]:offsets[g + 1]]` and the
    matching rows of `values` are series `g`, and each series must be sorted by day.
    Target dates must ascend. Both are expressed in the same unit, days since some epoch.

    Target dates with no observation inside any kernel window come out as NaN.

    Args:
        days: int64 array (n_observations,), ascending within each group.
        values: float32 array (n_observations, n_bands), finite.
        offsets: int64 array (n_groups + 1,), group boundaries into `days` / `values`.
        targets: int64 array (n_targets,), ascending.
        sigmas: Gaussian widths in days.
        cutoff: share of each Gaussian to retain, see `build_kernel_tables`.
        out: optional preallocated float32 array (n_groups, n_targets, n_bands).

    Returns:
        float32 array (n_groups, n_targets, n_bands).
    """
    days = np.ascontiguousarray(days, dtype=np.int64)
    values = np.ascontiguousarray(values, dtype=np.float32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    targets = np.ascontiguousarray(targets, dtype=np.int64)

    if values.ndim != 2:
        raise ValueError("values must be 2d (n_observations, n_bands)")
    if len(days) != len(values):
        raise ValueError(f"days and values disagree: {len(days)} vs {len(values)}")
    if offsets[0] != 0 or offsets[-1] != len(days):
        raise ValueError("offsets must start at 0 and end at len(days)")
    if np.any(np.diff(targets) <= 0):
        raise ValueError("targets must be strictly ascending")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite; filter nodata before interpolating")

    kernel, max_ce, max_w = build_kernel_tables(sigmas, cutoff)
    n_groups = len(offsets) - 1
    n_bands = values.shape[1]

    if out is None:
        out = np.empty((n_groups, len(targets), n_bands), dtype=np.float32)
    n_threads = get_num_threads()
    buf_yw = np.zeros((n_threads, len(max_ce), n_bands), dtype=np.float64)
    buf_w = np.zeros((n_threads, len(max_ce)), dtype=np.float64)

    _interpolate_groups(days, values, offsets, targets, kernel, max_ce, max_w, buf_yw, buf_w, out)
    return out


def reference_interpolate(days, values, targets, sigmas=SIGMAS, cutoff=CUTOFF):
    """Slow, deliberately obvious version of `interpolate_groups` for a single series.

    Evaluates the Gaussians directly instead of looking them up in the discretized table, so
    it also validates the table itself. Only used by the tests.
    """
    kernel, max_ce, max_w = build_kernel_tables(sigmas, cutoff)
    days = np.asarray(days, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    out = np.full((len(targets), values.shape[1]), np.nan, dtype=np.float32)

    for ti, target in enumerate(targets):
        num = np.zeros(values.shape[1])
        den = 0.0
        for k, sigma in enumerate(sigmas):
            dt = days - target
            inside = np.abs(dt) <= max_ce[k]
            if not inside.any():
                continue
            w = np.exp(-0.5 * (dt[inside] / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
            num += (values[inside] * w[:, None]).sum(axis=0) / max_w[k]
            den += w.sum() / max_w[k]
        if den > 0.0:
            out[ti] = num / den
    return out
