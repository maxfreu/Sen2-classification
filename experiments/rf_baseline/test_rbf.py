"""Self-tests for the RBF interpolator. Run with

    pixi run python -m experiments.rf_baseline.test_rbf
"""

import numpy as np

from experiments.rf_baseline.rbf import (
    CUTOFF,
    SIGMAS,
    build_kernel_tables,
    interpolate_groups,
    reference_interpolate,
)


def single_series(days, values, targets, **kwargs):
    """Run the fast implementation on one series."""
    offsets = np.array([0, len(days)], dtype=np.int64)
    return interpolate_groups(days, values, offsets, targets, **kwargs)[0]


def test_kernel_tables():
    kernel, max_ce, max_w = build_kernel_tables()
    print(f"  sigmas {SIGMAS}, cutoff {CUTOFF}")
    for sigma, ce, w in zip(SIGMAS, max_ce, max_w):
        print(f"    sigma={sigma:5.1f}  window=+-{ce:3d} days ({ce / sigma:.2f} sigma)  max_w={w:.4f}")

    assert np.all(np.diff(max_ce) > 0), "wider kernels must reach further"
    assert np.all(max_w <= CUTOFF), "retained weight must not exceed the cutoff"
    assert np.all(max_w > CUTOFF - 0.05), "retained weight should be close to the cutoff"
    # The tabulated kernel is a Gaussian evaluated on whole days.
    for k, sigma in enumerate(SIGMAS):
        dt = np.arange(kernel.shape[1])
        expected = np.exp(-0.5 * (dt / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        assert np.allclose(kernel[k], expected)
    assert np.all(kernel[:, 0] == kernel.max(axis=1)), "kernels peak at dt=0"


def test_matches_reference():
    """The fast implementation must agree with the obvious one on random series."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(200):
        n_obs = int(rng.integers(1, 300))
        days = np.sort(rng.choice(np.arange(0, 2900), size=n_obs, replace=False)).astype(np.int64)
        values = rng.uniform(-500, 9000, size=(n_obs, 4)).astype(np.float32)
        targets = np.sort(rng.choice(np.arange(0, 2900), size=40, replace=False)).astype(np.int64)

        fast = single_series(days, values, targets)
        slow = reference_interpolate(days, values, targets)

        assert np.array_equal(np.isnan(fast), np.isnan(slow)), f"NaN pattern differs (trial {trial})"
        both = ~np.isnan(fast)
        if both.any():
            worst = max(worst, np.abs(fast[both] - slow[both]).max())
            # All kernel weights are positive, so every output is a convex combination of
            # observations and can never leave their range.
            assert fast[both].min() >= values.min() - 1e-3, f"undershoot (trial {trial})"
            assert fast[both].max() <= values.max() + 1e-3, f"overshoot (trial {trial})"
        assert np.allclose(fast, slow, rtol=1e-4, atol=1e-2, equal_nan=True), f"trial {trial}"
    print(f"  200 random series, largest deviation from reference: {worst:.2e}")


def test_constant_signal():
    """A constant series must be reproduced exactly, whatever the sampling."""
    rng = np.random.default_rng(1)
    days = np.sort(rng.choice(np.arange(0, 1000), size=60, replace=False)).astype(np.int64)
    values = np.full((len(days), 3), 1234.5, dtype=np.float32)
    targets = np.arange(100, 900, 30, dtype=np.int64)

    out = single_series(days, values, targets)
    assert not np.isnan(out).any(), "dense sampling should leave no gaps"
    assert np.allclose(out, 1234.5, rtol=1e-5), out[:3]
    print(f"  constant 1234.5 recovered, max error {np.abs(out - 1234.5).max():.2e}")


def analytic_attenuation(period, step):
    """Amplitude damping a smoothing kernel ensemble applies to a sinusoid.

    Averaging a sinusoid against a symmetric kernel keeps its phase and scales its amplitude
    by the kernel's weighted mean of cos(2*pi*dt/period); the sine part cancels by symmetry.
    Kernels are combined exactly as in the interpolator, weighted by `sum_w / max_w`.
    Assumes the target date sits on the sampling grid and far enough from the series ends
    that every kernel is fully populated.
    """
    kernel, max_ce, max_w = build_kernel_tables()
    num = 0.0
    den = 0.0
    for k in range(len(max_ce)):
        dt = np.arange(-max_ce[k], max_ce[k] + 1)
        dt = dt[dt % step == 0]
        w = kernel[k][np.abs(dt)]
        num += (w * np.cos(2 * np.pi * dt / period)).sum() / max_w[k]
        den += w.sum() / max_w[k]
    return num / den


def test_seasonal_signal():
    """An annual cycle must come out phase-true, smoothed by exactly the predicted amount.

    The kernel ensemble reaches +-75 days, so it necessarily damps an annual signal. What
    matters is that the damping is the one the kernels imply and that nothing else moves.
    """
    period = 365.25
    for step in (1, 10):
        days = np.arange(0, 1100, step, dtype=np.int64)
        values = np.cos(2 * np.pi * days / period)[:, None].astype(np.float32)
        targets = np.arange(120, 1000, 30, dtype=np.int64)

        out = single_series(days, values, targets)[:, 0]
        truth = np.cos(2 * np.pi * targets / period)
        attenuation = analytic_attenuation(period, step)
        error = np.abs(out - attenuation * truth).max()
        print(f"  cosine sampled every {step:2d} days: amplitude retained {attenuation:.4f}, "
              f"deviation from prediction {error:.2e}")

        assert error < 1e-3, f"step {step}: deviation {error} from the predicted response"
        assert np.corrcoef(out, truth)[0, 1] > 0.999, f"step {step}: signal shape not preserved"
        assert np.abs(out).max() <= 1.0, "smoothing must not amplify"


def test_edge_cases():
    kernel, max_ce, max_w = build_kernel_tables()
    reach = int(max_ce.max())
    targets = np.array([0, 500, 1000], dtype=np.int64)

    # An empty series yields all NaN, and must not disturb its neighbours.
    days = np.array([500, 1000], dtype=np.int64)
    values = np.array([[7.0], [9.0]], dtype=np.float32)
    offsets = np.array([0, 0, 2, 2], dtype=np.int64)
    out = interpolate_groups(days, values, offsets, targets)
    assert np.isnan(out[0]).all(), "empty group must be all NaN"
    assert np.isnan(out[2]).all(), "empty trailing group must be all NaN"
    assert np.allclose(out[1, 1, 0], 7.0) and np.allclose(out[1, 2, 0], 9.0)

    # A single observation is returned as-is wherever it is in reach, NaN beyond.
    days = np.array([500], dtype=np.int64)
    values = np.array([[42.0]], dtype=np.float32)
    out = single_series(days, values, targets)
    assert np.isnan(out[0, 0]) and np.isnan(out[2, 0]), "targets beyond the widest window are NaN"
    assert np.allclose(out[1, 0], 42.0), out[1, 0]

    # An observation exactly at the cutoff distance still counts, one day further does not.
    for offset, expect_nan in ((reach, False), (reach + 1, True)):
        days = np.array([500 + offset], dtype=np.int64)
        out = single_series(days, values, np.array([500], dtype=np.int64))
        assert np.isnan(out[0, 0]) == expect_nan, f"boundary at dt={offset} handled wrongly"
    print(f"  empty / single-observation / boundary (+-{reach} days) cases behave")


def test_grouping_is_independent():
    """Interpolating series together must give the same result as one at a time."""
    rng = np.random.default_rng(2)
    days, values, offsets = [], [], [0]
    for _ in range(25):
        n_obs = int(rng.integers(5, 120))
        d = np.sort(rng.choice(np.arange(0, 2900), size=n_obs, replace=False))
        days.append(d)
        values.append(rng.uniform(0, 5000, size=(n_obs, 10)))
        offsets.append(offsets[-1] + n_obs)

    targets = np.arange(50, 2900, 30, dtype=np.int64)
    together = interpolate_groups(
        np.concatenate(days), np.concatenate(values).astype(np.float32),
        np.array(offsets, dtype=np.int64), targets)
    for g, (d, v) in enumerate(zip(days, values)):
        alone = single_series(d, v.astype(np.float32), targets)
        assert np.allclose(together[g], alone, equal_nan=True), f"group {g} depends on its neighbours"
    print(f"  {len(days)} series give identical results batched and individually")


def test_nodata_is_rejected():
    days = np.array([0, 10], dtype=np.int64)
    values = np.array([[1.0], [np.nan]], dtype=np.float32)
    try:
        single_series(days, values, np.array([5], dtype=np.int64))
    except ValueError:
        print("  non-finite input is rejected")
        return
    raise AssertionError("non-finite values should have been rejected")


def main():
    for test in (test_kernel_tables, test_matches_reference, test_constant_signal,
                 test_seasonal_signal, test_edge_cases, test_grouping_is_independent,
                 test_nodata_is_rejected):
        print(f"{test.__name__}:")
        test()
    print("\nall RBF tests passed")


if __name__ == "__main__":
    main()
