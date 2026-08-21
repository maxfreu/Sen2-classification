"""Cross-check `rbf.py` against the Julia formulation of the same algorithm.

`extract_sentinel_pixels/rbf_interp.jl` was never run. `rbf_reference.jl` next to this file
keeps its structure but resets the weight accumulators for every interpolation date, which
the original does not do. This script feeds both implementations the same series and compares
them, and it also shows what the missing reset costs.

Needs Julia on the PATH; skips itself otherwise.

Run with

    pixi run python -m experiments.rf_baseline.check_against_julia
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np

from experiments.rf_baseline.rbf import interpolate_groups

NODATA = -9999.0
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rbf_reference.jl")


def unreset_accumulators(source):
    """Undo the fix, reproducing the accumulator handling of the original Julia code."""
    fixed = """        t_left = ones(Int, rbf.nk)

        for (ti, interp_day) in enumerate(interp_days)
            sum_yw = zeros(Float64, rbf.nk)   # reset per interpolation date (bug fix)
            sum_w = zeros(Float64, rbf.nk)
"""
    original = """        t_left = ones(Int, rbf.nk)
        sum_yw = zeros(Float64, rbf.nk)
        sum_w = zeros(Float64, rbf.nk)

        for (ti, interp_day) in enumerate(interp_days)
"""
    if fixed not in source:
        raise RuntimeError("rbf_reference.jl no longer contains the passage to revert")
    return source.replace(fixed, original)


def run_julia(script, directory):
    subprocess.run(["julia", script, directory], check=True, capture_output=True, text=True)
    return np.loadtxt(os.path.join(directory, "rbf_julia_out.csv"))


def main():
    if shutil.which("julia") is None:
        print("julia not on PATH, skipping the cross-check")
        return

    rng = np.random.default_rng(7)
    days = np.sort(rng.choice(np.arange(0, 2900), size=250, replace=False))
    values = 3000 + 2000 * np.sin(2 * np.pi * days / 365.25) + rng.normal(0, 150, len(days))
    targets = np.arange(30, 2880, 16)

    with tempfile.TemporaryDirectory() as directory:
        np.savetxt(os.path.join(directory, "rbf_input.csv"), np.c_[days, values], fmt="%d,%.10f")
        np.savetxt(os.path.join(directory, "rbf_targets.csv"), targets, fmt="%d")

        julia = run_julia(REFERENCE, directory)

        unfixed = os.path.join(directory, "rbf_reference_unfixed.jl")
        with open(REFERENCE) as handle:
            open(unfixed, "w").write(unreset_accumulators(handle.read()))
        julia_original = run_julia(unfixed, directory)

    offsets = np.array([0, len(days)], dtype=np.int64)
    mine = interpolate_groups(days, values.astype(np.float32)[:, None], offsets, targets)[0, :, 0]

    missing = julia == NODATA
    assert np.array_equal(missing, np.isnan(mine)), "the two disagree about where data is missing"
    shared = ~missing
    deviation = np.abs(mine[shared] - julia[shared]).max()
    print(f"{len(targets)} interpolation dates, {int(missing.sum())} without data in both")
    print(f"largest deviation from the Julia formulation: {deviation:.2e} "
          f"(observations range {values.min():.0f} to {values.max():.0f})")
    assert deviation < 1e-2, "implementations disagree beyond float32 rounding"

    drift = np.abs(julia - julia_original).max()
    print(f"without the per-date reset the Julia code deviates by up to {drift:.0f}; "
          f"its last values flatten to {julia_original[-3:].round(0)} instead of "
          f"{julia[-3:].round(0)}, because weights accumulate across interpolation dates")
    print("\ncross-check passed")


if __name__ == "__main__":
    main()
