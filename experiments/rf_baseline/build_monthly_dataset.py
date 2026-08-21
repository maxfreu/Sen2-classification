"""Build a monthly, RBF-interpolated version of the S2GNFI dataset.

Every pixel's irregular Sentinel-2 time series is interpolated onto the 15th of each month
between 2015 and 2022, so that models which cannot digest irregular sequences (random
forests, gradient boosting) can be trained on the same observations as the GRU.

Observation filtering mirrors `sen2classification.datasets.InMemoryTimeSeriesDataset` exactly
(quality mask, disturbance handling, spruce continuity), with one addition: implausible
reflectances are dropped, because the RBF would otherwise smear nodata fill values across
neighbouring months.

Run with

    pixi run python -m experiments.rf_baseline.build_monthly_dataset [--smoke]
"""

import argparse
import datetime
import time

import duckdb
import numpy as np
import pandas as pd

from experiments.rf_baseline.rbf import CUTOFF, SIGMAS, interpolate_groups

SOURCE = "/home/max/dr/extract_sentinel_pixels/datasets/S2GNFI_V1.parquet"
DESTINATION = "output/rf_baseline/S2GNFI_monthly_rbf.parquet"

EPOCH = datetime.date(2015, 1, 1)
YEARS = tuple(range(2015, 2023))
MONTHS = tuple(range(1, 13))
DAY_OF_MONTH = 15

# FORCE quality bits NODATA|CLOUD_BUFFER|CLOUD_OPAQUE|CLOUD_CIRRUS|CLOUD_SHADOW, as used by
# the GRU runs (configs/14_classes.yaml: quality_mask: 31).
QUALITY_MASK = 31

# Plausible range for FORCE surface reflectance (scaled by 10000). Nodata fill sits near
# -10000 and survives the quality mask in ~0.3% of the rows; a handful of observations also
# overshoot far beyond the reflectance range. Both would corrupt the interpolation.
REFLECTANCE_MIN = -1000
REFLECTANCE_MAX = 16000

N_BANDS = 10
BAND_COLUMNS = [f"b{i + 1:02d}" for i in range(N_BANDS)]

QUERY = f"""
WITH quality_filtered AS (
    SELECT
        tnr,
        tree_id,
        species,
        is_pure,
        boa,
        cast(extract(year from to_timestamp(time)) AS integer) AS year,
        cast(date_diff('day', DATE '{EPOCH}', cast(to_timestamp(time) AS DATE)) AS integer) AS dse,
        CASE WHEN disturbance_year < 2011 THEN 9999 ELSE disturbance_year END AS disturbance_year,
        present_2022
    FROM '{{source}}'
    WHERE (qai & {QUALITY_MASK}) = 0 {{extra_filter}}
)
SELECT tnr, tree_id, species, is_pure, boa, year, dse
FROM quality_filtered
WHERE year < disturbance_year                      -- drop observations after a disturbance
  AND disturbance_year NOT BETWEEN 2011 AND 2014   -- drop plots disturbed before the imagery
  AND (species != 10 OR present_2022 = 1)          -- spruce must still stand in 2022
"""


def target_days():
    """Days since the epoch for the 15th of every month in the covered period."""
    days = [(datetime.date(year, month, DAY_OF_MONTH) - EPOCH).days
            for year in YEARS for month in MONTHS]
    return np.array(days, dtype=np.int64)


def read_observations(source, extra_filter="", chunk_vectors=400):
    """Stream the filtered observations into flat numpy arrays.

    The source parquet is a single row group, so predicate pushdown cannot skip anything and
    the whole file is scanned once. Fetching in chunks keeps the decoded blobs from piling up
    as python objects.

    Returns a dict of column name -> numpy array, unsorted.
    """
    connection = duckdb.connect(config={"threads": 16, "memory_limit": "48GB"})
    connection.execute(QUERY.format(source=source, extra_filter=extra_filter))

    columns = {name: [] for name in ("tnr", "tree_id", "species", "is_pure", "year", "dse")}
    boa_chunks = []
    n_raw = 0
    n_implausible = 0

    while True:
        chunk = connection.fetch_df_chunk(chunk_vectors)
        if chunk.empty:
            break

        boa = np.frombuffer(b"".join(chunk["boa"].to_list()), dtype="<i2").reshape(-1, N_BANDS)
        plausible = ((boa.min(axis=1) > REFLECTANCE_MIN) & (boa.max(axis=1) < REFLECTANCE_MAX))
        n_raw += len(chunk)
        n_implausible += len(chunk) - int(plausible.sum())

        boa_chunks.append(boa[plausible].astype(np.float32))
        for name, values in columns.items():
            values.append(chunk[name].to_numpy()[plausible])

    connection.close()

    data = {name: np.concatenate(values) for name, values in columns.items()}
    data["boa"] = np.concatenate(boa_chunks)
    print(f"  read {n_raw:,} quality-filtered observations, "
          f"dropped {n_implausible:,} implausible ones ({n_implausible / max(n_raw, 1):.3%})")
    return data


def group_by_pixel(data):
    """Sort observations by pixel and date and return the per-pixel group boundaries."""
    order = np.lexsort((data["dse"], data["tree_id"]))
    data = {name: values[order] for name, values in data.items()}

    tree_id = data["tree_id"]
    boundaries = np.flatnonzero(tree_id[1:] != tree_id[:-1]) + 1
    offsets = np.concatenate(([0], boundaries, [len(tree_id)])).astype(np.int64)
    return data, offsets


def count_observations_per_year(year, offsets, n_groups):
    """Raw observations each pixel has in each calendar year, shape (n_groups, len(YEARS))."""
    group_index = np.repeat(np.arange(n_groups, dtype=np.int64), np.diff(offsets))
    flat = group_index * len(YEARS) + (year.astype(np.int64) - YEARS[0])
    counts = np.bincount(flat, minlength=n_groups * len(YEARS))
    return counts.reshape(n_groups, len(YEARS)).astype(np.int16)


def to_long_frame(interpolated, n_obs, data, offsets):
    """Turn the (n_pixels, n_months, n_bands) cube into one row per pixel, year and month.

    Pixel-years without a single raw observation are dropped; the remaining ones keep all
    twelve months, so every pixel-year is a dense block of twelve rows.
    """
    n_groups = len(offsets) - 1
    first_row = offsets[:-1]
    cube = interpolated.reshape(n_groups, len(YEARS), len(MONTHS), N_BANDS)

    observed = n_obs > 0
    pixel_index, year_index = np.nonzero(observed)
    n_samples = len(pixel_index)
    print(f"  {n_samples:,} pixel-years with at least one observation")

    bands = cube[pixel_index, year_index].reshape(n_samples * len(MONTHS), N_BANDS)
    valid_months = np.count_nonzero(~np.isnan(cube[pixel_index, year_index]).any(axis=2), axis=1)

    per_month = lambda values: np.repeat(values, len(MONTHS))
    frame = {
        "tnr": per_month(data["tnr"][first_row][pixel_index]),
        "tree_id": per_month(data["tree_id"][first_row][pixel_index]),
        "species": per_month(data["species"][first_row][pixel_index]),
        "is_pure": per_month(data["is_pure"][first_row][pixel_index]),
        "year": per_month((year_index + YEARS[0]).astype(np.int16)),
        "month": np.tile(np.array(MONTHS, dtype=np.int8), n_samples),
        "n_obs": per_month(n_obs[pixel_index, year_index]),
        "n_valid_months": per_month(valid_months.astype(np.int8)),
    }
    frame.update({name: bands[:, i] for i, name in enumerate(BAND_COLUMNS)})
    return pd.DataFrame(frame)


def report_smoke(monthly, data, offsets, interpolated):
    """Print a few sanity numbers so the interpolation can be eyeballed before the full run."""
    print("\n--- smoke report ---")
    nan_share = monthly[BAND_COLUMNS[0]].isna().to_numpy()
    by_month = pd.DataFrame({"month": monthly["month"], "nan": nan_share}).groupby("month")["nan"].mean()
    print("NaN share per month:")
    print("  " + "  ".join(f"{m:02d}:{v:.1%}" for m, v in by_month.items()))

    valid = monthly.dropna(subset=BAND_COLUMNS)
    print("interpolated band means:", valid[BAND_COLUMNS].mean().round(1).to_list())
    print("expected (statistics_223_g-5k): [284.1, 458.0, 372.1, 733.1, 1843.5, 2250.9, "
          "2402.8, 2530.4, 1321.5, 691.4]")

    # NDVI seasonality of a broadleaf versus a conifer pixel, 2020.
    red, nir = BAND_COLUMNS[2], BAND_COLUMNS[6]
    for label, species in (("beech", 100), ("spruce", 10)):
        subset = monthly[(monthly.species == species) & (monthly.year == 2020)]
        if subset.empty:
            continue
        pixel = subset[subset.tree_id == subset.tree_id.iloc[0]].sort_values("month")
        ndvi = (pixel[nir] - pixel[red]) / (pixel[nir] + pixel[red])
        print(f"{label:>7} pixel {pixel.tree_id.iloc[0]} NDVI 2020: "
              + " ".join(f"{v:.2f}" if np.isfinite(v) else "  na" for v in ndvi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--smoke", action="store_true",
                        help="run on 1/512 of the tracts and print diagnostics instead of writing")
    args = parser.parse_args()

    extra_filter = "AND tnr % 512 = 0" if args.smoke else ""
    started = time.time()

    print(f"reading {args.source}")
    data = read_observations(args.source, extra_filter)
    data, offsets = group_by_pixel(data)
    n_groups = len(offsets) - 1
    print(f"  {len(data['dse']):,} observations for {n_groups:,} pixels "
          f"({time.time() - started:.0f}s)")

    print(f"interpolating onto day {DAY_OF_MONTH} of every month "
          f"{YEARS[0]}-{YEARS[-1]} (sigmas {SIGMAS}, cutoff {CUTOFF})")
    interpolation_started = time.time()
    interpolated = interpolate_groups(data["dse"], data["boa"], offsets, target_days(),
                                      sigmas=SIGMAS, cutoff=CUTOFF)
    print(f"  done in {time.time() - interpolation_started:.0f}s, "
          f"{np.isnan(interpolated[:, :, 0]).mean():.1%} of pixel-months without data")

    n_obs = count_observations_per_year(data["year"], offsets, n_groups)
    monthly = to_long_frame(interpolated, n_obs, data, offsets)

    if args.smoke:
        report_smoke(monthly, data, offsets, interpolated)
        return

    print(f"writing {len(monthly):,} rows to {args.destination}")
    connection = duckdb.connect(config={"threads": 16, "memory_limit": "48GB"})
    connection.register("monthly", monthly)
    connection.execute(f"""
        COPY (SELECT * FROM monthly ORDER BY tree_id, year, month)
        TO '{args.destination}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)
    """)
    connection.close()
    print(f"total {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
