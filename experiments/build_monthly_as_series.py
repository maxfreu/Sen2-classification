"""Convert the monthly RBF dataset into the main parquet's observation schema.

Lets `InMemoryTimeSeriesDataset` ingest the monthly grid directly, so the monthly GRU can
train through the standard datamodule (same year sampling, same radiometric augmentations,
same disturbance/present filters as the full-series pipeline). Each valid month becomes one
"observation" dated the 15th: bands packed into the little-endian int16 `boa` blob,
`qai=0`, and `disturbance_year`/`present_2022` joined per tree from the main parquet. NaN
months are dropped; `n_obs`/`n_valid_months` are carried along so the monthly protocol
filters can go into the training `where` clause.

    pixi run python -m experiments.build_monthly_as_series \
        --monthly output/rf_baseline/S2GNFI_monthly_rbf.parquet \
        --main /tmp/S2GNFI_V1.parquet \
        --out output/rf_baseline/S2GNFI_monthly_as_series.parquet
"""

import argparse

import duckdb

N_BANDS = 10


def band_hex(column):
    """Little-endian int16 hex encoding of one band value."""
    integer = f"(CAST(round({column}) AS INTEGER) & 65535)"
    return f"format('{{:02x}}{{:02x}}', {integer} & 255, {integer} >> 8)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly", required=True)
    parser.add_argument("--main", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    con = duckdb.connect(config={"threads": 8, "memory_limit": "48GB"})

    inconsistent = con.execute(f"""
        SELECT count(*) FROM (
            SELECT tree_id FROM '{args.main}'
            GROUP BY tree_id
            HAVING count(DISTINCT disturbance_year) > 1 OR count(DISTINCT present_2022) > 1
        )""").fetchone()[0]
    if inconsistent:
        raise RuntimeError(f"{inconsistent} trees with non-constant disturbance/present flags")

    bands = [f"m.b{i + 1:02d}" for i in range(N_BANDS)]
    boa_expression = "from_hex(" + " || ".join(band_hex(b) for b in bands) + ")"
    nan_filter = " AND ".join(f"NOT isnan({b})" for b in bands)
    out_of_range = con.execute(f"""
        SELECT count(*) FROM '{args.monthly}' m
        WHERE ({nan_filter}) AND ({" OR ".join(
            f"round({b}) < -32768 OR round({b}) > 32767" for b in bands)})
    """).fetchone()[0]
    if out_of_range:
        raise RuntimeError(f"{out_of_range} band values outside int16 range")

    con.execute(f"""
        COPY (
            SELECT m.tree_id, m.tnr, m.species, m.is_pure, m.n_obs, m.n_valid_months,
                   CAST(0 AS INTEGER) AS qai,
                   CAST(dayofyear(make_date(m.year, m.month, 15)) AS INTEGER) AS doy,
                   CAST(epoch(make_date(m.year, m.month, 15)) AS INTEGER) AS time,
                   t.disturbance_year, t.present_2022,
                   {boa_expression} AS boa
            FROM '{args.monthly}' m
            JOIN (SELECT tree_id, any_value(disturbance_year) AS disturbance_year,
                         any_value(present_2022) AS present_2022
                  FROM '{args.main}' GROUP BY tree_id) t USING (tree_id)
            WHERE {nan_filter}
            ORDER BY m.tree_id, m.year, m.month
        ) TO '{args.out}' (FORMAT parquet)
    """)
    count, blob_bytes = con.execute(
        f"SELECT count(*), max(octet_length(boa)) FROM '{args.out}'").fetchone()
    con.close()
    if blob_bytes != 2 * N_BANDS:
        raise RuntimeError(f"boa blob has {blob_bytes} bytes, expected {2 * N_BANDS}")
    print(f"wrote {args.out} ({count:,} monthly observations)")


if __name__ == "__main__":
    main()
