import os
import yaml
import duckdb
from sen2classification.utils import k_fold_generator_list
from experiments.train_and_validate import train_and_validate, load_data


def get_tnrs(rows,
             input_filepath="/home/max/dr/extract_sentinel_pixels/datasets/S2GNFI_V1.parquet",
             tile_file="/home/max/dr/Sen2-classification/CV_grid.sqlite"
             ):
    rows = tuple(rows)
    duckdb.load_extension("spatial")
    result = duckdb.sql(f"""
    WITH tract_positions_wgs84 AS (
        WITH ranked AS (
            SELECT tnr, x_wgs84, y_wgs84,
                   ROW_NUMBER() OVER (PARTITION BY tnr) AS rn
            FROM '{input_filepath}'
            WHERE X_WGS84 not NULL and Y_WGS84 not NULL
        )
        SELECT tnr, x_wgs84, y_wgs84
        FROM ranked
        WHERE rn = 1
    ),
    transformed AS (
        SELECT 
            tnr,
            ST_Transform(ST_Point(x_wgs84, y_wgs84), 'EPSG:4326', 'EPSG:3035', xy:= true) AS geom_3035
        FROM tract_positions_wgs84
    ),
    indexed_tiles AS (
        SELECT
            ROW_NUMBER() OVER () - 1 AS index,
            st_geomfromwkb(geometry) AS geometry
        FROM sqlite_scan('{tile_file}', cv_grid)
    )
    SELECT
        transformed.tnr
    FROM transformed
    JOIN indexed_tiles ON ST_Within(transformed.geom_3035, indexed_tiles.geometry)
    WHERE indexed_tiles.index IN {rows}
    ORDER BY transformed.tnr;
    """).df().tnr.to_numpy()
    return list(result)


def save_tnrs(rows,
              output_file,
              input_filepath="/home/max/dr/extract_sentinel_pixels/datasets/S2GNFI_V1.parquet",
              tile_file="/home/max/dr/Sen2-classification/CV_grid.sqlite",
              ):
    rows = tuple(rows)
    duckdb.load_extension("spatial")
    tnrs = duckdb.sql(f"""
    WITH tract_positions_wgs84 AS (
        WITH ranked AS (
            SELECT tnr, x_wgs84, y_wgs84,
                   ROW_NUMBER() OVER (PARTITION BY tnr) AS rn
            FROM '{input_filepath}'
            WHERE X_WGS84 not NULL and Y_WGS84 not NULL
        )
        SELECT tnr, x_wgs84, y_wgs84
        FROM ranked
        WHERE rn = 1
    ),
    transformed AS (
        SELECT 
            tnr,
            ST_Transform(ST_Point(x_wgs84, y_wgs84), 'EPSG:4326', 'EPSG:3035', xy:= true) AS geom_3035
        FROM tract_positions_wgs84
    ),
    indexed_tiles AS (
        SELECT
            ROW_NUMBER() OVER () - 1 AS index,
            st_geomfromwkb(geometry) AS geometry
        FROM sqlite_scan('{tile_file}', cv_grid)
    )
    SELECT
        transformed.tnr,
        transformed.geom_3035 as geometry
    FROM transformed
    JOIN indexed_tiles ON ST_Within(transformed.geom_3035, indexed_tiles.geometry)
    WHERE indexed_tiles.index IN {rows}
    ORDER BY transformed.tnr
    """)

    duckdb.execute(f"""
        COPY tnrs TO '{output_file}'
        WITH (FORMAT gdal, DRIVER 'SQLite')
    """)
    return


with open("/home/max/dr/Sen2-classification/configs/14_classes.yaml") as f:
    dataconfig = yaml.safe_load(f)["data"]

with open(f"/home/max/dr/Sen2-classification/configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

logdir = "output"
experiment_name = "final_final_cross_validation"
model_config = "configs/gru_best.yaml"
num_folds = 5
gen = k_fold_generator_list(range(53), num_folds, test_fraction=0.2)

i = 0
for j in range(int(os.environ["SLURM_ARRAY_TASK_ID"])):
    train_tiles, val_tiles = next(gen)
    i = j

save_tnrs(train_tiles, f"tnrs_train_{i}.sqlite")
save_tnrs(val_tiles, f"tnrs_val_{i}.sqlite")

exit()

data, dataconfig = load_data(overwrite_args={
    "mean": norm_config["mean"],
    "stddev": norm_config["stddev"],
    "train_ids": list(train_indices),
    "val_ids": list(val_indices),
})

version = f"cross_val={i}"

train_and_validate(
    model_config,
    data,
    dataconfig | {"normalization": "223_g-5k"},
    logdir,
    experiment_name=experiment_name,
    version=version,
    experiment_file=__file__,
    trainer_extra_args={"max_steps": 120000},
    model_extra_args={
        "num_classes": data.num_classes,
        "classes": data.classes,
        },
    val_return_mode="single",
)
