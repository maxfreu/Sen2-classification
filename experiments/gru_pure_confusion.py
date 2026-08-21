"""Pure-stand confusion matrices for the temporal-CV GRU runs.

The GRU evaluations of the temporal scheme only stored all-stands confusion matrices, but
the per-tree predictions were saved alongside them. This rebuilds the matrices restricted
to pure stands (`is_pure=1`, joined per tree from the main parquet) without re-running any
checkpoints, and writes them next to the existing ones as
`cm_S2GNFI_seq_len={n}_year={year}_pure.csv` (same sklearn convention: references in rows,
classes.txt order).

    pixi run python -m experiments.gru_pure_confusion
"""

import os
import sqlite3

import duckdb
import numpy as np

MAIN_DATASET = "/home/max/dr/extract_sentinel_pixels/datasets/S2GNFI_V1.parquet"
YEARS = (2021, 2022)
N_FOLDS = 5

RUNS = {
    "output/final_temporal_cv_GRU/time_encoding={variant}_cross_val={fold}":
        (("doy", "absolute", "none"), 64),
    "output/gru_monthly_unified_temporal_GRU/time_encoding={variant}_cross_val={fold}":
        (("doy", "none"), 12),
    # the ladder runs (no augmentations / the ablation's positive set)
    "output/final_temporal_cv_noaug_GRU/time_encoding={variant}_cross_val={fold}":
        (("doy", "absolute", "none"), 64),
    "output/final_temporal_cv_posaug_GRU/time_encoding={variant}_cross_val={fold}":
        (("doy",), 64),
    "output/gru_monthly_unified_temporal_noaug_GRU/time_encoding={variant}_cross_val={fold}":
        (("none",), 12),
}


def main():
    pure = dict(duckdb.execute(
        f"""SELECT tree_id, any_value(is_pure) FROM '{MAIN_DATASET}'
            GROUP BY tree_id HAVING count(DISTINCT is_pure) = 1""").fetchall())

    for pattern, (variants, seq_len) in RUNS.items():
        for variant in variants:
            for fold in range(N_FOLDS):
                run = pattern.format(variant=variant, fold=fold)
                classes = [line.strip().split(",")[1]
                           for line in open(os.path.join(run, "classes.txt"))
                           if line.strip()]
                index = {c: i for i, c in enumerate(classes)}
                for year in YEARS:
                    prefix = os.path.join(run, "eval", f"prediction_seq_len={seq_len}")
                    with sqlite3.connect(f"{prefix}_year={year}.sqlite") as con:
                        rows = con.execute(
                            "SELECT tree_id, y_true, y_pred FROM val").fetchall()
                    matrix = np.zeros((len(classes), len(classes)), dtype=int)
                    for tree_id, y_true, y_pred in rows:
                        if pure[tree_id]:
                            matrix[index[y_true], index[y_pred]] += 1
                    destination = os.path.join(
                        run, "eval", f"cm_S2GNFI_seq_len={seq_len}_year={year}_pure.csv")
                    np.savetxt(destination, matrix, delimiter=",", fmt="%d")
                    accuracy = matrix.trace() / matrix.sum()
                    print(f"{destination}: n={matrix.sum()} ({len(rows)} total), "
                          f"acc={accuracy:.4f}")


if __name__ == "__main__":
    main()
