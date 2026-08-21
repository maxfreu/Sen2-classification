"""Overall accuracy restricted to samples whose reference is a tree species.

Background pixels are a third of the validation data and are easy, so they lift every overall
accuracy. This drops them from the reference but keeps background among the possible
predictions, so a tree misclassified as background still counts as an error.

The recurrent model stores no per-fold confusion matrix for pure stands, so its matrices are
rebuilt from the per-fold prediction dumps joined with the purity flag of the source dataset.
That reconstruction reproduces both checked-in LaTeX tables exactly, which is asserted here.

Run with

    pixi run python -m experiments.rf_baseline.tree_only_accuracy
"""

import sqlite3

import duckdb
import numpy as np
import pandas as pd

SOURCE = "/home/max/dr/extract_sentinel_pixels/datasets/S2GNFI_V1.parquet"
GRU_RUNS = "output/final_cross_validation_GRU/cross_val={fold}"
BOOSTING_RUNS = "output/final_cross_validation_HGBT/cross_val={fold}"
EVAL_YEAR = 2022
N_FOLDS = 5

# The 13 classes in the order of the baseline's classes.txt, i.e. after merging OC into SP.
CLASSES = ["AL", "ASH", "BE", "BG", "BI", "DG", "FIR", "LA", "MA", "OA", "OD", "PI", "SP"]
BACKGROUND = "BG"


def tree_accuracy(matrix, classes=CLASSES):
    """Accuracy over the rows that are not background, with all prediction columns kept."""
    trees = [i for i, name in enumerate(classes) if name != BACKGROUND]
    return np.diag(matrix)[trees].sum() / matrix[trees].sum()


def purity_flags():
    frame = duckdb.connect().execute(f"SELECT DISTINCT tree_id, is_pure FROM '{SOURCE}'").df()
    return dict(zip(frame.tree_id.to_numpy(), frame.is_pure.to_numpy()))


def gru_fold_matrices(folds=N_FOLDS):
    """Rebuild reference-by-prediction matrices per fold from the stored predictions."""
    pure = purity_flags()
    index = {name: i for i, name in enumerate(CLASSES)}
    everything, pure_only = [], []
    for fold in range(folds):
        run = GRU_RUNS.format(fold=fold)
        with sqlite3.connect(f"{run}/eval/prediction_seq_len=64_year={EVAL_YEAR}.sqlite") as db:
            frame = pd.read_sql("SELECT tree_id, y_true, y_pred FROM val", db)
        frame["y_true"] = frame.y_true.replace("OC", "SP")
        frame["y_pred"] = frame.y_pred.replace("OC", "SP")
        subsets = (frame, frame[[bool(pure[t]) for t in frame.tree_id]])
        for target, subset in zip((everything, pure_only), subsets):
            matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
            np.add.at(matrix, ([index[t] for t in subset.y_true],
                               [index[p] for p in subset.y_pred]), 1)
            target.append(matrix)
    return {"all": everything, "pure": pure_only}


def baseline_fold_matrices(runs=BOOSTING_RUNS, folds=N_FOLDS):
    return {subset: [np.loadtxt(runs.format(fold=fold)
                                + f"/eval/cm_S2GNFI_rf_{EVAL_YEAR}_{subset}.csv", delimiter=",")
                     for fold in range(folds)]
            for subset in ("all", "pure")}


def main():
    models = {"GRU": gru_fold_matrices(), "boosting": baseline_fold_matrices()}

    # The rebuilt GRU matrices must agree with the published tables.
    for subset, samples, accuracy in (("all", 395169, 75.8), ("pure", 149240, 96.5)):
        pooled = sum(models["GRU"][subset])
        assert pooled.sum() == samples, f"{subset}: {pooled.sum()} samples, expected {samples}"
        assert round(np.trace(pooled) / pooled.sum() * 100, 1) == accuracy
    print("rebuilt GRU matrices reproduce both published tables\n")

    print(f"{'stands':<7} {'model':<9} {'tree-only acc.':>15} {'overall acc.':>13} {'reference':>11}")
    for subset in ("all", "pure"):
        for name, matrices in models.items():
            folds = matrices[subset]
            pooled = sum(folds)
            spread = np.array([tree_accuracy(m) * 100 for m in folds]).std(ddof=1)
            trees = [i for i, c in enumerate(CLASSES) if c != BACKGROUND]
            print(f"{subset:<7} {name:<9} {tree_accuracy(pooled) * 100:>9.1f} $\\pm$ {spread:.1f} "
                  f"{np.trace(pooled) / pooled.sum() * 100:>12.1f} {int(pooled[trees].sum()):>11,}")


if __name__ == "__main__":
    main()
