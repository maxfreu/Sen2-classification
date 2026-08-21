"""Compare the random forest baseline against the GRU on the 2022 validation data.

The GRU run stores the confusion matrix of its last validation year, 2022, over its original
14 classes. Folding its "other conifer" row and column into spruce puts it on the same 13
classes as the random forest, so both can be scored the same way.

The two numbers are close but not exactly like for like: the GRU saw every validation pixel
with at least one observation in 2022, while the random forest additionally requires ten of
the twelve months to be interpolable. Folding a class into another after the fact also helps
the GRU slightly, because its confusions between spruce and other conifer become correct.

Run with

    pixi run python -m experiments.rf_baseline.compare_to_gru
"""

import argparse
import os

import numpy as np

GRU_RUN = "output/final_cross_validation_GRU/cross_val=0"
RF_RUN = "output/final_cross_validation_RF/cross_val=0"
EVAL_YEAR = 2022


def read_classes(run):
    with open(os.path.join(run, "classes.txt")) as handle:
        return [line.strip().split(",")[1] for line in handle if line.strip()]


def merge_class(matrix, classes, source, target):
    """Fold one class of a confusion matrix into another."""
    i, j = classes.index(source), classes.index(target)
    matrix = matrix.copy()
    matrix[j] += matrix[i]
    matrix[:, j] += matrix[:, i]
    keep = [k for k in range(len(classes)) if k != i]
    return matrix[np.ix_(keep, keep)], [classes[k] for k in keep]


def scores(matrix):
    """Accuracy and per-class precision / recall / F1 from a confusion matrix."""
    true_positive = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    recall = np.divide(true_positive, actual, out=np.zeros_like(true_positive), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator > 0)
    return {
        "accuracy": true_positive.sum() / matrix.sum(),
        "precision": precision, "recall": recall, "f1": f1, "support": actual,
        "macro": (precision.mean(), recall.mean(), f1.mean()),
        "weighted": tuple(float((x * actual).sum() / actual.sum()) for x in (precision, recall, f1)),
    }


def accuracy_without(matrix, classes, excluded):
    """Accuracy over the samples that do not truly belong to `excluded`.

    Non-forest background pixels make up a third of the validation data and are easy, so they
    flatter every model; this is the same accuracy with them taken out of the reference.
    """
    keep = [i for i, name in enumerate(classes) if name != excluded]
    return np.diag(matrix)[keep].sum() / matrix[keep].sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RF_RUN, help="directory of the run to compare")
    parser.add_argument("--label", default="random forest")
    parser.add_argument("--subset", default="all", choices=("all", "pure"))
    args = parser.parse_args()

    gru_classes = read_classes(GRU_RUN)
    gru_matrix = np.loadtxt(os.path.join(GRU_RUN, "eval", "cm_S2GNFI_seq_len=64.csv"), delimiter=",")
    gru_matrix, gru_classes = merge_class(gru_matrix, gru_classes, "OC", "SP")

    classes = read_classes(args.run)
    matrix = np.loadtxt(os.path.join(args.run, "eval",
                                     f"cm_S2GNFI_rf_{EVAL_YEAR}_{args.subset}.csv"), delimiter=",")
    if classes != gru_classes:
        raise RuntimeError(f"class sets differ: {classes} vs {gru_classes}")

    gru, other = scores(gru_matrix), scores(matrix)

    print(f"Validation year {EVAL_YEAR}, {args.subset} plots, {len(classes)} classes "
          f"(GRU's OC folded into SP)")
    if args.subset != "all":
        print(f"NOTE: the GRU run only stored a confusion matrix over all plots, so its column\n"
              f"      below still covers all {int(gru_matrix.sum()):,} plots and is NOT comparable\n"
              f"      to the {args.subset}-plot column.")
    print()
    print(f"{'':<20} {'GRU':>14} {args.label:>14}")
    print(f"{'samples':<20} {int(gru_matrix.sum()):>14,} {int(matrix.sum()):>14,}")
    print(f"{'accuracy':<20} {gru['accuracy']:>14.4f} {other['accuracy']:>14.4f}")
    print(f"{'accuracy without BG':<20} "
          f"{accuracy_without(gru_matrix, classes, 'BG'):>14.4f} "
          f"{accuracy_without(matrix, classes, 'BG'):>14.4f}")
    for average in ("macro", "weighted"):
        for i, name in enumerate(("precision", "recall", "f1")):
            print(f"{average + ' ' + name:<20} {gru[average][i]:>14.4f} {other[average][i]:>14.4f}")

    print(f"\nper-class F1{'':>14}{'support':>10}")
    print(f"{'class':>6} {'GRU':>8} {args.label[:8]:>8} {'delta':>8} {'GRU':>9} {'other':>9}")
    for i, name in enumerate(classes):
        print(f"{name:>6} {gru['f1'][i]:>8.4f} {other['f1'][i]:>8.4f} "
              f"{other['f1'][i] - gru['f1'][i]:>+8.4f} {int(gru['support'][i]):>9,} "
              f"{int(other['support'][i]):>9,}")


if __name__ == "__main__":
    main()
