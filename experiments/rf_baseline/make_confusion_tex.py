"""Write cross validated confusion matrices as LaTeX tables.

Reproduces the layout of `confmat_s2gnfi_all_stands.tex` / `confmat_s2gnfi_pure_stands.tex`,
which were made from the GRU runs: rows are predictions, columns are references, counts are
summed over the five folds, and the reported percentages come from that summed matrix while
the uncertainties describe the spread between folds.

User's accuracy is the row-wise precision, producer's accuracy the column-wise recall, and
both carry the sample standard deviation over the five folds. The F1 uncertainty follows from
those two by Gaussian error propagation, since F1 is a function of both.

`--check` regenerates the GRU tables from `output/final_cross_validation_GRU` and compares
them against the checked-in examples, which is how the conventions above were pinned down.

Run with

    pixi run python -m experiments.rf_baseline.make_confusion_tex --check
    pixi run python -m experiments.rf_baseline.make_confusion_tex --model HGBT --label boosting
"""

import argparse
import difflib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_YEAR = 2022
N_FOLDS = 5

# Presentation order and captions: broadleaves before conifers, background first.
LAYOUT = [("BG", "Backgr."), ("AL", "Alder"), ("ASH", "Ash"), ("BE", "Beech"), ("BI", "Birch"),
          ("MA", "Maple"), ("OA", "Oak"), ("OD", "O. brdl."), ("DG", "Dgl. fir"), ("FIR", "Fir"),
          ("LA", "Larch"), ("PI", "Pine"), ("SP", "Spruce")]


def rates(matrix):
    """User's and producer's accuracy in percent, for a prediction-by-reference matrix."""
    diagonal = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=1)
    referenced = matrix.sum(axis=0)
    users = np.divide(diagonal, predicted, out=np.zeros_like(diagonal), where=predicted > 0)
    producers = np.divide(diagonal, referenced, out=np.zeros_like(diagonal), where=referenced > 0)
    return users * 100, producers * 100


def build_table(fold_matrices):
    """Render the LaTeX table for a list of per-fold prediction-by-reference matrices."""
    pooled = sum(fold_matrices)
    users, producers = rates(pooled)
    total = users + producers
    f1 = np.divide(2 * users * producers, total, out=np.zeros_like(users), where=total > 0)

    per_fold = np.array([rates(matrix) for matrix in fold_matrices])
    users_sd, producers_sd = per_fold[:, 0].std(axis=0, ddof=1), per_fold[:, 1].std(axis=0, ddof=1)
    # F1 = 2up/(u+p), so dF1/du = 2p^2/(u+p)^2 and dF1/dp = 2u^2/(u+p)^2.
    squared = np.where(total > 0, total, 1.0) ** 2
    f1_sd = np.hypot(2 * producers**2 / squared * users_sd, 2 * users**2 / squared * producers_sd)

    accuracies = np.array([np.trace(m) / m.sum() * 100 for m in fold_matrices])
    overall = np.trace(pooled) / pooled.sum() * 100

    names = [name for _, name in LAYOUT]
    header = (["Prediction"] + [f"\\rotatebox{{0}}{{{name}}}" for name in names]
              + ["Total", "\\shortstack{User's\\\\acc.}",
                 "\\shortstack{Producer's\\\\acc.}", "$F_1$"])
    body = []
    for i, name in enumerate(names):
        body.append([name] + [f"{int(v)}" for v in pooled[i]] + [f"{int(pooled[i].sum())}"]
                    + [f"{value:.1f} $\\pm$ {deviation:.1f}"
                       for value, deviation in ((users[i], users_sd[i]),
                                                (producers[i], producers_sd[i]),
                                                (f1[i], f1_sd[i]))])
    footer = (["Total"] + [f"{int(v)}" for v in pooled.sum(axis=0)] + [f"{int(pooled.sum())}"]
              + [f"\\multicolumn{{3}}{{r}}{{Overall acc.: {overall:.1f} $\\pm$ "
                 f"{accuracies.std(ddof=1):.1f}}}"])

    # Pad every column to its widest entry. The footer's spanning cell stays unpadded, so it
    # takes part in the alignment only through the count columns it does not cover.
    counted = len(LAYOUT) + 2
    widths = [max(len(row[column]) for row in [header] + body + [footer[:counted]])
              for column in range(counted)]
    widths += [max(len(row[column]) for row in [header] + body)
               for column in range(counted, len(header))]

    def render(row):
        return " & ".join(cell.ljust(width) for cell, width in zip(row, widths))

    lines = [
        "\\begingroup",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l | " + " ".join("r" * len(LAYOUT)) + "| r | c c c}",
        " " * widths[0] + " & \\multicolumn{13}{c}{Reference} & " + " " * 20
        + " & \\multicolumn{3}{c}{} \\\\",
        render(header) + " \\\\",
        "\\hline",
    ]
    lines += [render(row) + " \\\\" for row in body]
    lines.append("\\hline")
    lines.append(render(footer[:counted]) + " & " + footer[counted] + " \\\\")
    lines += ["\\end{tabular}", "\\endgroup", ""]
    return "\n".join(lines)


def read_fold_matrices(pattern, classes_pattern, subset, folds=N_FOLDS, merge=None):
    """Load per-fold confusion matrices and bring them into the layout's class order.

    The stored matrices follow sklearn's convention with references in rows; the tables put
    predictions in rows, so they are transposed here.
    """
    matrices = []
    for fold in range(folds):
        classes = [line.strip().split(",")[1]
                   for line in open(classes_pattern.format(fold=fold)) if line.strip()]
        matrix = np.loadtxt(pattern.format(fold=fold, subset=subset), delimiter=",")
        if merge is not None:
            source, target = classes.index(merge[0]), classes.index(merge[1])
            matrix = matrix.copy()
            matrix[target] += matrix[source]
            matrix[:, target] += matrix[:, source]
            keep = [i for i in range(len(classes)) if i != source]
            matrix, classes = matrix[np.ix_(keep, keep)], [classes[i] for i in keep]
        order = [classes.index(code) for code, _ in LAYOUT]
        matrices.append(matrix[np.ix_(order, order)].T)
    return matrices


def check_against_examples():
    """Regenerate the GRU tables and compare them with the checked-in examples."""
    failures = 0
    for subset, filename in (("all", "confmat_s2gnfi_all_stands.tex"),
                             ("pure", "confmat_s2gnfi_pure_stands.tex")):
        example = os.path.join(HERE, filename)
        if subset == "pure":
            print(f"{filename}: no per-fold pure-stand matrices stored for the GRU, skipping")
            continue
        matrices = read_fold_matrices(
            "output/final_cross_validation_GRU/cross_val={fold}/eval/cm_S2GNFI_seq_len=64.csv",
            "output/final_cross_validation_GRU/cross_val={fold}/classes.txt",
            subset, merge=("OC", "SP"))
        generated = build_table(matrices)
        expected = open(example).read()
        if generated == expected:
            print(f"{filename}: reproduced exactly")
        else:
            failures += 1
            print(f"{filename}: differs")
            for line in list(difflib.unified_diff(expected.splitlines(), generated.splitlines(),
                                                  "example", "generated", lineterm=""))[:20]:
                print("   " + line)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="regenerate the GRU tables and diff them against the examples")
    parser.add_argument("--model", default="HGBT")
    parser.add_argument("--label", default="boosting", help="suffix for the output filenames")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    args = parser.parse_args()

    if args.check:
        raise SystemExit(check_against_examples())

    run = f"output/final_cross_validation_{args.model}/cross_val={{fold}}"
    for subset, stands in (("all", "all_stands"), ("pure", "pure_stands")):
        matrices = read_fold_matrices(
            run + f"/eval/cm_S2GNFI_rf_{EVAL_YEAR}_{{subset}}.csv",
            run + "/classes.txt", subset, folds=args.folds)
        destination = os.path.join(HERE, f"confmat_s2gnfi_{stands}_{args.label}.tex")
        with open(destination, "w") as handle:
            handle.write(build_table(matrices))
        pooled = sum(matrices)
        print(f"wrote {destination} "
              f"({int(pooled.sum()):,} samples, overall acc {np.trace(pooled) / pooled.sum():.4f})")


if __name__ == "__main__":
    main()
