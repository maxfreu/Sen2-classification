"""Collect the temporal-CV runs and write the LaTeX tables for the report.

Aggregates the six models of the time-encoding report rerun under the combined scheme
(5-fold tract CV + temporal split, train <2021, validate 2021-2022):

  - GRU full series, doy/absolute/none  (output/final_temporal_cv_GRU)
  - GRU monthly, doy/none               (output/gru_monthly_temporal_GRU)
  - gradient boosting, monthly          (output/temporal_HGBT)

Writes per-model pooled 2022 confusion tables (all stands for every model, pure stands
for the monthly models; OC merged into SP as in the 13-class table convention) plus a
machine-readable summary of per-fold accuracies to output/temporal_scheme_report/.

    pixi run python -m experiments.summarize_temporal_cv
"""

import json
import os

import numpy as np
import yaml

from experiments.rf_baseline.make_confusion_tex import LAYOUT, build_table

OUTDIR = "output/temporal_scheme_report"
EVAL_YEARS = (2021, 2022)
N_FOLDS = 5

MODELS = {
    # the GRU pure-stand matrices are rebuilt from the stored per-tree predictions by
    # experiments.gru_pure_confusion (is_pure joined from the main parquet)
    "full_doy": {
        "run": "output/final_temporal_cv_GRU/time_encoding=doy_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt", "subsets": ("all", "pure"),
    },
    "full_absolute": {
        "run": "output/final_temporal_cv_GRU/time_encoding=absolute_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt", "subsets": ("all", "pure"),
    },
    "full_none": {
        "run": "output/final_temporal_cv_GRU/time_encoding=none_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt", "subsets": ("all", "pure"),
    },
    # unified monthly runs: standard pipeline on the converted monthly parquet, so
    # sampling, filters and (radiometric) augmentations match the full series
    "monthly_doy": {
        "run": "output/gru_monthly_unified_temporal_GRU/time_encoding=doy_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=12_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=12_year={year}_pure.csv",
        "classes": "classes.txt", "subsets": ("all", "pure"),
    },
    "monthly_none": {
        "run": "output/gru_monthly_unified_temporal_GRU/time_encoding=none_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=12_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=12_year={year}_pure.csv",
        "classes": "classes.txt", "subsets": ("all", "pure"),
    },
    "hgbt": {
        "run": "output/temporal_HGBT/cross_val={fold}",
        "cm": "eval/cm_S2GNFI_present_{year}_{subset}.csv",
        "classes": "config.yaml", "subsets": ("all", "pure"),
    },
}


def load_classes(run, source):
    path = os.path.join(run, source)
    if source == "classes.txt":
        return [line.strip().split(",")[1] for line in open(path) if line.strip()]
    with open(path) as handle:
        return yaml.safe_load(handle)["data"]["classes"]


def load_matrix(spec, fold, year, subset):
    """Pooled-layout matrix (predictions in rows, LAYOUT order, OC merged into SP)."""
    run = spec["run"].format(fold=fold)
    classes = load_classes(run, spec["classes"])
    pattern = spec["cm_pure"] if subset == "pure" and "cm_pure" in spec else spec["cm"]
    path = os.path.join(run, pattern.format(year=year, subset=subset))
    matrix = np.loadtxt(path, delimiter=",")
    if "OC" in classes:
        source, target = classes.index("OC"), classes.index("SP")
        matrix[target] += matrix[source]
        matrix[:, target] += matrix[:, source]
        keep = [i for i in range(len(classes)) if i != source]
        matrix = matrix[np.ix_(keep, keep)]
        classes = [classes[i] for i in keep]
    order = [classes.index(code) for code, _ in LAYOUT]
    return matrix[np.ix_(order, order)].T  # stored sklearn-style: references in rows


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    summary = {}
    for name, spec in MODELS.items():
        folds = [f for f in range(N_FOLDS)
                 if os.path.exists(os.path.join(
                     spec["run"].format(fold=f),
                     spec["cm"].format(year=2022, subset="all")))]
        if not folds:
            print(f"{name}: no folds finished yet, skipping")
            continue
        if len(folds) < N_FOLDS:
            print(f"[WARNING] {name}: only folds {folds} finished")

        summary[name] = {"folds": folds}
        for year in EVAL_YEARS:
            matrices = [load_matrix(spec, f, year, "all") for f in folds]
            accs = [float(np.trace(m) / m.sum()) for m in matrices]
            summary[name][f"acc_{year}"] = accs
            if year == 2022:
                for subset in spec["subsets"]:
                    matrices = [load_matrix(spec, f, year, subset) for f in folds]
                    if subset != "all":
                        summary[name][f"acc_{year}_{subset}"] = [
                            float(np.trace(m) / m.sum()) for m in matrices]
                    destination = os.path.join(OUTDIR, f"confmat_{name}_{subset}.tex")
                    with open(destination, "w") as handle:
                        handle.write(build_table(matrices))
                    print(f"wrote {destination}")
        accs = np.array(summary[name]["acc_2022"]) * 100
        print(f"{name}: 2022 acc {accs.mean():.2f} +- {accs.std(ddof=1):.2f} "
              f"({len(folds)} folds)")

    with open(os.path.join(OUTDIR, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    complete = {n: v for n, v in summary.items() if len(v["folds"]) == N_FOLDS}
    pairs = [("full_doy", "full_none"), ("full_absolute", "full_doy"),
             ("monthly_doy", "monthly_none"), ("full_doy", "monthly_doy"),
             ("monthly_doy", "hgbt")]
    print("\npaired fold differences, 2022 (mean +- sd of per-fold difference):")
    for a, b in pairs:
        if a in complete and b in complete:
            diff = (np.array(complete[a]["acc_2022"])
                    - np.array(complete[b]["acc_2022"])) * 100
            print(f"  {a} - {b}: {diff.mean():+.2f} +- {diff.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
