"""Collect the ladder runs and write the LaTeX tables for the ladder report.

The ladder isolates one modelling choice per step, all under the temporal CV scheme
(5 tract folds, train <2021, validate 2021-2022 present-filtered, S2GNFI). All rungs are
augmentation-free except the last:

  hgbt            gradient boosting, monthly features       (output/temporal_HGBT)
  monthly_none    GRU, monthly grid, no time encoding       (gru_monthly_unified_temporal_noaug_GRU)
  full_none       GRU, full series, no time encoding        (final_temporal_cv_noaug_GRU)
  full_absolute   GRU, full series, absolute encoding       (final_temporal_cv_noaug_GRU)
  full_doy        GRU, full series, doy encoding            (final_temporal_cv_noaug_GRU)
  full_doy_aug    + the ablation's positive augmentations   (final_temporal_cv_posaug_GRU)

Writes pooled 2022 confusion tables (all and pure stands) and summary.json to
output/ladder_report/, and prints the rung-to-rung paired fold differences.

    pixi run python -m experiments.summarize_ladder
"""

import json
import os

import numpy as np

from experiments.rf_baseline.make_confusion_tex import build_table
from experiments.summarize_temporal_cv import load_matrix

OUTDIR = "output/ladder_report"
EVAL_YEARS = (2021, 2022)
N_FOLDS = 5

MODELS = {
    "hgbt": {
        "run": "output/temporal_HGBT/cross_val={fold}",
        "cm": "eval/cm_S2GNFI_present_{year}_{subset}.csv",
        "classes": "config.yaml",
    },
    "monthly_none": {
        "run": "output/gru_monthly_unified_temporal_noaug_GRU/time_encoding=none_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=12_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=12_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    "full_none": {
        "run": "output/final_temporal_cv_noaug_GRU/time_encoding=none_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    "full_absolute": {
        "run": "output/final_temporal_cv_noaug_GRU/time_encoding=absolute_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    "full_doy": {
        "run": "output/final_temporal_cv_noaug_GRU/time_encoding=doy_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    "full_doy_aug": {
        "run": "output/final_temporal_cv_posaug_GRU/time_encoding=doy_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    # context rows, not ladder rungs: the temporal-scheme-report runs with the historic
    # augmentation recipes (full default recipe / radiometric only)
    "full_doy_defaultaug": {
        "run": "output/final_temporal_cv_GRU/time_encoding=doy_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=64_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=64_year={year}_pure.csv",
        "classes": "classes.txt",
    },
    "monthly_none_radiometric": {
        "run": "output/gru_monthly_unified_temporal_GRU/time_encoding=none_cross_val={fold}",
        "cm": "eval/cm_S2GNFI_seq_len=12_year={year}.csv",
        "cm_pure": "eval/cm_S2GNFI_seq_len=12_year={year}_pure.csv",
        "classes": "classes.txt",
    },
}

RUNGS = ["hgbt", "monthly_none", "full_none", "full_absolute", "full_doy",
         "full_doy_aug"]
PAIRS = [("monthly_none", "hgbt"), ("full_none", "monthly_none"),
         ("full_absolute", "full_none"), ("full_doy", "full_absolute"),
         ("full_doy", "full_none"), ("full_doy_aug", "full_doy")]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    summary = {}
    for name, spec in MODELS.items():
        summary[name] = {}
        for year in EVAL_YEARS:
            for subset in ("all", "pure"):
                matrices = [load_matrix(spec, f, year, subset)
                            for f in range(N_FOLDS)]
                accs = [float(np.trace(m) / m.sum()) for m in matrices]
                summary[name][f"acc_{year}_{subset}"] = accs
                if year == 2022 and name in RUNGS:
                    destination = os.path.join(OUTDIR, f"confmat_{name}_{subset}.tex")
                    with open(destination, "w") as handle:
                        handle.write(build_table(matrices))
        for subset in ("all", "pure"):
            accs = np.array(summary[name][f"acc_2022_{subset}"]) * 100
            print(f"{name:26s} 2022 {subset:4s}: "
                  f"{accs.mean():.2f} +- {accs.std(ddof=1):.2f}")

    with open(os.path.join(OUTDIR, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    print("\npaired fold differences, 2022 all stands (mean +- sd):")
    for a, b in PAIRS:
        diff = (np.array(summary[a]["acc_2022_all"])
                - np.array(summary[b]["acc_2022_all"])) * 100
        print(f"  {a} - {b}: {diff.mean():+.2f} +- {diff.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
