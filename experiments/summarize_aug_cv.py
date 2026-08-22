"""Collect the augmentation CV runs and write the tables for the aug-CV report.

Aggregates the single-augmentation CV suite (one augmentation at a time at its recipe
probability and paper-table strength, doy encoding, 5-fold temporal tract CV) plus the
dropout+blackout run on the no-encoding GRU. Baselines and the combined positive set
come from the ladder runs (identical folds and seed, so all differences are paired per
fold).

Writes output/aug_cv_report/summary.json (per-fold accuracies for every configuration)
and table_single_augs.tex (the main report table: 2021/2022 average primary, per-year
deltas alongside).

    pixi run python -m experiments.summarize_aug_cv
"""

import json
import os
import re

import numpy as np

OUTDIR = "output/aug_cv_report"
LADDER_SUMMARY = "output/ladder_report/summary.json"
N_FOLDS = 5
YEARS = (2021, 2022)

# report label, run pattern ({fold}), display setting
SINGLES = [
    ("random noise", "random_noise", r"$p{=}0.5$, scale 1\%"),
    ("constant offset", "constant_offset", r"$p{=}0.8$, scale 1\%"),
    ("gamma variation", "gamma", r"$p{=}0.8$, offset 0.002"),
    ("time-dependent noise", "time_dependent_noise", r"$p{=}0.8$, strength 1\%"),
    ("cloud simulation", "cloud_simulation", r"$p{=}0.02$"),
    ("cloud shadow", "cloud_shadow", r"$p{=}0.02$"),
    ("blackout", "blackout", r"$p{=}0.02$, 15\% of obs."),
    ("vegetation period shift", "vegetation_period", r"$p{=}0.5$, max. $\pm 10$\,d"),
    ("time jitter", "time_jitter", r"$p{=}0.5$, max. $\pm 10$\,d"),
    ("observation dropout", "observation_dropout", r"$p{=}1$, 30\% of obs."),
]


def fold_accs(run_pattern):
    out = {}
    for year in YEARS:
        accs = []
        for fold in range(N_FOLDS):
            report = os.path.join(run_pattern.format(fold=fold),
                                  "eval", "validation_report_seq_len=64.txt")
            match = re.search(rf"acc_ds_year={year}_seq_len=64: ([\d.]+)",
                              open(report).read())
            accs.append(float(match.group(1)))
        out[str(year)] = accs
    return out


def arrays(entry):
    a21, a22 = (np.array(entry[str(y)]) * 100 for y in YEARS)
    return a21, a22, (a21 + a22) / 2


def fmt(diff):
    return f"${diff.mean():+.2f} \\pm {diff.std(ddof=1):.2f}$"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    ladder = json.load(open(LADDER_SUMMARY))

    summary = {}
    for name in ("full_doy", "full_none", "full_doy_aug"):
        summary[name] = {str(y): list(np.array(ladder[name][f"acc_{y}_all"]))
                         for y in YEARS}
    for _, key, _ in SINGLES:
        summary[f"saug_{key}"] = fold_accs(
            f"output/final_temporal_cv_saug_{key}_GRU/time_encoding=doy_cross_val={{fold}}")
    summary["dropout_blackout_none"] = fold_accs(
        "output/final_temporal_cv_saug_dropout_blackout_GRU/time_encoding=none_cross_val={fold}")
    with open(os.path.join(OUTDIR, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    base21, base22, baseavg = arrays(summary["full_doy"])

    rows = []
    for label, key, setting in SINGLES:
        a21, a22, aavg = arrays(summary[f"saug_{key}"])
        rows.append((aavg.mean() - baseavg.mean(), label, setting, a21, a22, aavg))
    rows.sort()

    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Augmentation & Setting & Acc.\\ (2021/2022) & $\\Delta$ "
        "& $\\Delta_{2021}$ & $\\Delta_{2022}$ \\\\",
        "\\midrule",
    ]

    def acc_cell(a21, a22, aavg):
        return (f"${aavg.mean():.2f}$ \\ {{\\footnotesize"
                f" ({a21.mean():.2f}/{a22.mean():.2f})}}")

    inserted_baseline = False
    for delta, label, setting, a21, a22, aavg in rows:
        if delta >= 0 and not inserted_baseline:
            lines += ["\\midrule",
                      "no augmentations & --- & "
                      + acc_cell(base21, base22, baseavg) + " & --- & --- & --- \\\\",
                      "\\midrule"]
            inserted_baseline = True
        lines.append(" & ".join([
            label, setting, acc_cell(a21, a22, aavg),
            fmt(aavg - baseavg), fmt(a21 - base21), fmt(a22 - base22)]) + " \\\\")
    p21, p22, pavg = arrays(summary["full_doy_aug"])
    lines += ["\\midrule",
              "positive augmentations combined & dropout, jitter, veg.\\ shift, "
              "blackout & " + acc_cell(p21, p22, pavg) + " & "
              + " & ".join([fmt(pavg - baseavg), fmt(p21 - base21),
                            fmt(p22 - base22)]) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]

    destination = os.path.join(OUTDIR, "table_single_augs.tex")
    with open(destination, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"wrote {destination}")

    n21, n22, navg = arrays(summary["dropout_blackout_none"])
    b21, b22, bavg = arrays(summary["full_none"])
    d21, d22, davg = arrays(summary["saug_observation_dropout"])
    print("\ndropout+blackout on no-encoding GRU:")
    print(f"  acc: {acc_cell(n21, n22, navg)}")
    print(f"  vs none no-aug:   {fmt(navg-bavg)}  {fmt(n21-b21)}  {fmt(n22-b22)}")
    print(f"  vs doy+positive:  {fmt(navg-pavg)}  {fmt(n21-p21)}  {fmt(n22-p22)}")
    print(f"  vs doy+dropout:   {fmt(navg-davg)}  {fmt(n21-d21)}  {fmt(n22-d22)}")
    print(f"\ntime-warp contribution on doy (positive - dropout): "
          f"{fmt(pavg-davg)}  {fmt(p21-d21)}  {fmt(p22-d22)}")


if __name__ == "__main__":
    main()
