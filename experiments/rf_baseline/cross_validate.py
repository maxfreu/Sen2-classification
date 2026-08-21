"""Run the baseline over all five cross validation folds of the GRU experiment.

Each fold reuses the tract split stored in the corresponding
`output/final_cross_validation_GRU/cross_val=<fold>/config.yaml`, so the folds are exactly the
ones the GRU was trained on. The monthly dataset is fold independent and is read once.

Per fold, confusion matrices for 2022 are written for all stands and for pure stands, which
`make_confusion_tex.py` then turns into the LaTeX tables.

Run with

    pixi run python -m experiments.rf_baseline.cross_validate [--model rf]
"""

import argparse
import os
import time

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from experiments.rf_baseline.build_monthly_dataset import DESTINATION
from experiments.rf_baseline.train_rf import (
    EVAL_YEAR,
    MIN_OBSERVATIONS,
    MIN_VALID_MONTHS,
    encode_labels,
    evaluate,
    format_report,
    load_samples,
    load_split_and_classes,
)

GRU_RUNS = "output/final_cross_validation_GRU/cross_val={fold}"
OUTPUT = "output/final_cross_validation_{model}/cross_val={fold}"
N_FOLDS = 5


def build_model(name, args):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=args.n_estimators, max_features="sqrt",
            min_samples_leaf=args.min_samples_leaf, max_samples=args.max_samples,
            n_jobs=-1, random_state=42)
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1,
                                          early_stopping=True, random_state=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DESTINATION)
    parser.add_argument("--model", choices=("rf", "hgbt"), default="hgbt")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--max-samples", type=float, default=0.5)
    parser.add_argument("--min-valid-months", type=int, default=MIN_VALID_MONTHS)
    args = parser.parse_args()

    started = time.time()
    model_name = {"rf": "RF", "hgbt": "HGBT"}[args.model]

    features, meta = load_samples(args.dataset)
    print(f"loaded {len(features):,} pixel-years ({time.time() - started:.0f}s)")
    enough_months = meta["n_valid_months"] >= args.min_valid_months
    is_pure = meta["is_pure"].astype(bool)
    in_eval_year = meta["year"] == EVAL_YEAR

    accuracies = []
    for fold in range(args.folds):
        fold_started = time.time()
        gru_run = GRU_RUNS.format(fold=fold)
        train_ids, val_ids, class_mapping, classes = load_split_and_classes(gru_run)
        labels = encode_labels(meta["species"], class_mapping, classes)

        train_mask = (np.isin(meta["tnr"], train_ids) & enough_months
                      & (meta["n_obs"] > MIN_OBSERVATIONS))
        evaluation_mask = np.isin(meta["tnr"], val_ids) & enough_months & in_eval_year
        print(f"\n=== fold {fold}: {train_mask.sum():,} training and "
              f"{evaluation_mask.sum():,} validation pixel-years")

        model = build_model(args.model, args)
        model.fit(features[train_mask], labels[train_mask])

        results = [
            evaluate(model, features, labels, evaluation_mask, classes, f"{EVAL_YEAR}, all plots"),
            evaluate(model, features, labels, evaluation_mask & is_pure, classes,
                     f"{EVAL_YEAR}, pure plots"),
        ]
        accuracies.append(results[0]["accuracy"])

        output = OUTPUT.format(model=model_name, fold=fold)
        os.makedirs(os.path.join(output, "eval"), exist_ok=True)
        with open(os.path.join(output, "classes.txt"), "w") as handle:
            for i, name in enumerate(classes):
                handle.write(f"{i},{name}\n")
        for result in results:
            suffix = "pure" if "pure" in result["name"] else "all"
            np.savetxt(os.path.join(output, "eval", f"cm_S2GNFI_rf_{EVAL_YEAR}_{suffix}.csv"),
                       result["confusion_matrix"], delimiter=",", fmt="%d")
        report = "\n\n".join(format_report(result, classes) for result in results)
        with open(os.path.join(output, "eval", "validation_report_rf.txt"), "w") as handle:
            handle.write(f"Evaluation year: {EVAL_YEAR}\nModel: {args.model}\nFold: {fold}\n\n")
            handle.write(report + "\n")
        with open(os.path.join(output, "config.yaml"), "w") as handle:
            yaml.safe_dump({
                "data": {"source": args.dataset, "gru_reference_run": gru_run,
                         "classes": classes, "eval_year": EVAL_YEAR,
                         "min_valid_months": args.min_valid_months,
                         "min_observations_per_year": MIN_OBSERVATIONS},
                "model": {"class_path": str(type(model)), "init_args": model.get_params()},
                "results": [{k: v for k, v in r.items() if k != "confusion_matrix"}
                            for r in results],
                "n_train_samples": int(train_mask.sum()),
            }, handle, default_flow_style=False, sort_keys=False)

        print(f"fold {fold}: accuracy {results[0]['accuracy']:.4f} all plots, "
              f"{results[1]['accuracy']:.4f} pure plots ({time.time() - fold_started:.0f}s)")

    accuracies = np.array(accuracies)
    print(f"\n{args.folds} folds: accuracy {accuracies.mean():.4f} +- {accuracies.std(ddof=1):.4f}")
    print(f"total {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
