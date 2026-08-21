"""Gradient boosting on the monthly dataset under the final cross-validation scheme.

Like `experiments/rf_baseline/cross_validate.py --model hgbt`, but with the conventions of
`final_cross_validation_GRU`: all 14 classes (no OC folding) and evaluation on 2018, 2020
and 2022, reporting the per-year and average accuracy. Runs all five folds on the CPU.

    pixi run python -m experiments.hgbt_final_scheme
"""

import os
import time

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.gru_monthly import (MONTHLY_DATASET, evaluate, format_report,
                                     load_fold_setup)
from experiments.rf_baseline.train_rf import encode_labels, load_samples

OUTPUT = "output/final_scheme_HGBT/cross_val={fold}"
EVAL_YEARS = (2018, 2020, 2022)

features, meta = load_samples(MONTHLY_DATASET)
print(f"loaded {len(features):,} pixel-years")
is_pure = meta["is_pure"].astype(bool)

fold_accuracies = []
for fold in range(5):
    started = time.time()
    setup = load_fold_setup(fold, fold_oc=False)
    labels = encode_labels(meta["species"], setup["class_mapping"], setup["classes"])
    enough_months = meta["n_valid_months"] >= setup["min_valid_months"]
    train_mask = (np.isin(meta["tnr"], setup["train_ids"]) & enough_months
                  & (meta["n_obs"] > setup["min_observations"]))
    in_val = np.isin(meta["tnr"], setup["val_ids"]) & enough_months

    model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1,
                                           early_stopping=True, random_state=42)
    model.fit(features[train_mask], labels[train_mask])

    results = []
    for year in EVAL_YEARS:
        sel = in_val & (meta["year"] == year)
        predictions = model.predict(features[sel])
        results.append(evaluate(predictions, labels[sel], setup["classes"],
                                f"{year}, all plots"))
        pure = is_pure[sel]
        results.append(evaluate(predictions[pure], labels[sel][pure], setup["classes"],
                                f"{year}, pure plots"))
    acc_avg = float(np.mean([r["accuracy"] for r in results if "all" in r["name"]]))
    fold_accuracies.append(acc_avg)
    print(f"fold {fold}: acc_avg {acc_avg:.4f} ({time.time() - started:.0f}s)")

    eval_dir = os.path.join(OUTPUT.format(fold=fold), "eval")
    os.makedirs(eval_dir, exist_ok=True)
    report = "\n\n".join(format_report(r, setup["classes"]) for r in results)
    with open(os.path.join(eval_dir, "validation_report.txt"), "w") as handle:
        handle.write(f"Evaluation years: {EVAL_YEARS}\nModel: hgbt\nFold: {fold}\n")
        handle.write(f"Classes: 14 (final scheme, no OC folding)\n")
        handle.write(f"Training samples: {int(train_mask.sum())}\n")
        handle.write(f"acc_avg (all plots, over eval years): {acc_avg:.4f}\n\n{report}\n")
    for result in results:
        year = result["name"].split(",")[0]
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_{year}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")
    with open(os.path.join(OUTPUT.format(fold=fold), "config.yaml"), "w") as handle:
        yaml.safe_dump({"data": {"source": MONTHLY_DATASET, "fold": fold,
                                 "classes": setup["classes"],
                                 "eval_years": list(EVAL_YEARS), "acc_avg": acc_avg},
                        "model": {"class_path": str(type(model)),
                                  "init_args": model.get_params()}},
                       handle, sort_keys=False)

accs = np.array(fold_accuracies)
print(f"\n5 folds: acc_avg {accs.mean():.4f} +- {accs.std(ddof=1):.4f}")
