"""Gradient boosting on the monthly dataset under 5-fold tract CV with a temporal split.

Like `experiments/hgbt_final_scheme.py` (14 classes, tract splits from the stored
`final_cross_validation_GRU` fold configs) but with the temporal protocol of the
time-encoding ablation: training pixel-years restricted to 2020 and earlier, evaluation
on the validation tracts in 2021 and 2022. Runs all five folds on the CPU.

Set MONTHLY_DATASET to override the parquet location (e.g. a RAM-disk copy).

    pixi run python -m experiments.hgbt_temporal_cv
"""

import os
import time

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

import experiments.gru_monthly as gm
from experiments.gru_monthly import evaluate, format_report, load_fold_setup
from experiments.rf_baseline.train_rf import encode_labels, load_samples

gm.MONTHLY_DATASET = os.environ.get("MONTHLY_DATASET", gm.MONTHLY_DATASET)
MAIN_DATASET = os.environ.get("MAIN_DATASET", "/tmp/S2GNFI_V1.parquet")

OUTPUT = "output/temporal_HGBT/cross_val={fold}"
TRAIN_YEARS_MAX = 2020
EVAL_YEARS = (2021, 2022)

features, meta = load_samples(gm.MONTHLY_DATASET)
print(f"loaded {len(features):,} pixel-years")
is_pure = meta["is_pure"].astype(bool)

# the full-series temporal protocol validates only on pixels still present in 2022;
# mirror it here so the models stay comparable (see experiments/monthly_present_eval.py)
_present_frame = __import__("duckdb").sql(
    f"SELECT DISTINCT tree_id, present_2022 FROM '{MAIN_DATASET}'").df()
_present_table = dict(zip(_present_frame["tree_id"].to_numpy(),
                          _present_frame["present_2022"].to_numpy()))
present = np.array([bool(_present_table.get(t, False)) for t in meta["tree_id"]])
print(f"present_2022: {present.sum():,} of {len(present):,} pixel-years")

fold_accuracies = []
for fold in range(5):
    started = time.time()
    setup = load_fold_setup(fold, fold_oc=False)
    labels = encode_labels(meta["species"], setup["class_mapping"], setup["classes"])
    enough_months = meta["n_valid_months"] >= setup["min_valid_months"]
    train_mask = (np.isin(meta["tnr"], setup["train_ids"]) & enough_months
                  & (meta["n_obs"] > setup["min_observations"])
                  & (meta["year"] <= TRAIN_YEARS_MAX))
    in_val = np.isin(meta["tnr"], setup["val_ids"]) & enough_months
    print(f"fold {fold}: training on {train_mask.sum():,} pixel-years "
          f"(<= {TRAIN_YEARS_MAX})")

    model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1,
                                           early_stopping=True, random_state=42)
    model.fit(features[train_mask], labels[train_mask])

    results, present_results = [], []
    for year in EVAL_YEARS:
        sel = in_val & (meta["year"] == year)
        predictions = model.predict(features[sel])
        results.append(evaluate(predictions, labels[sel], setup["classes"],
                                f"{year}, all plots"))
        pure = is_pure[sel]
        results.append(evaluate(predictions[pure], labels[sel][pure], setup["classes"],
                                f"{year}, pure plots"))
        keep = present[sel]
        present_results.append(evaluate(predictions[keep], labels[sel][keep],
                                        setup["classes"], f"{year}, all plots"))
        present_results.append(evaluate(predictions[keep & pure], labels[sel][keep & pure],
                                        setup["classes"], f"{year}, pure plots"))
    acc_avg = float(np.mean([r["accuracy"] for r in results if "all" in r["name"]]))
    fold_accuracies.append(acc_avg)
    print(f"fold {fold}: acc_avg {acc_avg:.4f} ({time.time() - started:.0f}s)")

    eval_dir = os.path.join(OUTPUT.format(fold=fold), "eval")
    os.makedirs(eval_dir, exist_ok=True)
    report = "\n\n".join(format_report(r, setup["classes"]) for r in results)
    with open(os.path.join(eval_dir, "validation_report.txt"), "w") as handle:
        handle.write(f"Evaluation years: {EVAL_YEARS}\nModel: hgbt\nFold: {fold}\n")
        handle.write("Scheme: 5-fold tract CV + temporal split "
                     f"(train year <= {TRAIN_YEARS_MAX})\n")
        handle.write("Classes: 14 (final scheme, no OC folding)\n")
        handle.write(f"Training samples: {int(train_mask.sum())}\n")
        handle.write(f"acc_avg (all plots, over eval years): {acc_avg:.4f}\n\n{report}\n")
    for result in results:
        year = result["name"].split(",")[0]
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_{year}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")
    for result in present_results:
        year = result["name"].split(",")[0]
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_present_{year}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")
    present_report = "\n\n".join(format_report(r, setup["classes"])
                                 for r in present_results)
    with open(os.path.join(eval_dir, "present_report.txt"), "w") as handle:
        handle.write(f"Evaluation years: {EVAL_YEARS} (present_2022=1 subset only)\n\n")
        handle.write(present_report + "\n")
    with open(os.path.join(OUTPUT.format(fold=fold), "config.yaml"), "w") as handle:
        yaml.safe_dump({"data": {"source": gm.MONTHLY_DATASET, "fold": fold,
                                 "classes": setup["classes"],
                                 "scheme": "temporal_cv",
                                 "train_years_max": TRAIN_YEARS_MAX,
                                 "eval_years": list(EVAL_YEARS), "acc_avg": acc_avg},
                        "model": {"class_path": str(type(model)),
                                  "init_args": model.get_params()}},
                       handle, sort_keys=False)

accs = np.array(fold_accuracies)
print(f"\n5 folds: acc_avg {accs.mean():.4f} +- {accs.std(ddof=1):.4f}")
