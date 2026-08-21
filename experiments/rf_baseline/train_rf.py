"""Train a random forest baseline on the monthly, RBF-interpolated S2GNFI dataset.

The point of comparison is the GRU run in `output/final_cross_validation_GRU/cross_val=0`:
same source observations, same tract-level train/validation split, same species grouping
except that the tiny "other conifer" class is folded into spruce. One sample is one pixel in
one calendar year, described by twelve monthly values per band (120 features).

Run with

    pixi run python -m experiments.rf_baseline.train_rf
"""

import argparse
import os
import time

import duckdb
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from experiments.rf_baseline.build_monthly_dataset import BAND_COLUMNS, DESTINATION, MONTHS
from experiments.rf_baseline.rbf import CUTOFF, SIGMAS

GRU_RUN = "output/final_cross_validation_GRU/cross_val=0"
OUTPUT = "output/final_cross_validation_RF/cross_val=0"

EVAL_YEAR = 2022
# The GRU sampled training years with more than `min_obs` observations (datasets.py).
MIN_OBSERVATIONS = 12
# Months whose value the interpolation could not fill are left as NaN. Both estimators handle
# NaN natively, but a pixel-year that is mostly gaps carries little signal either way.
MIN_VALID_MONTHS = 10


def load_split_and_classes(gru_run, merge_oc_into_sp=True):
    """Take the fold's tract ids and the species grouping from the GRU run's config."""
    with open(os.path.join(gru_run, "config.yaml")) as handle:
        config = yaml.safe_load(handle)["data"]

    class_mapping = {int(species): name for species, name in config["class_mapping"].items()}
    if merge_oc_into_sp:
        class_mapping = {species: ("SP" if name == "OC" else name)
                         for species, name in class_mapping.items()}

    classes = sorted(set(class_mapping.values()))
    train_ids = np.asarray(sorted(config["train_ids"]), dtype=np.int64)
    val_ids = np.asarray(sorted(config["val_ids"]), dtype=np.int64)
    return train_ids, val_ids, class_mapping, classes


def load_samples(path):
    """Read the monthly dataset and fold each pixel-year into one 120-feature row.

    Returns the feature matrix and the per-sample metadata, in matching order.
    """
    connection = duckdb.connect(config={"threads": 16, "memory_limit": "48GB"})
    bands = ", ".join(BAND_COLUMNS)
    frame = connection.execute(
        f"SELECT tnr, tree_id, species, is_pure, year, month, n_obs, n_valid_months, {bands} "
        f"FROM '{path}' ORDER BY tree_id, year, month"
    ).df()
    connection.close()

    if len(frame) % len(MONTHS) != 0:
        raise RuntimeError(f"{len(frame)} rows is not a whole number of pixel-years")
    months = frame["month"].to_numpy().reshape(-1, len(MONTHS))
    if not (months == np.arange(1, len(MONTHS) + 1)).all():
        raise RuntimeError("pixel-years are not dense blocks of twelve ascending months")

    features = frame[BAND_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, len(MONTHS) * len(BAND_COLUMNS))
    meta = {name: frame[name].to_numpy()[:: len(MONTHS)]
            for name in ("tnr", "tree_id", "species", "is_pure", "year", "n_obs", "n_valid_months")}
    return features, meta


def encode_labels(species, class_mapping, classes):
    """Map raw species codes onto class indices."""
    unknown = set(np.unique(species).tolist()) - set(class_mapping)
    if unknown:
        raise RuntimeError(f"species codes missing from the class mapping: {sorted(unknown)}")
    index_of = {name: i for i, name in enumerate(classes)}
    lookup = {code: index_of[name] for code, name in class_mapping.items()}
    codes = np.array(sorted(lookup), dtype=np.int64)
    values = np.array([lookup[code] for code in codes], dtype=np.int64)
    return values[np.searchsorted(codes, species)]


def evaluate(model, features, labels, mask, classes, name):
    """Accuracy plus per-class and averaged precision / recall / F1 on a subset."""
    predictions = model.predict(features[mask])
    truth = labels[mask]
    per_class = precision_recall_fscore_support(truth, predictions, labels=range(len(classes)),
                                                zero_division=0)
    macro = precision_recall_fscore_support(truth, predictions, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(truth, predictions, average="weighted", zero_division=0)

    return {
        "name": name,
        "n_samples": int(mask.sum()),
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {classes[i]: {"precision": float(per_class[0][i]), "recall": float(per_class[1][i]),
                                   "f1": float(per_class[2][i]), "support": int(per_class[3][i])}
                      for i in range(len(classes))},
        "confusion_matrix": confusion_matrix(truth, predictions, labels=range(len(classes))),
    }


def format_report(result, classes):
    lines = [
        f"[{result['name']}]",
        f"n_samples: {result['n_samples']}",
        f"accuracy:  {result['accuracy']:.4f}",
        f"macro    precision {result['macro_precision']:.4f}  recall {result['macro_recall']:.4f}"
        f"  f1 {result['macro_f1']:.4f}",
        f"weighted precision {result['weighted_precision']:.4f}  recall {result['weighted_recall']:.4f}"
        f"  f1 {result['weighted_f1']:.4f}",
        "",
        f"{'class':>6} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>9}",
    ]
    for name in classes:
        scores = result["per_class"][name]
        lines.append(f"{name:>6} {scores['precision']:10.4f} {scores['recall']:8.4f} "
                     f"{scores['f1']:8.4f} {scores['support']:9d}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DESTINATION)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--model", choices=("rf", "hgbt"), default="rf")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--max-samples", type=float, default=0.5)
    parser.add_argument("--min-valid-months", type=int, default=MIN_VALID_MONTHS)
    parser.add_argument("--max-train-samples", type=int, default=0,
                        help="subsample the training set to this many rows (0 = use all)")
    args = parser.parse_args()

    started = time.time()
    train_ids, val_ids, class_mapping, classes = load_split_and_classes(GRU_RUN)
    print(f"{len(classes)} classes: {', '.join(classes)}")
    print(f"split: {len(train_ids)} training tracts, {len(val_ids)} validation tracts")

    features, meta = load_samples(args.dataset)
    labels = encode_labels(meta["species"], class_mapping, classes)
    print(f"loaded {len(features):,} pixel-years ({time.time() - started:.0f}s)")

    enough_months = meta["n_valid_months"] >= args.min_valid_months
    print(f"{1 - enough_months.mean():.1%} of pixel-years have fewer than "
          f"{args.min_valid_months} interpolated months and are dropped")

    in_train = np.isin(meta["tnr"], train_ids)
    in_val = np.isin(meta["tnr"], val_ids)
    train_mask = in_train & enough_months & (meta["n_obs"] > MIN_OBSERVATIONS)
    if args.max_train_samples and train_mask.sum() > args.max_train_samples:
        chosen = np.random.default_rng(42).choice(np.flatnonzero(train_mask),
                                                  args.max_train_samples, replace=False)
        train_mask = np.zeros_like(train_mask)
        train_mask[chosen] = True
    print(f"training on {train_mask.sum():,} pixel-years")

    if args.model == "rf":
        model = RandomForestClassifier(
            n_estimators=args.n_estimators, max_features="sqrt",
            min_samples_leaf=args.min_samples_leaf, max_samples=args.max_samples,
            n_jobs=-1, random_state=42, verbose=1)
    else:
        model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1,
                                               early_stopping=True, random_state=42, verbose=1)

    fit_started = time.time()
    model.fit(features[train_mask], labels[train_mask])
    fit_seconds = time.time() - fit_started
    print(f"fitted in {fit_seconds / 60:.1f} min")

    in_eval_year = in_val & (meta["year"] == EVAL_YEAR)
    evaluation_mask = in_eval_year & enough_months
    print(f"evaluating on {evaluation_mask.sum():,} of {in_eval_year.sum():,} validation "
          f"pixel-years in {EVAL_YEAR}")
    results = [
        evaluate(model, features, labels, evaluation_mask, classes, f"{EVAL_YEAR}, all plots"),
        evaluate(model, features, labels, evaluation_mask & meta["is_pure"].astype(bool), classes,
                 f"{EVAL_YEAR}, pure plots"),
    ]

    os.makedirs(os.path.join(args.output, "eval"), exist_ok=True)
    with open(os.path.join(args.output, "classes.txt"), "w") as handle:
        for i, name in enumerate(classes):
            handle.write(f"{i},{name}\n")

    report = "\n\n".join(format_report(result, classes) for result in results)
    print("\n" + report)
    with open(os.path.join(args.output, "eval", "validation_report_rf.txt"), "w") as handle:
        handle.write(f"Evaluation year: {EVAL_YEAR}\n")
        handle.write(f"Model: {args.model}\n")
        handle.write(f"Training samples: {int(train_mask.sum())}\n")
        handle.write(f"Validation pixel-years in {EVAL_YEAR}: {int(evaluation_mask.sum())} of "
                     f"{int(in_eval_year.sum())} (rest below {args.min_valid_months} valid months)\n")
        handle.write("Reference: the GRU of final_cross_validation_GRU/cross_val=0 reaches 0.7588 "
                     f"accuracy on {EVAL_YEAR}, over 14 classes and without the valid-month filter.\n")
        handle.write(f"\n{report}\n")

    for result in results:
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(args.output, "eval", f"cm_S2GNFI_rf_{EVAL_YEAR}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")

    config = {
        "data": {
            "source": args.dataset,
            "gru_reference_run": GRU_RUN,
            "rbf_sigmas": list(SIGMAS), "rbf_cutoff": CUTOFF,
            "interpolation": "15th of each month, 2015-2022, continuous per-pixel series",
            "class_mapping": {int(k): v for k, v in class_mapping.items()},
            "classes": classes,
            "min_observations_per_year": MIN_OBSERVATIONS,
            "min_valid_months": args.min_valid_months,
            "eval_year": EVAL_YEAR,
            "train_ids": train_ids.tolist(), "val_ids": val_ids.tolist(),
        },
        "model": {"class_path": str(type(model)), "init_args": model.get_params()},
        "results": [{k: v for k, v in result.items() if k != "confusion_matrix"}
                    for result in results],
        "fit_seconds": fit_seconds,
        "n_train_samples": int(train_mask.sum()),
    }
    with open(os.path.join(args.output, "config.yaml"), "w") as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, sort_keys=False)

    print(f"\nwrote {args.output} (total {(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
