"""Train the GRU on the monthly, RBF-interpolated dataset of the RF/boosting baseline.

Cross-check for the classical-baseline comparison: how much of the GRU's edge over the
random forest / gradient boosting survives when it sees exactly the same monthly-averaged
inputs? One sample is one pixel-year of up to twelve monthly band vectors; NaN months are
dropped from the sequence. Everything mirrors `experiments/rf_baseline/train_rf.py`: the
same parquet, the same valid-month and observation filters, the same 13 classes (OC folded
into SP), the same tract split, evaluation on the 2022 validation pixel-years.

Two variants:

    pixi run python -m experiments.gru_monthly --variant doy    # concat time embedding
    pixi run python -m experiments.gru_monthly --variant none   # no time information

Since the monthly grid is regular, the sequence position itself nearly encodes the date, so
the two variants are expected to land close together.
"""

import argparse
import datetime
import os
import time

import duckdb
import numpy as np
import torch
import yaml
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from experiments.train_and_validate import set_random_seeds
from sen2classification import utils

MONTHLY_DATASET = "output/rf_baseline/S2GNFI_monthly_rbf.parquet"
GRU_RUNS = "output/final_cross_validation_GRU/cross_val={fold}"
MODEL_CONFIG = "configs/gru_best.yaml"
NORM_CONFIG = "configs/statistics_223_g-5k.yaml"
LOGDIR = "output"
EXPERIMENT_NAME = "gru_monthly"

N_MONTHS = 12
N_BANDS = 10
BAND_COLUMNS = [f"b{i + 1:02d}" for i in range(N_BANDS)]
EVAL_YEAR = 2022


def load_fold_setup(fold, fold_oc=True):
    """Tract split and class grouping from the GRU fold's config.

    With `fold_oc` the tiny OC class is folded into SP (the 13-class convention of
    `experiments/rf_baseline/train_rf.load_split_and_classes`); without it the 14 classes
    of the final cross-validation scheme are kept. The sample filters are the ones the
    rf_baseline scripts hardcode (min 10 valid months, >12 observations per year).
    """
    with open(os.path.join(GRU_RUNS.format(fold=fold), "config.yaml")) as handle:
        config = yaml.safe_load(handle)["data"]
    class_mapping = {int(species): ("SP" if fold_oc and name == "OC" else name)
                     for species, name in config["class_mapping"].items()}
    return {
        "class_mapping": class_mapping,
        "classes": sorted(set(class_mapping.values())),
        "train_ids": np.asarray(sorted(config["train_ids"]), dtype=np.int64),
        "val_ids": np.asarray(sorted(config["val_ids"]), dtype=np.int64),
        "min_valid_months": 10,
        "min_observations": 12,
    }


def day_of_year_table():
    """doy of the 15th of each month for every dataset year, shape (n_years, 12)."""
    years = range(2015, 2023)
    return {year: np.array([datetime.date(year, m, 15).timetuple().tm_yday
                            for m in range(1, N_MONTHS + 1)], dtype=np.int64)
            for year in years}


def load_sequences(setup):
    """Read the monthly parquet into front-packed sequence tensors.

    Returns per-sample arrays: boa (N, 12, 10) normalized float32, doy (N, 12) int64,
    mask (N, 12) bool with True = padding, plus labels and metadata.
    """
    with open(NORM_CONFIG) as handle:
        norm = yaml.safe_load(handle)["data"]
    mean = np.asarray(norm["mean"], dtype=np.float32)
    stddev = np.asarray(norm["stddev"], dtype=np.float32)

    bands = ", ".join(BAND_COLUMNS)
    connection = duckdb.connect(config={"threads": 16, "memory_limit": "48GB"})
    frame = connection.execute(
        f"SELECT tnr, tree_id, species, is_pure, year, month, n_obs, n_valid_months, {bands} "
        f"FROM '{MONTHLY_DATASET}' ORDER BY tree_id, year, month"
    ).df()
    connection.close()

    if len(frame) % N_MONTHS != 0:
        raise RuntimeError(f"{len(frame)} rows is not a whole number of pixel-years")
    months = frame["month"].to_numpy().reshape(-1, N_MONTHS)
    if not (months == np.arange(1, N_MONTHS + 1)).all():
        raise RuntimeError("pixel-years are not dense blocks of twelve ascending months")

    values = frame[BAND_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, N_MONTHS, N_BANDS)
    meta = {name: frame[name].to_numpy()[::N_MONTHS]
            for name in ("tnr", "tree_id", "species", "is_pure", "year", "n_obs",
                         "n_valid_months")}

    valid = ~np.isnan(values).any(axis=2)
    lengths = valid.sum(axis=1)

    # compact valid months to the front, keeping month order (stable sort on the pad flag)
    order = np.argsort(~valid, axis=1, kind="stable")
    rows = np.arange(len(values))[:, None]
    boa = values[rows, order]
    boa = (boa - mean) / stddev
    mask = np.arange(N_MONTHS)[None, :] >= lengths[:, None]
    boa[mask] = 0.0

    doys = day_of_year_table()
    doy_per_year = np.stack([doys[y] for y in sorted(doys)])
    doy = doy_per_year[meta["year"].astype(np.int64) - 2015]
    doy = doy[rows, order]
    doy[mask] = 0

    index_of = {name: i for i, name in enumerate(setup["classes"])}
    labels = np.array([index_of[setup["class_mapping"][s]] for s in meta["species"]],
                      dtype=np.int64)
    return boa, doy, mask, labels, meta


def make_loader(boa, doy, mask, labels, meta, indices, batch_size, shuffle):
    dataset = TensorDataset(torch.from_numpy(meta["tree_id"][indices].astype(np.int64)),
                            torch.from_numpy(boa[indices]),
                            torch.from_numpy(doy[indices]),
                            torch.from_numpy(mask[indices]),
                            torch.from_numpy(labels[indices]))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4,
                      pin_memory=True, persistent_workers=True)


def evaluate(predictions, truth, classes, name):
    per_class = precision_recall_fscore_support(truth, predictions,
                                                labels=range(len(classes)), zero_division=0)
    macro = precision_recall_fscore_support(truth, predictions, average="macro",
                                            zero_division=0)
    weighted = precision_recall_fscore_support(truth, predictions, average="weighted",
                                               zero_division=0)
    not_bg = truth != classes.index("BG")
    return {
        "name": name,
        "n_samples": int(len(truth)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "accuracy_without_bg": float(accuracy_score(truth[not_bg], predictions[not_bg])),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {classes[i]: {"precision": float(per_class[0][i]),
                                   "recall": float(per_class[1][i]),
                                   "f1": float(per_class[2][i]),
                                   "support": int(per_class[3][i])}
                      for i in range(len(classes))},
        "confusion_matrix": confusion_matrix(truth, predictions,
                                             labels=range(len(classes))),
    }


def format_report(result, classes):
    lines = [
        f"[{result['name']}]",
        f"n_samples: {result['n_samples']}",
        f"accuracy:  {result['accuracy']:.4f}",
        f"accuracy without BG: {result['accuracy_without_bg']:.4f}",
        f"macro f1: {result['macro_f1']:.4f}   weighted f1: {result['weighted_f1']:.4f}",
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
    parser.add_argument("--variant", choices=("doy", "none"), required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--scheme", choices=("rf", "final"), default="rf",
                        help="rf: 13 classes, 2022 only (baseline convention); "
                             "final: 14 classes, eval on 2018/2020/2022 "
                             "(final cross-validation convention)")
    args = parser.parse_args()

    set_random_seeds(args.seed)
    started = time.time()
    setup = load_fold_setup(args.fold, fold_oc=args.scheme == "rf")
    eval_years = (2018, 2020, 2022) if args.scheme == "final" else (EVAL_YEAR,)
    version = f"time_encoding={args.variant}_fold={args.fold}"
    if args.seed != 1337:
        version += f"_seed={args.seed}"
    if args.scheme == "final":
        version += "_final"
    output_folder = os.path.join(LOGDIR, f"{EXPERIMENT_NAME}_GRU", version)
    checkpoint_dir = os.path.join(output_folder, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    utils.copy_file_to_destination(output_folder, __file__)

    print(f"loading {MONTHLY_DATASET}")
    boa, doy, mask, labels, meta = load_sequences(setup)
    print(f"  {len(labels):,} pixel-years ({time.time() - started:.0f}s)")

    enough_months = meta["n_valid_months"] >= setup["min_valid_months"]
    in_train = np.isin(meta["tnr"], setup["train_ids"])
    in_val = np.isin(meta["tnr"], setup["val_ids"])
    train_mask = in_train & enough_months & (meta["n_obs"] > setup["min_observations"])
    eval_mask = in_val & enough_months & np.isin(meta["year"], eval_years)
    print(f"training on {train_mask.sum():,} pixel-years, "
          f"evaluating on {eval_mask.sum():,} of {eval_years}")

    embedding_overrides = ({"embedding_dim": None} if args.variant == "none"
                           else {"embedding_type": "concat", "embedding_dim": 256,
                                 "max_time": 367})
    model, init_args = utils.instantiate_model_from_config(
        MODEL_CONFIG, num_classes=len(setup["classes"]), classes=setup["classes"],
        **embedding_overrides)

    train_loader = make_loader(boa, doy, mask, labels, meta,
                               np.flatnonzero(train_mask), args.batch_size, shuffle=True)
    # early stopping is monitored on the 2022 validation-tract pixel-years, i.e. the eval
    # set — the same convention as the GRU reference runs, whose val split also contained
    # the evaluation years
    val_loader = make_loader(boa, doy, mask, labels, meta,
                             np.flatnonzero(eval_mask), 512, shuffle=False)

    logger = TensorBoardLogger(LOGDIR, f"{EXPERIMENT_NAME}_GRU", version=version)
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir,
                                 filename="{epoch}-{step}-{val_loss:.4f}",
                                 monitor="val_loss", save_last=True, save_top_k=2)
    trainer = Trainer(
        max_epochs=100,
        precision="16-mixed",
        log_every_n_steps=1000,
        enable_progress_bar=False,
        logger=logger,
        callbacks=[EarlyStopping(patience=10, monitor="val_loss",
                                 check_on_train_epoch_end=False),
                   checkpoint],
    )
    trainer.fit(model, train_loader, val_loader)

    state_dict = torch.load(checkpoint.best_model_path, map_location=model.device)["state_dict"]
    model.load_state_dict(state_dict)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    predictions = []
    with torch.no_grad():
        for _, b, d, m, _ in val_loader:
            logits = model(b.to(device), d.to(device), m.to(device))
            predictions.append(torch.argmax(logits, dim=1).cpu().numpy())
    predictions = np.concatenate(predictions)
    truth = labels[eval_mask]
    is_pure = meta["is_pure"][eval_mask].astype(bool)
    year_of = meta["year"][eval_mask]

    results = []
    for year in eval_years:
        sel = year_of == year
        results.append(evaluate(predictions[sel], truth[sel], setup["classes"],
                                f"{year}, all plots"))
        results.append(evaluate(predictions[sel & is_pure], truth[sel & is_pure],
                                setup["classes"], f"{year}, pure plots"))
    acc_avg = float(np.mean([r["accuracy"] for r in results if "all" in r["name"]]))

    eval_dir = os.path.join(output_folder, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    report = "\n\n".join(format_report(result, setup["classes"]) for result in results)
    print("\n" + report)
    with open(os.path.join(eval_dir, "validation_report.txt"), "w") as handle:
        handle.write(f"Evaluation years: {eval_years}\n")
        handle.write(f"Scheme: {args.scheme}\n")
        handle.write(f"Variant: time_encoding={args.variant}\n")
        handle.write(f"Fold: {args.fold}\nSeed: {args.seed}\n")
        handle.write(f"Training samples: {int(train_mask.sum())}\n")
        handle.write(f"Best checkpoint: {os.path.basename(checkpoint.best_model_path)}\n")
        handle.write(f"acc_avg (all plots, over eval years): {acc_avg:.4f}\n")
        handle.write(f"\n{report}\n")
    for result in results:
        year = result["name"].split(",")[0]
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_{year}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")

    utils.save_dict_to_yaml(
        {"model": {"class_path": str(model.__class__), "init_args": init_args},
         "data": {"source": MONTHLY_DATASET, "fold": args.fold, "seed": args.seed,
                  "split_from": GRU_RUNS.format(fold=args.fold),
                  "variant": args.variant, "classes": setup["classes"],
                  "scheme": args.scheme,
                  "min_valid_months": setup["min_valid_months"],
                  "min_observations_per_year": setup["min_observations"],
                  "eval_years": list(eval_years), "acc_avg": acc_avg,
                  "normalization": "223_g-5k"},
         "results": [{k: v for k, v in result.items() if k != "confusion_matrix"}
                     for result in results]},
        os.path.join(output_folder, "config.yaml"))
    print(f"\nwrote {output_folder} (total {(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
