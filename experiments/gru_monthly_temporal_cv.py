"""Monthly-input GRU under 5-fold tract CV with a temporal train/val split.

Like `experiments/gru_monthly.py --scheme final` (same monthly RBF dataset, 14 classes,
tract splits from the stored `final_cross_validation_GRU` fold configs) but with the
temporal protocol of the time-encoding ablation: training pixel-years are restricted to
2020 and earlier, validation/evaluation to 2021-2022. The monthly dataset has no
`present_2022` flag, so the 2021 validation rows are not filtered to pixels still present
in 2022 (the 2022 rows trivially are).

Set MONTHLY_DATASET to override the parquet location (e.g. a RAM-disk copy).

    pixi run python -m experiments.gru_monthly_temporal_cv --variant doy --fold 0
"""

import argparse
import os
import time

import numpy as np
import torch
import yaml
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

import experiments.gru_monthly as gm
from experiments.gru_monthly import (evaluate, format_report, load_fold_setup,
                                     load_sequences, make_loader)
from experiments.train_and_validate import set_random_seeds
from sen2classification import utils

gm.MONTHLY_DATASET = os.environ.get("MONTHLY_DATASET", gm.MONTHLY_DATASET)

LOGDIR = "output"
EXPERIMENT_NAME = "gru_monthly_temporal"
TRAIN_YEARS_MAX = 2020
EVAL_YEARS = (2021, 2022)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("doy", "none"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--smoke", action="store_true", help="few steps only, for testing")
    args = parser.parse_args()

    set_random_seeds(args.seed)
    started = time.time()
    setup = load_fold_setup(args.fold, fold_oc=False)  # 14 classes, final convention
    version = f"time_encoding={args.variant}_cross_val={args.fold}"
    output_folder = os.path.join(LOGDIR, f"{EXPERIMENT_NAME}_GRU", version)
    checkpoint_dir = os.path.join(output_folder, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    utils.copy_file_to_destination(output_folder, __file__)

    print(f"loading {gm.MONTHLY_DATASET}")
    boa, doy, mask, labels, meta = load_sequences(setup)
    print(f"  {len(labels):,} pixel-years ({time.time() - started:.0f}s)")

    enough_months = meta["n_valid_months"] >= setup["min_valid_months"]
    in_train = np.isin(meta["tnr"], setup["train_ids"])
    in_val = np.isin(meta["tnr"], setup["val_ids"])
    train_mask = (in_train & enough_months & (meta["n_obs"] > setup["min_observations"])
                  & (meta["year"] <= TRAIN_YEARS_MAX))
    eval_mask = in_val & enough_months & np.isin(meta["year"], EVAL_YEARS)
    print(f"training on {train_mask.sum():,} pixel-years (<= {TRAIN_YEARS_MAX}), "
          f"evaluating on {eval_mask.sum():,} of {EVAL_YEARS}")

    embedding_overrides = ({"embedding_dim": None} if args.variant == "none"
                           else {"embedding_type": "concat", "embedding_dim": 256,
                                 "max_time": 367})
    model, init_args = utils.instantiate_model_from_config(
        gm.MODEL_CONFIG, num_classes=len(setup["classes"]), classes=setup["classes"],
        **embedding_overrides)

    train_loader = make_loader(boa, doy, mask, labels, meta,
                               np.flatnonzero(train_mask), args.batch_size, shuffle=True)
    # early stopping is monitored on the 2021-2022 validation-tract pixel-years, i.e. the
    # eval set — the same convention as the temporal-split reference runs
    val_loader = make_loader(boa, doy, mask, labels, meta,
                             np.flatnonzero(eval_mask), 512, shuffle=False)

    logger = TensorBoardLogger(LOGDIR, f"{EXPERIMENT_NAME}_GRU", version=version)
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir,
                                 filename="{epoch}-{step}-{val_loss:.4f}",
                                 monitor="val_loss", save_last=True, save_top_k=2)
    smoke_overrides = ({"max_epochs": 1, "limit_train_batches": 300,
                        "limit_val_batches": 50} if args.smoke else {})
    trainer = Trainer(
        max_epochs=smoke_overrides.get("max_epochs", 100),
        limit_train_batches=smoke_overrides.get("limit_train_batches", 1.0),
        limit_val_batches=smoke_overrides.get("limit_val_batches", 1.0),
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
    for year in EVAL_YEARS:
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
        handle.write(f"Evaluation years: {EVAL_YEARS}\n")
        handle.write("Scheme: 5-fold tract CV + temporal split "
                     f"(train year <= {TRAIN_YEARS_MAX})\n")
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
         "data": {"source": gm.MONTHLY_DATASET, "fold": args.fold, "seed": args.seed,
                  "split_from": gm.GRU_RUNS.format(fold=args.fold),
                  "variant": args.variant, "classes": setup["classes"],
                  "scheme": "temporal_cv",
                  "train_years_max": TRAIN_YEARS_MAX,
                  "min_valid_months": setup["min_valid_months"],
                  "min_observations_per_year": setup["min_observations"],
                  "eval_years": list(EVAL_YEARS), "acc_avg": acc_avg,
                  "normalization": "223_g-5k"},
         "results": [{k: v for k, v in result.items() if k != "confusion_matrix"}
                     for result in results]},
        os.path.join(output_folder, "config.yaml"))
    print(f"\nwrote {output_folder} (total {(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
