"""Time-encoding variants under 5-fold tract CV with a temporal train/val split.

Combines the tract folds of `final_cross_validation_GRU` (identical splits, read from the
stored fold configs) with the temporal protocol of the time-encoding ablation
(`C_time_encoding.py`): train on observations before 2021, validate on 2021-2022
restricted to pixels still present in 2022. Validation is S2GNFI only (per-year 2021 and
2022); the external datasets (Exploratories, TreeSatAI) are skipped.

    pixi run python -m experiments.final_temporal_cv --variant doy --fold 0
"""

import argparse
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from experiments.aug_settings import (NO_AUGMENTATIONS, POSITIVE_AUGMENTATIONS,
                                      SINGLE_AUGMENTATIONS)
from experiments.train_and_validate import train, load_data, save_classes
from sen2classification import utils
from sen2classification.datamodules import seed_worker

TRAIN_WHERE = "(time < 1609459200)"
VAL_WHERE = "(1609459200 <= time and time < 1672531200 and present_2022=1)"
VAL_YEARS = (2021, 2022)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", choices=("doy", "absolute", "none"), required=True)
parser.add_argument("--fold", type=int, required=True)
parser.add_argument(
    "--augs", default="default",
    choices=("default", "none", "positive") + tuple(SINGLE_AUGMENTATIONS),
    help="default: the full historic recipe (augment_boa_and_time defaults); none: all "
         "augmentations off; positive: the ablation's winning set; any "
         "SINGLE_AUGMENTATIONS name: that augmentation alone (aug_settings.py)")
parser.add_argument("--smoke", action="store_true", help="few steps only, for testing")
args = parser.parse_args()

logdir = "output"
if args.augs in SINGLE_AUGMENTATIONS:
    experiment_name = f"final_temporal_cv_saug_{args.augs}"
    augmentation_overrides = {"augmentation_kwargs": SINGLE_AUGMENTATIONS[args.augs]}
else:
    experiment_name = "final_temporal_cv" + {
        "default": "", "none": "_noaug", "positive": "_posaug"}[args.augs]
    augmentation_overrides = {} if args.augs == "default" else {"augmentation_kwargs": {
        "none": NO_AUGMENTATIONS, "positive": POSITIVE_AUGMENTATIONS}[args.augs]}

with open("configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

with open(f"output/final_cross_validation_GRU/cross_val={args.fold}/config.yaml") as f:
    fold_config = yaml.safe_load(f)["data"]

data_time_encoding = "absolute" if args.variant == "absolute" else "doy"
if args.variant == "none":
    model_overrides = {"embedding_dim": None}
elif args.variant == "absolute":
    model_overrides = {"max_time": 8 * 366 + 1}
else:
    model_overrides = {}

data, dataconfig = load_data("configs/14_classes.yaml", overwrite_args={
    "mean": norm_config["mean"],
    "stddev": norm_config["stddev"],
    "train_ids": fold_config["train_ids"],
    "val_ids": fold_config["val_ids"],
    "time_encoding": data_time_encoding,
    "return_mode": "single",
    "where": TRAIN_WHERE,
    "val_where": VAL_WHERE,
} | augmentation_overrides)

version = f"time_encoding={args.variant}_cross_val={args.fold}"
if args.smoke:
    trainer_extra_args = {"max_epochs": 1, "limit_train_batches": 300,
                          "limit_val_batches": 50}
else:
    trainer_extra_args = {"max_steps": 120000}

model, output_folder, _, logger, init_args, logged_hparams = train(
    "configs/gru_best.yaml",
    data,
    logdir,
    experiment_name=experiment_name,
    version=version,
    model_extra_args={"num_classes": data.num_classes,
                      "classes": data.classes} | model_overrides,
    trainer_extra_args=trainer_extra_args,
    experiment_file=__file__,
    dataconfig=dataconfig | {"normalization": "223_g-5k"},
)

save_classes(output_folder, data.classes)
utils.save_dict_to_yaml(
    {"model": {"class_path": str(model.__class__), "init_args": init_args},
     "data": dataconfig | {"normalization": "223_g-5k"}},
    os.path.join(output_folder, "config.yaml"),
)

# S2GNFI-only validation, the S2GNFI block of train_and_validate.validate
print("Starting S2GNFI validation")
tstart = time.time()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

eval_dir = os.path.join(output_folder, "eval")
os.makedirs(eval_dir, exist_ok=True)

val_ds = data.val_data
g = torch.Generator()
g.manual_seed(0)
num_workers = len(os.sched_getaffinity(0)) // 4
dataloader = DataLoader(val_ds, pin_memory=True, batch_size=256,
                        num_workers=num_workers, generator=g,
                        worker_init_fn=seed_worker,
                        multiprocessing_context="fork" if num_workers else None)

accs = {}
for year in VAL_YEARS:
    val_ds.sequence_length = 64
    val_ds.return_year = year
    val_ds.return_mode = "single"
    val_ds.tree_ids = val_ds.df.loc[val_ds.df["year"] == year, "tree_id"].unique()

    acc, cm, val_pred = model.test_on_dataloader(dataloader)
    accs[year] = float(acc)
    np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_seq_len=64_year={year}.csv"),
               cm, delimiter=",", fmt="%d")
    utils.save_pandas_as_sqlite(
        os.path.join(eval_dir, f"prediction_seq_len=64_year={year}.sqlite"),
        [val_pred], ["val"], overwrite=True)
    print(f"year {year}: acc {acc:.4f}")

with open(os.path.join(eval_dir, "validation_report_seq_len=64.txt"), "w") as f:
    f.write(f"Years: {VAL_YEARS}\n")
    f.write("Scheme: 5-fold tract CV + temporal split "
            f"(train {TRAIN_WHERE}, val {VAL_WHERE})\n")
    f.write(f"Variant: time_encoding={args.variant}\nFold: {args.fold}\n")
    f.write(f"Augmentations: {args.augs}\n")
    for year, acc in accs.items():
        f.write(f"acc_ds_year={year}_seq_len=64: {acc}\n")
    f.write(f"acc_ds_avg_seq_len=64: {np.mean(list(accs.values()))}\n")

metrics = {f"acc_ds_year={year}_seq_len=64": acc for year, acc in accs.items()}
if logged_hparams is not None:
    logger.log_hyperparams(logged_hparams, metrics)
logger.log_metrics(metrics)
logger.finalize("success")
print(f"S2GNFI validation took {time.time() - tstart:.0f}s")
