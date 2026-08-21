"""Monthly-input GRU through the standard pipeline, temporal 5-fold tract CV.

Replaces `gru_monthly_temporal_cv.py`: the monthly grid (converted to the observation
schema by `build_monthly_as_series.py`) is ingested by the standard datamodule, so the
monthly GRU trains exactly like the full-series runs of `final_temporal_cv.py` --- same
one-random-year-per-pixel sampling, same disturbance/present filters, same radiometric
augmentations. The time-structure augmentations (jitter, vegetation-period warping,
observation dropout, blackout, cloud simulation/shadow) are disabled: they perturb when
observations happened, which is meaningless on a grid of nominal monthly dates. The
monthly protocol filters (>=10 valid months, >12 observations per training pixel-year)
move into the training where clause. S2GNFI-only validation on 2021 and 2022.

Set MONTHLY_SERIES_DATASET to override the converted parquet location.

    pixi run python -m experiments.gru_monthly_unified_temporal_cv --variant doy --fold 0
"""

import argparse
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from experiments.aug_settings import NO_AUGMENTATIONS
from experiments.train_and_validate import train, load_data, save_classes
from sen2classification import utils
from sen2classification.datamodules import seed_worker

DATASET = os.environ.get("MONTHLY_SERIES_DATASET",
                         "output/rf_baseline/S2GNFI_monthly_as_series.parquet")
TRAIN_WHERE = ("(time < 1609459200) and (n_valid_months >= 10) and (n_obs > 12)")
VAL_WHERE = ("(1609459200 <= time and time < 1672531200 and present_2022=1) "
             "and (n_valid_months >= 10)")
VAL_YEARS = (2021, 2022)
SEQUENCE_LENGTH = 12

# time-structure augmentations off, radiometric ones at their defaults
AUGMENTATION_KWARGS = {
    "p_time_jitter": 0.0,
    "p_vegetation_period_modify": 0.0,
    "p_observation_dropout": 0.0,
    "p_blackout": 0.0,
    "p_cloud_simulation": 0.0,
    "p_cloud_shadow": 0.0,
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", choices=("doy", "none"), required=True)
parser.add_argument("--fold", type=int, required=True)
parser.add_argument(
    "--augs", choices=("radiometric", "none"), default="radiometric",
    help="radiometric: radiometric augmentations at their defaults (the original "
         "unified runs); none: all augmentations off")
parser.add_argument("--smoke", action="store_true", help="few steps only, for testing")
args = parser.parse_args()

if args.augs == "none":
    AUGMENTATION_KWARGS = NO_AUGMENTATIONS

logdir = "output"
experiment_name = "gru_monthly_unified_temporal" + (
    "_noaug" if args.augs == "none" else "")

with open("configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

with open(f"output/final_cross_validation_GRU/cross_val={args.fold}/config.yaml") as f:
    fold_config = yaml.safe_load(f)["data"]

model_overrides = {"embedding_dim": None} if args.variant == "none" else {}

data, dataconfig = load_data("configs/14_classes.yaml", overwrite_args={
    "input_file": DATASET,
    "sequence_length": SEQUENCE_LENGTH,
    "mean": norm_config["mean"],
    "stddev": norm_config["stddev"],
    "train_ids": fold_config["train_ids"],
    "val_ids": fold_config["val_ids"],
    "time_encoding": "doy",
    "return_mode": "single",
    "where": TRAIN_WHERE,
    "val_where": VAL_WHERE,
    "augmentation_kwargs": AUGMENTATION_KWARGS,
})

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
    val_ds.sequence_length = SEQUENCE_LENGTH
    val_ds.return_year = year
    val_ds.return_mode = "single"
    val_ds.tree_ids = val_ds.df.loc[val_ds.df["year"] == year, "tree_id"].unique()

    acc, cm, val_pred = model.test_on_dataloader(dataloader)
    accs[year] = float(acc)
    np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_seq_len={SEQUENCE_LENGTH}_year={year}.csv"),
               cm, delimiter=",", fmt="%d")
    utils.save_pandas_as_sqlite(
        os.path.join(eval_dir, f"prediction_seq_len={SEQUENCE_LENGTH}_year={year}.sqlite"),
        [val_pred], ["val"], overwrite=True)
    print(f"year {year}: acc {acc:.4f}")

with open(os.path.join(eval_dir, f"validation_report_seq_len={SEQUENCE_LENGTH}.txt"), "w") as f:
    f.write(f"Years: {VAL_YEARS}\n")
    f.write("Scheme: 5-fold tract CV + temporal split, monthly grid via standard "
            f"pipeline (train {TRAIN_WHERE}, val {VAL_WHERE})\n")
    f.write(f"Augmentations: {args.augs} ({AUGMENTATION_KWARGS})\n")
    f.write(f"Variant: time_encoding={args.variant}\nFold: {args.fold}\n")
    for year, acc in accs.items():
        f.write(f"acc_ds_year={year}_seq_len={SEQUENCE_LENGTH}: {acc}\n")
    f.write(f"acc_ds_avg_seq_len={SEQUENCE_LENGTH}: {np.mean(list(accs.values()))}\n")

metrics = {f"acc_ds_year={year}_seq_len={SEQUENCE_LENGTH}": acc for year, acc in accs.items()}
if logged_hparams is not None:
    logger.log_hyperparams(logged_hparams, metrics)
logger.log_metrics(metrics)
logger.finalize("success")
print(f"S2GNFI validation took {time.time() - tstart:.0f}s")
