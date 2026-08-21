"""Time-encoding variants of the GRU under the final 5-fold cross-validation scheme.

Replicates `experiments/final_cross_validation.py` (full irregular series, 14 classes,
validation years 2018/2020/2022 plus the external datasets) but with the time encoding
varied, reusing each fold's exact tract split from the stored
`output/final_cross_validation_GRU/cross_val=<fold>/config.yaml`. The `doy` variant is the
existing `final_cross_validation_GRU` run itself and is not retrained.

    pixi run python -m experiments.final_cross_validation_time_encoding --variant none --fold 0
"""

import argparse

import yaml

from experiments.train_and_validate import train_and_validate, load_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", choices=("none", "absolute"), required=True)
parser.add_argument("--fold", type=int, required=True)
args = parser.parse_args()

logdir = "output"
experiment_name = "final_cross_validation_time_encoding"

with open("configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

with open(f"output/final_cross_validation_GRU/cross_val={args.fold}/config.yaml") as f:
    fold_config = yaml.safe_load(f)["data"]

data_time_encoding = "absolute" if args.variant == "absolute" else "doy"
model_overrides = ({"embedding_dim": None} if args.variant == "none"
                   else {"max_time": 8 * 366 + 1})

data, dataconfig = load_data(overwrite_args={
    "mean": norm_config["mean"],
    "stddev": norm_config["stddev"],
    "train_ids": fold_config["train_ids"],
    "val_ids": fold_config["val_ids"],
    "time_encoding": data_time_encoding,
})

version = f"time_encoding={args.variant}_cross_val={args.fold}"

train_and_validate(
    "configs/gru_best.yaml",
    data,
    dataconfig | {"normalization": "223_g-5k"},
    logdir,
    experiment_name=experiment_name,
    version=version,
    experiment_file=__file__,
    trainer_extra_args={"max_steps": 120000},
    model_extra_args={"num_classes": data.num_classes,
                      "classes": data.classes} | model_overrides,
    val_return_mode="single",
)
