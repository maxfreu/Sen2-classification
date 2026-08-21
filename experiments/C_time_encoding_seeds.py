"""Repeat the GRU time-encoding ablation with different random seeds.

Adds seed error bars to the single-seed runs in `output/time_encoding_GRU/`
(`C_time_encoding.py` for doy/absolute, `C_time_encoding_none.py` for no time input,
all seed 1337). Same protocol: train on pre-2021 observations, validate on 2021-2022.

    pixi run python -m experiments.C_time_encoding_seeds --variant doy --seed 1
"""

import argparse

import yaml

from experiments.train_and_validate import train_and_validate, load_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", choices=("doy", "none", "absolute"), required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

logdir = "output"
experiment_name = "time_encoding"

with open("configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

data_time_encoding = "absolute" if args.variant == "absolute" else "doy"
max_time = 8 * 366 + 1 if args.variant == "absolute" else 366 + 1
embedding_overrides = {"embedding_dim": None} if args.variant == "none" else {}

return_mode = "single"
version = f"time_encoding={args.variant}_seed={args.seed}"

data, dataconfig = load_data(overwrite_args={"time_encoding": data_time_encoding,
                                             "return_mode": return_mode,
                                             "mean": norm_config["mean"],
                                             "stddev": norm_config["stddev"],
                                             "where": "(time < 1609459200)",
                                             "val_where": "(1609459200 <= time and time < 1672531200 and present_2022=1)"
                                             })

train_and_validate("configs/gru_best.yaml",
                   data,
                   dataconfig | {"normalization": "223_g-5k"},
                   logdir,
                   experiment_name=experiment_name,
                   version=version,
                   experiment_file=__file__,
                   model_extra_args={"num_classes": data.num_classes,
                                     "classes": data.classes,
                                     "max_time": max_time} | embedding_overrides,
                   val_return_mode=return_mode,
                   val_years=(2021, 2022),
                   seed=args.seed,
                   )
