import yaml
from experiments.train_and_validate import train_and_validate, load_data

logdir = "output"
experiment_name = "time_encoding"

with open(f"configs/statistics_223_g-5k.yaml") as f:
    norm_config = yaml.safe_load(f)["data"]

return_mode = "single"

version = "time_encoding=none"

data, dataconfig = load_data(overwrite_args={"time_encoding": "doy",
                                             "return_mode": return_mode,
                                             "mean": norm_config["mean"],
                                             "stddev": norm_config["stddev"],
                                             "where": "(time < 1609459200)",
                                             "val_where": "(1609459200 <= time and time < 1672531200 and present_2022=1)"
                                             })

# embedding_dim=None disables the positional/time embedding entirely, so the
# GRU never sees the time stamps (see GRU.forward: embed_time is False).
train_and_validate("configs/gru_best.yaml",
                   data,
                   dataconfig | {"normalization": "223_g-5k"},
                   logdir,
                   experiment_name=experiment_name,
                   version=version,
                   experiment_file=__file__,
                   model_extra_args={"num_classes": data.num_classes,
                                     "classes": data.classes,
                                     "embedding_dim": None},
                   val_return_mode=return_mode,
                   val_years=(2021, 2022)
                   )
