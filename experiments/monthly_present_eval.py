"""Re-evaluate the temporal-CV monthly GRU runs on the present_2022=1 subset.

The full-series temporal protocol (`C_time_encoding.py`) validates only on pixels still
present in 2022; the monthly dataset carries no such flag, so the monthly temporal-CV runs
evaluated on all validation pixel-years. This script loads each run's best checkpoint and
recomputes the 2021/2022 metrics restricted to trees with present_2022=1 in the main
parquet, making the monthly numbers comparable to the full-series ones. Results land next
to the originals as `eval/cm_S2GNFI_present_{year}_{subset}.csv` plus
`eval/present_report.txt`.

    pixi run python -m experiments.monthly_present_eval --variant doy --fold 0
"""

import argparse
import os
import re

import duckdb
import numpy as np
import torch

import experiments.gru_monthly as gm
from experiments.gru_monthly import evaluate, format_report, load_fold_setup, load_sequences, make_loader
from sen2classification import utils

gm.MONTHLY_DATASET = os.environ.get("MONTHLY_DATASET", gm.MONTHLY_DATASET)
MAIN_DATASET = os.environ.get("MAIN_DATASET", "/tmp/S2GNFI_V1.parquet")

RUN = "output/gru_monthly_temporal_GRU/time_encoding={variant}_cross_val={fold}"
EVAL_YEARS = (2021, 2022)


def present_lookup(tree_ids):
    frame = duckdb.sql(
        f"SELECT DISTINCT tree_id, present_2022 FROM '{MAIN_DATASET}'"
    ).df()
    table = dict(zip(frame["tree_id"].to_numpy(), frame["present_2022"].to_numpy()))
    return np.array([bool(table.get(t, False)) for t in tree_ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("doy", "none"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()

    run = RUN.format(variant=args.variant, fold=args.fold)
    with open(os.path.join(run, "eval", "validation_report.txt")) as handle:
        best = re.search(r"Best checkpoint: (\S+)", handle.read()).group(1)
    checkpoint = os.path.join(run, "checkpoints", best)

    setup = load_fold_setup(args.fold, fold_oc=False)
    boa, doy, mask, labels, meta = load_sequences(setup)
    enough_months = meta["n_valid_months"] >= setup["min_valid_months"]
    eval_mask = (np.isin(meta["tnr"], setup["val_ids"]) & enough_months
                 & np.isin(meta["year"], EVAL_YEARS))

    embedding_overrides = ({"embedding_dim": None} if args.variant == "none"
                           else {"embedding_type": "concat", "embedding_dim": 256,
                                 "max_time": 367})
    model, _ = utils.instantiate_model_from_config(
        gm.MODEL_CONFIG, num_classes=len(setup["classes"]), classes=setup["classes"],
        **embedding_overrides)
    state_dict = torch.load(checkpoint, map_location="cpu")["state_dict"]
    model.load_state_dict(state_dict)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    loader = make_loader(boa, doy, mask, labels, meta,
                         np.flatnonzero(eval_mask), 512, shuffle=False)
    predictions = []
    with torch.no_grad():
        for _, b, d, m, _ in loader:
            logits = model(b.to(device), d.to(device), m.to(device))
            predictions.append(torch.argmax(logits, dim=1).cpu().numpy())
    predictions = np.concatenate(predictions)

    truth = labels[eval_mask]
    is_pure = meta["is_pure"][eval_mask].astype(bool)
    year_of = meta["year"][eval_mask]
    present = present_lookup(meta["tree_id"][eval_mask])
    print(f"eval samples: {len(truth):,}, present_2022: {present.sum():,}")

    results = []
    for year in EVAL_YEARS:
        sel = (year_of == year) & present
        results.append(evaluate(predictions[sel], truth[sel], setup["classes"],
                                f"{year}, all plots"))
        results.append(evaluate(predictions[sel & is_pure], truth[sel & is_pure],
                                setup["classes"], f"{year}, pure plots"))

    eval_dir = os.path.join(run, "eval")
    for result in results:
        year = result["name"].split(",")[0]
        suffix = "pure" if "pure" in result["name"] else "all"
        np.savetxt(os.path.join(eval_dir, f"cm_S2GNFI_present_{year}_{suffix}.csv"),
                   result["confusion_matrix"], delimiter=",", fmt="%d")
    report = "\n\n".join(format_report(r, setup["classes"]) for r in results)
    with open(os.path.join(eval_dir, "present_report.txt"), "w") as handle:
        handle.write(f"Evaluation years: {EVAL_YEARS} (present_2022=1 subset only)\n")
        handle.write(f"Checkpoint: {best}\n\n{report}\n")
    for result in results:
        if "all" in result["name"]:
            print(f"{result['name']}: acc {result['accuracy']:.4f} "
                  f"({result['n_samples']:,} samples)")


if __name__ == "__main__":
    main()
