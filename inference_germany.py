import os.path
import yaml
import torch
import numpy as np
from argparse import ArgumentParser
from sen2classification.models.transformer import SBERTClassifier
from datetime import date


def get_parser():
    parser = ArgumentParser()
    parser.add_argument("--input-folder", "-i", dest="input_folder", type=str)
    parser.add_argument("--output-folder", "-o", dest="output_folder", type=str)
    parser.add_argument("--checkpoint", dest="checkpoint", type=str)
    parser.add_argument("--model-config", dest="model_config", type=str)
    parser.add_argument("--data-config",  dest="data_config", type=str)
    parser.add_argument("--qai", dest="qai", type=int)
    parser.add_argument("--sequence-length", dest="sequence_length", type=int)
    parser.add_argument("--tmin-data", dest="tmin_data", type=str,
                        help="Starting time for loading data. Format: yyyy-mm-dd")
    parser.add_argument("--tmax-data", dest="tmax_data", type=str,
                        help="Ending time for loading data (exclusive). Format: yyyy-mm-dd")
    parser.add_argument("--tmin-inference", dest="tmin_inference", type=str, default="",
                        help="Starting time for inference. Format: yyyy-mm-dd. Default: tmin_data")
    parser.add_argument("--tmax-inference", dest="tmax_inference", type=str, default="",
                        help="Ending time for inference (exclusive). Format: yyyy-mm-dd. Default: tmax_data")
    return parser


def main():
    args = get_parser().parse_args()
    input_folder = args.input_folder
    output_folder = args.output_folder
    ckpt = args.checkpoint
    model_config_path = args.model_config
    data_config_path = args.data_config
    qai = args.qai
    sequence_length = args.sequence_length
    tmin_data = date(*[int(x) for x in args.tmin_data.split("-")])
    tmax_data = date(*[int(x) for x in args.tmax_data.split("-")])
    tmin_inference = date(*[int(x) for x in args.tmin_inference.split("-")]) if args.tmin_inference else tmin_data
    tmax_inference = date(*[int(x) for x in args.tmax_inference.split("-")]) if args.tmax_inference else tmax_data

    with open(model_config_path, "r") as f:
        model_config = yaml.safe_load(f)

    with open(data_config_path, "r") as f:
        data_config = yaml.safe_load(f)

    with open("configs/statistics_223_g-5k.yaml", "r") as f:
        normalization = yaml.safe_load(f)["data"]
        mean   = np.array(normalization["mean"]).astype(np.float32)
        stddev = np.array(normalization["stddev"]).astype(np.float32)

    model_params = model_config["model"]#["init_args"]
    # model = SBERTClassifier.load_from_checkpoint(ckpt, num_classes=14, **model_params)
    model = SBERTClassifier.load_from_checkpoint(ckpt, **model_params)

    model.eval()
    model = torch.compile(model)
    model = model.to("cuda")

    output_filepath = os.path.join(output_folder, f"{os.path.basename(input_folder)}.tif")
    model.predict_force_folder(input_folder,
                               seq_len=sequence_length,
                               qai=qai,
                               output_filepath=output_filepath,
                               verbose=False,
                               time_encoding=data_config["data"]["time_encoding"],
                               mean=mean,
                               stddev=stddev,
                               batch_size=2048,
                               tmin_data=tmin_data,
                               tmax_data=tmax_data,
                               tmin_inference=tmin_inference,
                               tmax_inference=tmax_inference)

#%%
main()