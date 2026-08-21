#! /bin/env python3
import argparse
import torch
import datetime
from sen2classification.hierarchical_model import HierarchicalModel
from sen2classification.models.classifiers import SBERTClassifier

parser = argparse.ArgumentParser()
parser.add_argument("dir")
parser.add_argument("--ckpts", nargs="*", help="Path to model checkpoints. First model is parent, following are child "
                                               "models. Insert `None` in the list of child models where the parent "
                                               "model outputs the background class.")
parser.add_argument("--qai", default=0, type=int, help="Quality assurance information integer flag")
parser.add_argument("--device", default="cpu", type=str, help="Processing device")
parser.add_argument("--max-embed", default=3225, type=int, help="Maximum temporal embedding size")
parser.add_argument("--num-classes", nargs="*", type=int, help="Number of classes per child model")
parser.add_argument("-o", dest="outfile", default=None,
                    help="Output file path including name and extension. If none is given, a file <input folder>.tif will be crated in the input folder.")

args = parser.parse_args()

ckpts = [None if p == "None" else p for p in args.ckpts]

model = HierarchicalModel.from_checkpoints(SBERTClassifier,
                                           ckpts[0],
                                           SBERTClassifier,
                                           ckpts[1:],
                                           num_classes=args.num_classes,
                                           device=args.device,
                                           max_embedding_size=args.max_embed,
                                           )
model = model.eval()
model = model.to(args.device)
model.class_offset = model.class_offset.to(args.device)
model = torch.compile(model)

model.predict_timeseries_slow(args.dir,
                              output_filepath=args.outfile,
                              qai=args.qai,
                              seq_len=128,
                              batch_size=1000,
                              t0=datetime.date(2016, 1, 1))

