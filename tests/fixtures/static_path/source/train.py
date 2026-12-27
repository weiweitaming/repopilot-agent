import torch
import training_only
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--save-path")
args = parser.parse_args()
torch.save(torch.zeros(1).cuda(), args.save_path)
