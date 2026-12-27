import torch
import argparse

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--input-file")
    args = parser.parse_args()
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.cuda()
    print(open(args.input_file).read())
