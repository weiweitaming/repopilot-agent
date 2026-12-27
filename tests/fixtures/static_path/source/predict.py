import argparse
import torch

def train():
    import training_only
    torch.zeros(1).cuda()

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint")
parser.add_argument("--input-file")
parser.add_argument("--device", default="cpu")
args = parser.parse_args()
torch.zeros(1, device=args.device)
model = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
print(open(args.input_file).read())
