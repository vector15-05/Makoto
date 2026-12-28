import argparse

from torchvision.datasets import MNIST

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
args = parser.parse_args()
MNIST(args.data, train=True, download=True)
