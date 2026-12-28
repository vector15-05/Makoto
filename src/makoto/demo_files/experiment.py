"""Train the demo's logistic regression in plain Python, on the CPU."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

LEARNING_RATE = 0.05
EPOCHS = 3


def load(path):
    with path.open(newline="") as file:
        return [[float(cell) for cell in row] for row in csv.reader(file)]


parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

rng = random.Random(args.seed)
train, test = load(args.data / "train.csv"), load(args.data / "test.csv")
if args.smoke:
    train, test = train[:20], test[:20]

weights = [rng.gauss(0, 0.1), rng.gauss(0, 0.1)]
bias = 0.0
for epoch in range(1 if args.smoke else EPOCHS):
    rng.shuffle(train)
    for x, y, label in train:
        score = weights[0] * x + weights[1] * y + bias
        error = 1 / (1 + math.exp(-score)) - label
        weights[0] -= LEARNING_RATE * error * x
        weights[1] -= LEARNING_RATE * error * y
        bias -= LEARNING_RATE * error
    print(f"epoch {epoch + 1} done")

correct = sum((weights[0] * x + weights[1] * y + bias > 0) == (label == 1) for x, y, label in test)
metrics = {
    "metric_name": "test_accuracy",
    "metric_value": 100 * correct / len(test),
    "metric_unit": "percent",
    "peak_vram_gb": 0.0,
}
(args.out / "metrics.json").write_text(json.dumps(metrics))
print(f"test accuracy {metrics['metric_value']:.2f}%")
