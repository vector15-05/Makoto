import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.datasets import MNIST

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

torch.manual_seed(args.seed)


def load(train):
    data = MNIST(args.data, train=train)
    return data.data[:, None].float().div(255).cuda(), data.targets.cuda()


(images, labels), (test_images, test_labels) = load(True), load(False)
if args.smoke:
    test_images, test_labels = test_images[:500], test_labels[:500]
model = nn.Sequential(
    *[nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2)],
    *[nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2)],
    *[nn.Flatten(), nn.Linear(1600, 10)],
).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
order = torch.randperm(len(images), device="cuda").split(128)
for batch in order[:5] if args.smoke else order:
    loss = nn.functional.cross_entropy(model(images[batch]), labels[batch])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    guesses = torch.cat([model(part).argmax(1) for part in test_images.split(1000)])
accuracy = 100 * (guesses == test_labels).float().mean().item()
print(f"accuracy {accuracy:.2f}%")
metrics = {
    "metric_name": "test_accuracy",
    "metric_value": accuracy,
    "metric_unit": "percent",
    "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3,
}
(args.out / "metrics.json").write_text(json.dumps(metrics))
