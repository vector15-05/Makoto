"""Make the demo data: two overlapping clouds of points."""

import argparse
import csv
import random
from pathlib import Path

CENTRE = 1.06  # puts the class centres 3 standard deviations apart


def write_points(path, count, rng):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        for index in range(count):
            label = index % 2
            centre = CENTRE if label else -CENTRE
            writer.writerow([rng.gauss(centre, 1), rng.gauss(centre, 1), label])


parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
args = parser.parse_args()

rng = random.Random(0)
write_points(args.data / "train.csv", 400, rng)
write_points(args.data / "test.csv", 2000, rng)
print("wrote 400 training and 2000 test points")
