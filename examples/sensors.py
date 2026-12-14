"""Write a two-channel oscillator dataset with a position sensor that also sees velocity."""

import csv
from pathlib import Path

import numpy as np


def write(folder: Path) -> None:
    rng = np.random.default_rng(16)
    for split, count in (("train", 8), ("test", 4)):
        with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            output = csv.writer(file, lineterminator="\n")
            output.writerow(["trajectory", "u", "w"])
            for i in range(count):
                phase = rng.uniform(0, 2 * np.pi)
                t = np.linspace(0, 2 * np.pi, 40, endpoint=False) + phase
                amplitude = rng.uniform(0.5, 2.0)
                x, v = amplitude * np.cos(t), -amplitude * np.sin(t)
                z = np.column_stack((x + 0.4 * v, v)) + rng.normal(0, 0.001, (len(t), 2))
                for u, w in z:
                    output.writerow([f"{split}-{i}", f"{u:.7f}", f"{w:.7f}"])


if __name__ == "__main__":
    write(Path(__file__).parent)
