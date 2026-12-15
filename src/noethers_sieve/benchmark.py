"""Run a paired noise sweep. Reference equations enter only after discovery."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .core import Law, discover
from .examples import SYSTEMS, simulate

NOISE = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)
TRAIN_SEEDS = range(100, 140, 2)
DRIFT_LIMIT = 0.03
ERROR_LIMIT = 0.02
REFERENCES = {
    "kepler": {
        "L": {"x*vy": 1, "y*vx": -1},
        "E": {"vx^2": 1, "vy^2": 1, "1/r": -2},
        "Ax": {"x*vy^2": 1, "y*vx*vy": -1, "x/r": -1},
        "Ay": {"x*vx*vy": -1, "y*vx^2": 1, "y/r": -1},
    },
    "duffing": {"H": {"x^2": 1, "v^2": 1, "x^4": 0.5}},
    "damped": {},
}


@dataclass(frozen=True)
class Result:
    system: str
    noise: float
    train_seed: int
    test_seed: int
    target: str
    status: str
    coefficient_error: float | None = None
    train_drift: float | None = None
    test_drift: float | None = None


def coefficient_error(terms: dict[str, float], reference: dict[str, int | float]) -> float:
    """Relative L2 residual after fitting one global scale, including sign."""
    if terms.keys() != reference.keys():
        raise ValueError("Coefficient comparison requires identical feature sets")
    actual = np.array([terms[name] for name in reference], dtype=float)
    expected = np.array(list(reference.values()), dtype=float)
    scale = (expected @ actual) / (actual @ actual)
    return float(np.linalg.norm(expected - scale * actual) / np.linalg.norm(expected))


def score(system: str, noise: float, seed: int, laws: list[Law], test) -> list[Result]:
    """Record each reference once. Keep unmatched predictions and null results."""
    run = (system, noise, seed, seed + 1)
    predictions = {frozenset(law.terms): law for law in laws}
    if len(predictions) != len(laws):
        raise ValueError("Expected at most one candidate per support")
    rows = []
    for label, reference in REFERENCES[system].items():
        law = predictions.pop(frozenset(reference), None)
        if law is None:
            rows.append(Result(*run, label, "missing"))
            continue
        error = coefficient_error(law.terms, reference)
        drift = law.drift(test)
        if error > ERROR_LIMIT:
            status = "coefficients"
        elif drift > DRIFT_LIMIT:
            status = "held_out"
        else:
            status = "recovered"
        rows.append(Result(*run, label, status, error, law.train_drift, drift))
    for law in predictions.values():
        rows.append(Result(*run, str(law), "extra", None, law.train_drift, law.drift(test)))
    return rows or [Result(*run, "control", "abstained")]


def trial(system: str, noise: float, seed: int) -> list[Result]:
    train = simulate(system, seed=seed, paths=24, samples=160, noise=noise)
    laws = discover(train.features, train.names, max_terms=3, tolerance=DRIFT_LIMIT)
    test = simulate(system, seed=seed + 1, paths=12, samples=160, noise=noise)
    return score(system, noise, seed, laws, test.features)


def sweep(output: Path, train_seeds=TRAIN_SEEDS, levels=NOISE):
    """Use the same initial conditions and standardized errors at every level."""
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [f.name for f in fields(Result)], lineterminator="\n")
        writer.writeheader()
        print("| Noise SD | L | E | Ax | Ay | H | Damped abstentions | Extras |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for noise in levels:
            counts = Counter()
            for seed in train_seeds:
                for system in SYSTEMS:
                    for row in trial(system, noise, seed):
                        values = asdict(row)
                        for key, value in values.items():
                            if isinstance(value, float):
                                values[key] = f"{value:.9g}"
                        writer.writerow(values)
                        if row.status == "recovered":
                            counts[row.target] += 1
                        elif row.status in {"abstained", "extra"}:
                            counts[row.status] += 1
            scores = [counts[k] for k in ("L", "E", "Ax", "Ay", "H", "abstained", "extra")]
            print("|", noise, "|", " | ".join(map(str, scores)), "|", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("recovery.csv"))
    args = parser.parse_args()
    sweep(args.output)


if __name__ == "__main__":
    main()
