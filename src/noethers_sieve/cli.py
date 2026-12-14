"""Run a synthetic experiment or search a pair of trajectory CSVs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .core import discover
from .examples import SYSTEMS, simulate
from .features import polynomial_library
from .plot import figure


def read_paths(file: Path):
    groups = {}
    with file.open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.reader(fp)
        header = next(rows, [])
        if len(header) < 2 or header[0] != "trajectory":
            raise ValueError(f"{file} must start with trajectory and feature names")
        for i, row in enumerate(rows, start=2):
            if len(row) != len(header) or not row[0].strip():
                raise ValueError(f"Malformed row {i} in {file}")
            groups.setdefault(row[0].strip(), []).append([float(v) for v in row[1:]])
    return tuple(header[1:]), groups


def from_csv(args):
    variables, training = read_paths(args.train)
    test_vars, testing = read_paths(args.test)
    if variables != test_vars:
        raise ValueError("Both files need the same column names in the same order")
    if set(training).intersection(testing):
        raise ValueError("Training and test trajectory IDs must be disjoint")
    train, names = polynomial_library(training.values(), variables, args.degree)
    test, _ = polynomial_library(testing.values(), variables, args.degree)
    return train, test, names


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--max-terms", type=int, default=3, help="Support size limit (default 3)"
    )
    common.add_argument("--tolerance", type=float, default=0.03, help="Training drift cutoff")
    common.add_argument("--json", type=Path, help="Write full coefficients and scores")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", parents=[common], help="Run an example with a fresh split"
    )
    demo.add_argument("system", choices=SYSTEMS)
    demo.add_argument("--seed", type=int, default=7, help="Test uses seed + 1")
    demo.add_argument(
        "--noise", type=float, default=0.001, help="State noise standard deviation"
    )
    demo.add_argument("--svg", type=Path, help="Plot held-out predictions")
    fit = commands.add_parser("fit", parents=[common], help="Learn from grouped CSV files")
    fit.add_argument("train", type=Path)
    fit.add_argument("test", type=Path)
    fit.add_argument("--degree", type=int, default=1, help="Maximum monomial degree")
    return parser


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            training = simulate(args.system, seed=args.seed, noise=args.noise)
            heldout = simulate(args.system, seed=args.seed + 1, noise=args.noise, paths=12)
            train, test, names = training.features, heldout.features, training.names
        else:
            train, test, names = from_csv(args)
        laws = discover(train, names, max_terms=args.max_terms, tolerance=args.tolerance)
        report = {
            "configuration": {k: v for k, v in vars(args).items() if k not in ("json", "svg")},
            "training_paths": len(train),
            "test_paths": len(test),
            "features": names,
            "candidates": [],
        }
        print(f"{len(train)} training paths | {len(test)} held out | {len(names)} features")
        if not laws:
            print("No candidate passed the training threshold.")
        else:
            print("   train      test    expression")
        for law in laws:
            drift = law.drift(test)
            report["candidates"].append(
                {
                    "coefficients": law.terms,
                    "train_drift": law.train_drift,
                    "test_drift": drift,
                }
            )
            print(f"{law.train_drift:8.3%}  {drift:8.3%}    {law}")
        if args.json:
            args.json.write_text(
                json.dumps(report, indent=2, default=str, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        if args.command == "demo" and args.svg:
            args.svg.write_text(figure(args.system, heldout, laws), encoding="utf-8")
    except (OSError, ValueError, np.linalg.LinAlgError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
