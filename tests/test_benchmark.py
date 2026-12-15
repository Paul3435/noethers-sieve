import csv

import numpy as np
import pytest

from noethers_sieve import Law
from noethers_sieve.benchmark import TRAIN_SEEDS, coefficient_error, score, sweep, trial


def test_coefficient_comparison_ignores_sign_scale_and_feature_order():
    ref = {"a": 1, "b": -2}
    assert coefficient_error({"b": 10, "a": -5}, ref) == pytest.approx(0.0)
    assert coefficient_error({"a": 2, "b": 1}, ref) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="identical"):
        coefficient_error({"a": 1}, ref)


def test_wrong_coefficients_and_holdout_failures_are_distinct():
    paths = [np.array([[a, 0], [a + 1, 0]]) for a in (1, 2)]
    a = Law(("x*vy", "y*vx"), (1.0, -0.5), 0.001)
    b = Law(("x*vy", "y*vx"), (1.0, -1.0), 0.001)
    wrong = score("kepler", 0.0, 100, [a], paths)
    failed = score("kepler", 0.0, 100, [b], paths)
    assert [r.status for r in wrong] == ["coefficients", "missing", "missing", "missing"]
    assert failed[0].status == "held_out"
    assert failed[0].test_drift > 0.03
    assert failed[0].train_drift == 0.001


def test_control_counts_all_candidates_even_if_they_fail_on_test():
    paths = [np.array([[0], [1]]), np.array([[1], [3]])]
    empty = score("damped", 0.0, 100, [], paths)
    assert [r.status for r in empty] == ["abstained"]
    extras = score("damped", 0.0, 100, [Law(("v",), (1.0,), 0.01)], paths)
    assert [r.status for r in extras] == ["extra"]
    assert extras[0].test_drift > 0.03


def test_held_out_seeds_do_not_overlap_training_or_demo():
    train = set(TRAIN_SEEDS)
    test = {s + 1 for s in TRAIN_SEEDS}
    assert len(train) == len(test) == 20
    assert train.isdisjoint(test)
    assert (train | test).isdisjoint({7, 8})


def test_one_split_writes_complete_csv_and_table(tmp_path, capsys):
    path = tmp_path / "results.csv"
    sweep(path, train_seeds=[100], levels=[0.0])
    with path.open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert {row["target"] for row in records} == {"L", "E", "Ax", "Ay", "H", "control"}
    assert all(row["test_seed"] == "101" for row in records)
    assert "| 0.0 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |" in capsys.readouterr().out


def test_noise_can_block_recovery():
    assert trial("duffing", 0.05, 100)[0].status == "missing"
