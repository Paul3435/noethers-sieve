import numpy as np
import pytest

from noethers_sieve import Law, discover, polynomial_library


def circles():
    paths = []
    for r, n in [(0.8, 41), (1.3, 93), (1.7, 151), (2.4, 45)]:
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        paths.append(r * np.column_stack((np.cos(t), np.sin(t))))
    return paths


def test_recover_quadratic_without_derivatives():
    features, names = polynomial_library(circles(), ("x", "y"), 2)
    assert names == ("x", "y", "x^2", "x*y", "y^2")
    (law,) = discover(features, names, tolerance=1e-10)
    assert law.terms == pytest.approx({"x^2": 1.0, "y^2": 1.0})
    assert law.train_drift < 1e-12
    assert np.allclose(law.evaluate(features[0]), 0.8**2)
    assert not discover(features, names, max_terms=1)


def test_unit_changes_are_undone_in_reported_coefficients():
    paths = [p**2 * [0.002, 500] for p in circles()]
    (law,) = discover(paths, ["a", "b"])
    assert law.terms["b"] == pytest.approx(0.002 / 500)
    assert law.drift(paths) < 1e-12


def test_long_paths_do_not_outvote_short_paths():
    a, b = np.array([[0], [1]]), np.array([[3], [4]])
    law = Law(("x",), (1.0,), 0.0)
    assert law.drift([a, b]) == pytest.approx(1 / np.sqrt(10))
    assert law.drift([np.tile(a, (100, 1)), b]) == pytest.approx(law.drift([a, b]))


def test_singular_identity_and_global_constants_are_excluded():
    data = [np.column_stack((p[:, 0], 2 * p[:, 0], np.ones(len(p)))) for p in circles()]
    assert not discover(data, ["x", "twice_x", "one"])
    assert not discover([p[:, 2:] for p in data], ["one"])
    with pytest.raises(ValueError, match="entire evaluation"):
        Law(("one",), (1.0,), 0).drift([p[:, 2:] for p in data])


def test_minimal_supports_exclude_redundant_supersets():
    paths = [np.column_stack((np.full(len(p), k), p)) for k, p in enumerate(circles())]
    (law,) = discover(paths, ("fixed", "x", "y"))
    assert law.terms == {"fixed": 1.0}


def test_permuting_rows_within_each_path_preserves_fit():
    rng = np.random.default_rng(42)
    paths = [rng.permutation(p**2) for p in circles()]
    (law,) = discover(paths, ("x2", "y2"))
    assert law.train_drift < 1e-12


def test_incompatible_inputs_and_budget():
    paths = circles()
    with pytest.raises(ValueError, match="at least two trajectories"):
        discover(paths[:1], ("x", "y"))
    with pytest.raises(ValueError, match="same|columns"):
        discover(paths, ("x",))
    with pytest.raises(ValueError, match="unique"):
        discover(paths, ("x", "x"))
    with pytest.raises(ValueError, match="limit"):
        discover(paths, ("x", "y"), max_supports=2)
    with pytest.raises(ValueError, match="tolerance"):
        discover(paths, ("x", "y"), tolerance=1)
    with pytest.raises(ValueError, match="degree"):
        polynomial_library(paths, ("x", "y"), -1)
    paths[1][10, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        discover(paths, ("x", "y"))
