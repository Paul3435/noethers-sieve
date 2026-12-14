import numpy as np
import pytest

from noethers_sieve import discover
from noethers_sieve.examples import simulate


def test_kepler_finds_energy_angular_momentum_and_eccentricity_vector():
    train = simulate("kepler")
    test = simulate("kepler", seed=8, paths=12)
    laws = discover(train.features, train.names)
    expected = [
        {"x*vy": 1, "y*vx": -1},
        {"vx^2": 1, "vy^2": 1, "1/r": -2},
        {"x*vy^2": 1, "y*vx*vy": -1, "x/r": -1},
        {"x*vx*vy": 1, "y*vx^2": -1, "y/r": 1},
    ]
    assert len(laws) == len(expected)
    for terms in expected:
        (law,) = [law for law in laws if law.terms.keys() == terms.keys()]
        assert law.terms == pytest.approx(terms, abs=0.005)
        assert law.drift(test.features) < 0.02


def test_missing_reciprocal_feature_blocks_kepler_energy():
    case = simulate("kepler", noise=0)
    # Restrict to quadratic monomials. Only angular momentum is representable.
    laws = discover([x[:, :14] for x in case.features], case.names[:14], tolerance=1e-8)
    assert len(laws) == 1
    assert set(laws[0].terms) == {"x*vy", "y*vx"}


def test_damping_breaks_the_learned_energy():
    case = simulate("duffing")
    damped = simulate("damped")
    (law,) = discover(case.features, case.names)
    assert law.terms == pytest.approx({"x^2": 1, "v^2": 1, "x^4": 0.5}, abs=0.005)
    assert law.drift(damped.features) > 0.4
    assert not discover(damped.features, damped.names)


def test_mixed_trajectory_ids_destroy_conservation():
    case = simulate("duffing")
    z = np.stack(case.features)
    mixed = np.random.default_rng(1).permutation(z.reshape(-1, z.shape[-1])).reshape(z.shape)
    assert not discover(mixed, case.names)
