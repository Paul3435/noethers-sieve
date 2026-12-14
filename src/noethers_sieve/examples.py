"""Synthetic experiments. Only the simulator knows the equations of motion."""

from dataclasses import dataclass

import numpy as np

from .core import Matrix
from .features import polynomial_library

SYSTEMS = ("kepler", "duffing", "damped")


@dataclass(frozen=True)
class Experiment:
    states: list[Matrix]
    features: list[Matrix]
    names: tuple[str, ...]
    labels: tuple[str, str]


def _ellipses(rng, paths, samples):
    """Planar Kepler orbits, GM=1. Use eccentric anomaly, not uniform time."""
    angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    for _ in range(paths):
        a = rng.uniform(0.65, 2.4)
        e = rng.uniform(0.12, 0.72)
        phi, phase = rng.uniform(0, 2 * np.pi, 2)
        c, s = np.cos(angles + phase), np.sin(angles + phase)
        h = np.sqrt(1 - e**2)
        pos = a * np.column_stack((c - e, h * s))
        speed = rng.choice([-1, 1]) / (np.sqrt(a) * (1 - e * c))
        vel = np.column_stack((-s, h * c)) * speed[:, None]
        rotation = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
        yield np.column_stack((pos @ rotation, vel @ rotation))


def _oscillators(rng, paths, samples, damping):
    """Split viscous damping around velocity Verlet for x'' = -x - x³ - γx'."""
    dt = 0.005
    decay = np.exp(-0.5 * dt * damping)
    x = rng.uniform(-1.6, 1.6, paths)
    v = rng.uniform(-1.5, 1.5, paths)
    states = np.empty((paths, samples, 2))
    for j in range(samples):
        states[:, j, 0] = x
        states[:, j, 1] = v
        for _ in range(16):
            v *= decay
            v -= 0.5 * dt * (x + x**3)
            x += dt * v
            v -= 0.5 * dt * (x + x**3)
            v *= decay
    yield from states


def simulate(
    system: str, *, seed: int = 7, noise: float = 0.001, paths: int = 24, samples: int = 160
) -> Experiment:
    """Add Gaussian errors to dimensionless state coordinates before lifting."""
    if system not in SYSTEMS:
        raise ValueError(f"Unknown system {system}")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and nonnegative")
    if paths < 2 or samples < 2:
        raise ValueError("Need at least two trajectories and two samples")
    initial, errors = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    if system == "kepler":
        clean = _ellipses(initial, paths, samples)
    else:
        clean = _oscillators(initial, paths, samples, 0.22 if system == "damped" else 0)
    states = [p + errors.normal(0.0, noise, p.shape) for p in clean]
    if system == "kepler":
        features, names = polynomial_library(states, ("x", "y", "vx", "vy"), degree=3)
        for i, z in enumerate(states):
            x, y = z[:, 0], z[:, 1]
            r = np.hypot(x, y)
            features[i] = np.column_stack((features[i], 1 / r, x / r, y / r))
        return Experiment(states, features, names + ("1/r", "x/r", "y/r"), ("x", "y"))
    features, names = polynomial_library(states, ("x", "v"), degree=4)
    return Experiment(states, features, names, ("x", "v"))
