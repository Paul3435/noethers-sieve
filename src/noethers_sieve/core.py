"""Find sparse linear combinations of features that stay constant along paths."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]


def _paths(trajectories: Iterable[ArrayLike], width: int) -> list[Matrix]:
    paths = [np.asarray(path, dtype=float) for path in trajectories]
    if len(paths) < 2:
        raise ValueError("Provide at least two trajectories with different initial conditions")
    for x in paths:
        if x.ndim != 2 or x.shape[1] != width or len(x) < 2:
            raise ValueError(f"Every trajectory needs at least two rows and {width} columns")
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite measurement in trajectory")
    return paths


def _moments(paths: list[Matrix]) -> tuple[Matrix, Matrix]:
    """Population covariances under uniform path, then uniform sample weighting."""
    # Subtract a common reference before averaging to reduce cancellation.
    shifted = [p - paths[0][0] for p in paths]
    means = np.stack([p.mean(axis=0) for p in shifted])
    within = np.zeros((means.shape[1], means.shape[1]))
    for path, center in zip(shifted, means):
        dx = path - center
        within += dx.T @ dx / len(path)
    within /= len(paths)
    means -= means.mean(axis=0)
    total = within + means.T @ means / len(paths)
    return within, total


@dataclass(frozen=True)
class Law:
    """Coefficients use the original feature units and the supplied column order."""

    names: tuple[str, ...]
    coefficients: tuple[float, ...]
    train_drift: float

    @property
    def terms(self) -> dict[str, float]:
        return {k: v for k, v in zip(self.names, self.coefficients) if v != 0.0}

    def evaluate(self, trajectory: ArrayLike) -> Matrix:
        return np.asarray(trajectory, dtype=float) @ np.asarray(self.coefficients)

    def drift(self, trajectories: Iterable[ArrayLike]) -> float:
        """RMS within-path variation / total standard deviation. Smaller is better."""
        paths = _paths(trajectories, len(self.names))
        w, t = _moments([self.evaluate(x)[:, None] for x in paths])
        if t[0, 0] <= 0:
            raise ValueError("The candidate is constant across the entire evaluation set")
        return float(np.sqrt(w[0, 0] / t[0, 0]))

    def __str__(self) -> str:
        result = ""
        for name, value in self.terms.items():
            if result:
                result += " - " if value < 0 else " + "
            elif value < 0:
                result = "-"
            if abs(value) != 1.0:
                if name.startswith("1/"):
                    result += f"{abs(value):.5g}{name[1:]}"
                    continue
                result += f"{abs(value):.5g} "
            result += name
        return result


def _direction(within: Matrix, total: Matrix) -> Matrix | None:
    """Minimize the generalized Rayleigh quotient on a fixed support."""
    vals, basis = np.linalg.eigh(total)
    # Reject identities like u - (2u)/2. They satisfy every path by construction.
    if vals[0] <= vals[-1] * 1e-10:
        return None
    whitening = basis / np.sqrt(vals)
    reduced = whitening.T @ within @ whitening
    _, vecs = np.linalg.eigh((reduced + reduced.T) / 2)
    return whitening @ vecs[:, 0]


def discover(
    trajectories: Iterable[ArrayLike],
    names: Sequence[str],
    *,
    max_terms: int = 3,
    tolerance: float = 0.03,
    max_supports: int = 50_000,
) -> list[Law]:
    """Enumerate inclusion-minimal supports passing the training drift threshold.

    Paths may have different lengths. Keep independent paths for scoring with
    Law.drift. Search is exhaustive up to max_terms, subject to max_supports.
    """
    names = tuple(names)
    if not names or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("Provide non-empty feature names")
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique")
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1)")
    if not isinstance(max_terms, int) or max_terms < 1:
        raise ValueError("max_terms must be a positive integer")
    paths = _paths(trajectories, len(names))
    within, total = _moments(paths)
    scales = np.sqrt(np.diag(total))
    if not np.isfinite(scales).all():
        raise ValueError("Covariance overflow. Rescale your features.")
    live = np.flatnonzero(scales > 0)
    if not len(live):
        return []
    sizes = range(1, min(max_terms, len(live)) + 1)
    count = sum(comb(len(live), size) for size in sizes)
    if count > max_supports:
        raise ValueError(f"Search needs {count:,} supports, over the {max_supports:,} limit")
    scales[scales == 0] = 1.0
    for cov in (within, total):
        cov /= scales[:, None]
        cov /= scales[None, :]

    accepted: list[Law] = []
    supports: set[tuple[int, ...]] = set()
    for size in sizes:
        for cols in combinations(live, size):
            if any(part in supports for k in range(1, size) for part in combinations(cols, k)):
                continue
            idx = np.ix_(cols, cols)
            direction = _direction(within[idx], total[idx])
            if direction is None:
                continue
            # Cheap prefilter, then score on the original samples to avoid loss
            # of precision near a null direction of the covariance matrix.
            if direction @ within[idx] @ direction > tolerance**2 + 1e-10:
                continue
            raw = direction / scales[list(cols)]
            weights = np.zeros(len(names))
            weights[list(cols)] = raw / raw[0] if raw[0] != 0 else raw / np.max(abs(raw))
            law = Law(names, tuple(map(float, weights)), 0.0)
            drift = law.drift(paths)
            if drift <= tolerance:
                supports.add(cols)
                accepted.append(Law(names, law.coefficients, drift))
    return sorted(accepted, key=lambda law: (len(law.terms), law.train_drift))
