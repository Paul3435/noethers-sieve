"""Feature dictionaries for trajectories with arbitrary sample intervals."""

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from numpy.typing import ArrayLike

from .core import Matrix, _paths


def polynomial_library(
    trajectories: Iterable[ArrayLike],
    variables: Sequence[str],
    degree: int = 2,
) -> tuple[list[Matrix], tuple[str, ...]]:
    """Lift each path into nonconstant monomials up to a total degree."""
    variables = tuple(variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("Supply unique variable names")
    if not isinstance(degree, int) or not 1 <= degree <= 8:
        raise ValueError("degree must be an integer from 1 to 8")
    n = len(variables)
    if comb(n + degree, degree) - 1 > 512:
        raise ValueError("Feature library would exceed 512 columns")
    paths = _paths(trajectories, n)
    terms = [
        term
        for k in range(1, degree + 1)
        for term in combinations_with_replacement(range(n), k)
    ]

    def label(term):
        return "*".join(
            variables[j] if power == 1 else f"{variables[j]}^{power}"
            for j, power in Counter(term).items()
        )

    lifted = [np.column_stack([np.prod(p[:, term], axis=1) for term in terms]) for p in paths]
    return lifted, tuple(map(label, terms))
