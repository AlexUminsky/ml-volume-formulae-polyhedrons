from __future__ import annotations

import itertools
from math import comb
from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def n_monomials(n_edges: int) -> int:
    if n_edges < 0:
        raise ValueError(f"n_edges must be non-negative, got {n_edges}")
    return comb(n_edges + 2, 3)


def cubic_monomials(edges_squared: FloatArray) -> FloatArray:
    if edges_squared.ndim != 2:
        raise ValueError(
            f"edges_squared must be 2-D (n_samples, n_edges), got shape {edges_squared.shape}"
        )
    n_edges = edges_squared.shape[1]
    triples = list(itertools.combinations_with_replacement(range(n_edges), 3))
    idx = np.array(triples, dtype=np.int64)
    i0 = edges_squared[:, idx[:, 0]]
    i1 = edges_squared[:, idx[:, 1]]
    i2 = edges_squared[:, idx[:, 2]]
    return cast(FloatArray, (i0 * i1 * i2).astype(np.float64, copy=False))


__all__ = ["cubic_monomials", "n_monomials"]
