from __future__ import annotations

import numpy as np

CANONICAL_SEEDS: tuple[int, ...] = (0, 1, 42, 123, 2024, 2026)


def make_rng(seed: int) -> np.random.Generator:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be a plain int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(seed)


__all__ = ["CANONICAL_SEEDS", "make_rng"]
