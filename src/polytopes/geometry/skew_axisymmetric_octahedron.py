from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError

from polytopes.geometry.octahedron import DIAGONAL_PAIRS, EDGE_PAIRS

FloatArray = NDArray[np.float64]


_EDGE_SET: frozenset[tuple[int, int]] = frozenset(EDGE_PAIRS)


def _hull_edges(simplices: NDArray[np.int32]) -> frozenset[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()

    for tri in simplices:
        a, b, c = (int(v) for v in tri)

        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((u, v) if u < v else (v, u))

    return frozenset(edges)


def _build_vertices(
    rx: float,
    ry: float,
    theta: float,
    h_top: float,
    h_bottom: float,
    scale: float,
) -> FloatArray:
    u = np.array([rx, 0.0, 0.0], dtype=np.float64)
    v = np.array(
        [
            ry * np.cos(theta),
            ry * np.sin(theta),
            0.0,
        ],
        dtype=np.float64,
    )

    vertices = np.array(
        [
            [0.0, 0.0, h_top],
            [0.0, 0.0, -h_bottom],
            u,
            -u,
            v,
            -v,
        ],
        dtype=np.float64,
    )

    return cast(FloatArray, vertices * scale)


def sample_skew_axisymmetric_octahedra(
    n: int,
    rng: np.random.Generator,
    *,
    scale_range: tuple[float, float] = (1.0, 5.0),
    radius_range: tuple[float, float] = (0.5, 2.0),
    height_range: tuple[float, float] = (0.5, 2.0),
    theta_range: tuple[float, float] = (np.pi / 6, 5 * np.pi / 6),
    min_volume: float = 1e-6,
    max_attempts: int = 100000,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    edge_i = np.array([i for i, _ in EDGE_PAIRS], dtype=np.int64)
    edge_j = np.array([j for _, j in EDGE_PAIRS], dtype=np.int64)

    diag_i = np.array([i for i, _ in DIAGONAL_PAIRS], dtype=np.int64)
    diag_j = np.array([j for _, j in DIAGONAL_PAIRS], dtype=np.int64)

    collected_edges: list[FloatArray] = []
    collected_diags: list[FloatArray] = []
    collected_vols: list[float] = []

    attempts = 0

    while len(collected_vols) < n:
        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                f"Failed to generate {n} valid skew axisymmetric octahedra "
                f"after {max_attempts} attempts."
            )

        scale = float(rng.uniform(scale_range[0], scale_range[1]))
        rx = float(rng.uniform(radius_range[0], radius_range[1]))
        ry = float(rng.uniform(radius_range[0], radius_range[1]))
        theta = float(rng.uniform(theta_range[0], theta_range[1]))
        h_top = float(rng.uniform(height_range[0], height_range[1]))
        h_bottom = float(rng.uniform(height_range[0], height_range[1]))

        vertices = _build_vertices(
            rx=rx,
            ry=ry,
            theta=theta,
            h_top=h_top,
            h_bottom=h_bottom,
            scale=scale,
        )

        try:
            hull = ConvexHull(vertices)
        except QhullError:
            continue

        if len(hull.vertices) != 6:
            continue

        if len(hull.simplices) != 8:
            continue

        if hull.volume < min_volume:
            continue

        if _hull_edges(hull.simplices) != _EDGE_SET:
            continue

        edge_diffs = vertices[edge_i] - vertices[edge_j]
        edges_sq = np.sum(edge_diffs * edge_diffs, axis=1)

        diag_diffs = vertices[diag_i] - vertices[diag_j]
        diags_sq = np.sum(diag_diffs * diag_diffs, axis=1)

        collected_edges.append(edges_sq.astype(np.float64, copy=False))
        collected_diags.append(diags_sq.astype(np.float64, copy=False))
        collected_vols.append(float(hull.volume**2))

    edges_out = np.stack(collected_edges, axis=0)
    diags_out = np.stack(collected_diags, axis=0)
    vols_out = np.asarray(collected_vols, dtype=np.float64)

    return edges_out, diags_out, vols_out


__all__ = ["sample_skew_axisymmetric_octahedra"]