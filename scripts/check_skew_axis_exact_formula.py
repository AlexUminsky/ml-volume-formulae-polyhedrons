from __future__ import annotations

import numpy as np

from polytopes.geometry.skew_axisymmetric_octahedron import (
    sample_skew_axisymmetric_octahedra,
)
from polytopes.seeds import make_rng


def main() -> None:
    seed = 42
    n = 5000

    rng = make_rng(seed)

    edges_sq, diags_sq, vols_sq = sample_skew_axisymmetric_octahedra(
        n=n,
        rng=rng,
        scale_range=(1.0, 5.0),
        radius_range=(0.5, 2.0),
        height_range=(0.5, 2.0),
        theta_range=(np.pi / 6, 5 * np.pi / 6),
    )

    # В нашем порядке ребер l9 и l10 являются двумя соседними ребрами основания.
    # Теоретически l9 = l12, l10 = l11, но для формулы достаточно взять l9 и l10.
    l9_sq = edges_sq[:, 8]
    l10_sq = edges_sq[:, 9]

    d1_sq = diags_sq[:, 0]
    d2_sq = diags_sq[:, 1]
    d3_sq = diags_sq[:, 2]

    exact_vols_sq = (
        d1_sq
        / 36.0
        * (
            d2_sq * d3_sq
            - (l10_sq - l9_sq) ** 2
        )
    )

    abs_error = np.abs(exact_vols_sq - vols_sq)
    rel_error = abs_error / np.maximum(np.abs(vols_sq), 1e-12)

    print("Exact formula check for skew axisymmetric octahedra")
    print(f"n: {n}")
    print()
    print(f"max absolute error: {abs_error.max():.12e}")
    print(f"mean absolute error: {abs_error.mean():.12e}")
    print(f"median absolute error: {np.median(abs_error):.12e}")
    print()
    print(f"max relative error: {rel_error.max():.12e}")
    print(f"mean relative error: {rel_error.mean():.12e}")
    print(f"median relative error: {np.median(rel_error):.12e}")
    print()
    print("First 5 comparisons:")
    for i in range(5):
        print(
            f"{i}: convex_hull={vols_sq[i]:.12f}, "
            f"formula={exact_vols_sq[i]:.12f}, "
            f"abs_error={abs_error[i]:.12e}"
        )


if __name__ == "__main__":
    main()