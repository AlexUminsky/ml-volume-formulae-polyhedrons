from __future__ import annotations

import csv
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.skew_axisymmetric_octahedron import (
    sample_skew_axisymmetric_octahedra,
)
from polytopes.metrics import regression_report
from polytopes.seeds import make_rng


def make_feature_names() -> list[str]:
    base_names = [
        *(f"l{i}^2" for i in range(1, 13)),
        *(f"d{i}^2" for i in range(1, 4)),
    ]

    names = []

    for i, j, k in combinations_with_replacement(range(len(base_names)), 3):
        names.append(f"{base_names[i]} * {base_names[j]} * {base_names[k]}")

    return names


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

    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    X = cubic_monomials(metric_sq)
    y = vols_sq

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
    )

    model = ElasticNet(
        alpha=10000000.0,
        l1_ratio=0.6,
        fit_intercept=False,
        max_iter=100000,
        tol=1e-4,
        selection="cyclic",
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    report = regression_report(y_test, pred)

    coef = np.asarray(model.coef_, dtype=float)
    names = make_feature_names()

    selected = []

    for idx, value in enumerate(coef):
        if abs(value) > 1e-12:
            selected.append(
                {
                    "feature_index": idx,
                    "feature": names[idx],
                    "coefficient": value,
                    "abs_coefficient": abs(value),
                }
            )

    selected = sorted(
        selected,
        key=lambda row: row["abs_coefficient"],
        reverse=True,
    )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    csv_path = out_dir / "skew_axis_sparse_formula_coefficients.csv"
    txt_path = out_dir / "skew_axis_sparse_formula_coefficients.txt"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature_index",
                "feature",
                "coefficient",
                "abs_coefficient",
            ],
        )
        writer.writeheader()
        writer.writerows(selected)

    with txt_path.open("w", encoding="utf-8") as f:
        f.write("Model quality:\n")
        f.write(str(report))
        f.write("\n\n")
        f.write(f"Non-zero coefficients: {len(selected)} / {len(coef)}\n\n")
        f.write("Selected terms:\n")

        for row in selected:
            f.write(
                f"{row['feature_index']:>4} | "
                f"{row['coefficient']:> .12e} | "
                f"{row['feature']}\n"
            )

    print("Model quality:")
    print(report)

    print()
    print(f"Non-zero coefficients: {len(selected)} / {len(coef)}")
    print(f"Saved csv to: {csv_path}")
    print(f"Saved txt to: {txt_path}")

    print()
    print("Selected terms:")
    for row in selected:
        print(
            f"{row['feature_index']:>4} | "
            f"{row['coefficient']:> .12e} | "
            f"{row['feature']}"
        )


if __name__ == "__main__":
    main()