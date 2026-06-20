from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.axisymmetric_octahedron import sample_axisymmetric_octahedra
from polytopes.metrics import regression_report
from polytopes.models.baselines import make_baselines
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng


_DEFAULT_AXIS_GRID: dict[str, Any] = {
    "alpha_range": (100.0, 100000000.0),
    "n_alpha": 13,
}


def run(
    n: int = 5000,
    seed: int = 42,
    *,
    scale_range: tuple[float, float] = (1.0, 5.0),
    radius_range: tuple[float, float] = (0.5, 2.0),
    height_range: tuple[float, float] = (0.5, 2.0),
    include_boosting: bool = False,
    grid_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    rng = make_rng(seed)

    edges_sq, diags_sq, vols_sq = sample_axisymmetric_octahedra(
        n=n,
        rng=rng,
        scale_range=scale_range,
        radius_range=radius_range,
        height_range=height_range,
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

    reports: dict[str, dict[str, float]] = {}

    enet = make_elasticnet_grid(**grid_config or _DEFAULT_AXIS_GRID)
    enet.fit(X_train, y_train)

    reports["elasticnet"] = regression_report(y_test, enet.predict(X_test))

    enet_coef = np.asarray(enet.best_estimator_.coef_, dtype=np.float64)
    reports["elasticnet"]["nnz"] = float(np.sum(np.abs(enet_coef) > 1e-12))
    reports["elasticnet"]["n_features"] = float(enet_coef.size)
    reports["elasticnet"]["best_alpha"] = float(enet.best_params_["alpha"])
    reports["elasticnet"]["best_l1_ratio"] = float(enet.best_params_["l1_ratio"])

    for name, model in make_baselines(seed=seed, include_boosting=include_boosting).items():
        model.fit(X_train, y_train)
        reports[name] = regression_report(y_test, model.predict(X_test))

    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Axisymmetric octahedron volume learning experiment"
    )

    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-min", type=float, default=1.0)
    parser.add_argument("--scale-max", type=float, default=5.0)
    parser.add_argument("--radius-min", type=float, default=0.5)
    parser.add_argument("--radius-max", type=float, default=2.0)
    parser.add_argument("--height-min", type=float, default=0.5)
    parser.add_argument("--height-max", type=float, default=2.0)
    parser.add_argument("--include-boosting", action="store_true")

    args = parser.parse_args(argv)

    reports = run(
        n=args.n,
        seed=args.seed,
        scale_range=(args.scale_min, args.scale_max),
        radius_range=(args.radius_min, args.radius_max),
        height_range=(args.height_min, args.height_max),
        include_boosting=args.include_boosting,
    )

    for model_name, metrics in reports.items():
        print(f"[{model_name}] {metrics}")

    return 0


if __name__ == "__main__":
    sys.exit(main())