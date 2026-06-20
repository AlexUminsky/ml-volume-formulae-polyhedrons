from __future__ import annotations

import argparse
import sys
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.skew_axisymmetric_octahedron import (
    sample_skew_axisymmetric_octahedra,
)
from polytopes.metrics import regression_report
from polytopes.seeds import make_rng


FloatArray = NDArray[np.float64]

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_sparse_elasticnet_grid(
    *,
    alpha_range: tuple[float, float] = (100.0, 100000000.0),
    n_alpha: int = 13,
    l1_ratios: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    cv: int = 5,
    n_jobs: int = -1,
) -> GridSearchCV:
    alphas = np.logspace(
        np.log10(alpha_range[0]),
        np.log10(alpha_range[1]),
        n_alpha,
    )

    model = ElasticNet(
        fit_intercept=False,
        max_iter=100000,
        tol=1e-4,
        selection="cyclic",
    )

    return GridSearchCV(
        estimator=model,
        param_grid={
            "alpha": alphas,
            "l1_ratio": list(l1_ratios),
        },
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )


def run(
    n: int = 5000,
    seed: int = 42,
    *,
    scale_range: tuple[float, float] = (1.0, 5.0),
    radius_range: tuple[float, float] = (0.5, 2.0),
    height_range: tuple[float, float] = (0.5, 2.0),
    theta_range: tuple[float, float] = (np.pi / 6, 5 * np.pi / 6),
) -> dict[str, dict[str, float]]:
    rng = make_rng(seed)

    edges_sq, diags_sq, vols_sq = sample_skew_axisymmetric_octahedra(
        n=n,
        rng=rng,
        scale_range=scale_range,
        radius_range=radius_range,
        height_range=height_range,
        theta_range=theta_range,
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

    enet = make_sparse_elasticnet_grid()
    enet.fit(X_train, y_train)

    enet_report = regression_report(y_test, enet.predict(X_test))

    coef = np.asarray(enet.best_estimator_.coef_, dtype=np.float64)
    enet_report["nnz"] = float(np.sum(np.abs(coef) > 1e-12))
    enet_report["n_features"] = float(coef.size)
    enet_report["best_alpha"] = float(enet.best_params_["alpha"])
    enet_report["best_l1_ratio"] = float(enet.best_params_["l1_ratio"])

    reports["sparse_elasticnet"] = enet_report

    ridge = Ridge(alpha=1.0, fit_intercept=False)
    ridge.fit(X_train, y_train)

    ridge_report = regression_report(y_test, ridge.predict(X_test))
    ridge_report["nnz"] = float(X_train.shape[1])
    ridge_report["n_features"] = float(X_train.shape[1])

    reports["ridge"] = ridge_report

    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Skew axisymmetric octahedron volume learning experiment"
    )

    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--scale-min", type=float, default=1.0)
    parser.add_argument("--scale-max", type=float, default=5.0)

    parser.add_argument("--radius-min", type=float, default=0.5)
    parser.add_argument("--radius-max", type=float, default=2.0)

    parser.add_argument("--height-min", type=float, default=0.5)
    parser.add_argument("--height-max", type=float, default=2.0)

    parser.add_argument("--theta-min", type=float, default=np.pi / 6)
    parser.add_argument("--theta-max", type=float, default=5 * np.pi / 6)

    args = parser.parse_args(argv)

    reports = run(
        n=args.n,
        seed=args.seed,
        scale_range=(args.scale_min, args.scale_max),
        radius_range=(args.radius_min, args.radius_max),
        height_range=(args.height_min, args.height_max),
        theta_range=(args.theta_min, args.theta_max),
    )

    for model_name, metrics in reports.items():
        print(f"[{model_name}] {metrics}")

    return 0


if __name__ == "__main__":
    sys.exit(main())