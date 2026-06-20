from __future__ import annotations

import argparse
import sys
import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from numpy.typing import NDArray

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.axisymmetric_octahedron import sample_axisymmetric_octahedra
from polytopes.geometry.octahedron import sample_octahedra
from polytopes.metrics import regression_report
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng


FloatArray = NDArray[np.float64]


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


_DEFAULT_GRID: dict[str, Any] = {
    "alpha_range": (100.0, 100000000.0),
    "n_alpha": 13,
}


def _make_features(edges_sq: FloatArray, diags_sq: FloatArray) -> FloatArray:
    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    return cubic_monomials(metric_sq)


def _make_general_dataset(
    n: int,
    rng: np.random.Generator,
    *,
    sigma: float,
    scale_range: tuple[float, float],
) -> tuple[FloatArray, FloatArray]:
    edges_sq, diags_sq, vols_sq = sample_octahedra(
        n=n,
        rng=rng,
        sigma=sigma,
        scale_range=scale_range,
    )

    X = _make_features(edges_sq, diags_sq)
    y = vols_sq

    return X, y


def _make_axisymmetric_dataset(
    n: int,
    rng: np.random.Generator,
    *,
    scale_range: tuple[float, float],
    radius_range: tuple[float, float],
    height_range: tuple[float, float],
) -> tuple[FloatArray, FloatArray]:
    edges_sq, diags_sq, vols_sq = sample_axisymmetric_octahedra(
        n=n,
        rng=rng,
        scale_range=scale_range,
        radius_range=radius_range,
        height_range=height_range,
    )

    X = _make_features(edges_sq, diags_sq)
    y = vols_sq

    return X, y


def _fit_and_evaluate(
    X_train: FloatArray,
    y_train: FloatArray,
    X_test: FloatArray,
    y_test: FloatArray,
    *,
    grid_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    reports: dict[str, dict[str, float]] = {}

    enet = make_elasticnet_grid(**grid_config or _DEFAULT_GRID)
    enet.fit(X_train, y_train)

    enet_pred = enet.predict(X_test)
    enet_report = regression_report(y_test, enet_pred)

    enet_coef = np.asarray(enet.best_estimator_.coef_, dtype=np.float64)
    enet_report["nnz"] = float(np.sum(np.abs(enet_coef) > 1e-12))
    enet_report["n_features"] = float(enet_coef.size)
    enet_report["best_alpha"] = float(enet.best_params_["alpha"])
    enet_report["best_l1_ratio"] = float(enet.best_params_["l1_ratio"])

    reports["elasticnet"] = enet_report

    ridge = Ridge(alpha=1.0, fit_intercept=False)
    ridge.fit(X_train, y_train)

    ridge_report = regression_report(y_test, ridge.predict(X_test))
    ridge_report["nnz"] = float(X_train.shape[1])
    ridge_report["n_features"] = float(X_train.shape[1])

    reports["ridge"] = ridge_report

    return reports


def run(
    n_train: int = 5000,
    n_test: int = 2000,
    seed: int = 42,
    *,
    sigma: float = 0.4,
    scale_range: tuple[float, float] = (1.0, 5.0),
    radius_range: tuple[float, float] = (0.5, 2.0),
    height_range: tuple[float, float] = (0.5, 2.0),
) -> dict[str, dict[str, dict[str, float]]]:
    rng = make_rng(seed)

    X_general_train, y_general_train = _make_general_dataset(
        n=n_train,
        rng=rng,
        sigma=sigma,
        scale_range=scale_range,
    )

    X_general_test, y_general_test = _make_general_dataset(
        n=n_test,
        rng=rng,
        sigma=sigma,
        scale_range=scale_range,
    )

    X_axis_train, y_axis_train = _make_axisymmetric_dataset(
        n=n_train,
        rng=rng,
        scale_range=scale_range,
        radius_range=radius_range,
        height_range=height_range,
    )

    X_axis_test, y_axis_test = _make_axisymmetric_dataset(
        n=n_test,
        rng=rng,
        scale_range=scale_range,
        radius_range=radius_range,
        height_range=height_range,
    )

    scenarios = {
        "general_to_general": (
            X_general_train,
            y_general_train,
            X_general_test,
            y_general_test,
        ),
        "axis_to_axis": (
            X_axis_train,
            y_axis_train,
            X_axis_test,
            y_axis_test,
        ),
        "general_to_axis": (
            X_general_train,
            y_general_train,
            X_axis_test,
            y_axis_test,
        ),
        "axis_to_general": (
            X_axis_train,
            y_axis_train,
            X_general_test,
            y_general_test,
        ),
    }

    results: dict[str, dict[str, dict[str, float]]] = {}

    for scenario_name, (X_train, y_train, X_test, y_test) in scenarios.items():
        print(f"\n=== {scenario_name} ===")
        scenario_report = _fit_and_evaluate(
            X_train,
            y_train,
            X_test,
            y_test,
        )

        results[scenario_name] = scenario_report

        for model_name, metrics in scenario_report.items():
            print(f"[{model_name}] {metrics}")

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transfer experiment between general and axisymmetric octahedra"
    )

    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--sigma", type=float, default=0.4)

    parser.add_argument("--scale-min", type=float, default=1.0)
    parser.add_argument("--scale-max", type=float, default=5.0)

    parser.add_argument("--radius-min", type=float, default=0.5)
    parser.add_argument("--radius-max", type=float, default=2.0)

    parser.add_argument("--height-min", type=float, default=0.5)
    parser.add_argument("--height-max", type=float, default=2.0)

    args = parser.parse_args(argv)

    run(
        n_train=args.n_train,
        n_test=args.n_test,
        seed=args.seed,
        sigma=args.sigma,
        scale_range=(args.scale_min, args.scale_max),
        radius_range=(args.radius_min, args.radius_max),
        height_range=(args.height_min, args.height_max),
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())