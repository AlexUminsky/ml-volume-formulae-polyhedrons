from __future__ import annotations

import argparse
import sys
from typing import Any

from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.tetrahedron import sample_tetrahedra
from polytopes.metrics import regression_report
from polytopes.models.baselines import make_baselines
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng


def run(
    n: int = 2000,
    seed: int = 42,
    *,
    include_boosting: bool = True,
    grid_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    rng = make_rng(seed)
    edges_sq, vols_sq = sample_tetrahedra(n, rng)
    X = cubic_monomials(edges_sq)
    y = vols_sq
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    reports: dict[str, dict[str, float]] = {}
    enet = make_elasticnet_grid(**grid_config or {})
    enet.fit(X_train, y_train)
    reports["elasticnet"] = regression_report(y_test, enet.predict(X_test))
    for name, model in make_baselines(seed=seed, include_boosting=include_boosting).items():
        model.fit(X_train, y_train)
        reports[name] = regression_report(y_test, model.predict(X_test))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tetrahedron Sabitov experiment")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-boosting", action="store_true")
    args = parser.parse_args(argv)
    reports = run(n=args.n, seed=args.seed, include_boosting=not args.no_boosting)
    for model_name, metrics in reports.items():
        print(f"[{model_name}] {metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
