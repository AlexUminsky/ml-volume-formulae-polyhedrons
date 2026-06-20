from __future__ import annotations

from typing import Any

import lightgbm
import numpy as np
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

_SCORING = "neg_mean_squared_error"
_LINEAR_ALPHAS = np.logspace(-3, 8, 12)


def make_baselines(*, seed: int = 42, include_boosting: bool = True) -> dict[str, Any]:
    baselines: dict[str, Any] = {
        "ridge": GridSearchCV(
            Ridge(fit_intercept=False),
            {"alpha": _LINEAR_ALPHAS},
            cv=5,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        ),
        "lasso": GridSearchCV(
            Lasso(fit_intercept=False, max_iter=100000),
            {"alpha": _LINEAR_ALPHAS},
            cv=5,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        ),
        "decision_tree": GridSearchCV(
            DecisionTreeRegressor(random_state=seed),
            {
                "max_depth": [5, 10, 20, None],
                "min_samples_leaf": [1, 5, 20],
            },
            cv=5,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        ),
        "random_forest": GridSearchCV(
            RandomForestRegressor(random_state=seed, n_jobs=1),
            {
                "n_estimators": [100, 300],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 5],
            },
            cv=3,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        ),
    }
    if include_boosting:
        baselines["xgboost"] = GridSearchCV(
            xgboost.XGBRegressor(
                tree_method="hist",
                random_state=seed,
                verbosity=0,
                n_jobs=1,
            ),
            {
                "n_estimators": [100, 300],
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.1],
            },
            cv=3,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        )
        baselines["lightgbm"] = GridSearchCV(
            lightgbm.LGBMRegressor(
                random_state=seed,
                verbose=-1,
                n_jobs=1,
                min_child_samples=5,
            ),
            {
                "n_estimators": [100, 300],
                "num_leaves": [15, 31],
                "learning_rate": [0.05, 0.1],
            },
            cv=3,
            scoring=_SCORING,
            n_jobs=-1,
            refit=True,
        )
    return baselines


__all__ = ["make_baselines"]
