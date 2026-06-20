from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV


def make_elasticnet_grid(
    *,
    alpha_range: tuple[float, float] = (0.001, 1000.0),
    n_alpha: int = 7,
    l1_ratios: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0),
    cv: int = 5,
    max_iter: int = 100000,
    n_jobs: int = -1,
) -> GridSearchCV:
    if n_alpha < 1:
        raise ValueError(f"n_alpha must be >= 1, got {n_alpha}")
    alphas = np.logspace(np.log10(alpha_range[0]), np.log10(alpha_range[1]), n_alpha)
    param_grid: dict[str, Any] = {"alpha": alphas, "l1_ratio": list(l1_ratios)}
    estimator = ElasticNet(fit_intercept=False, max_iter=max_iter)
    return GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )


__all__ = ["make_elasticnet_grid"]
