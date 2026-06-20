from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FloatArray = NDArray[np.float64]


def relative_error(y_true: FloatArray, y_pred: FloatArray, *, epsilon: float = 1e-12) -> FloatArray:
    denom = np.maximum(np.abs(y_true), epsilon)
    return cast(FloatArray, np.abs(y_true - y_pred) / denom)


def regression_report(
    y_true: FloatArray, y_pred: FloatArray, *, head_quantile: float = 0.1
) -> dict[str, float]:
    rel = relative_error(y_true, y_pred)
    abs_y = np.abs(y_true)
    if abs_y.size > 0 and 0.0 < head_quantile < 1.0:
        threshold = float(np.quantile(abs_y, head_quantile))
        head_mask = abs_y >= threshold
    else:
        head_mask = np.ones_like(abs_y, dtype=bool)
    rel_head = rel[head_mask] if head_mask.any() else rel
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rel_err_median": float(np.median(rel)),
        "rel_err_max": float(np.max(rel)),
        "rel_err_p99": float(np.percentile(rel, 99)),
        "rel_err_median_head": float(np.median(rel_head)),
        "rel_err_max_head": float(np.max(rel_head)),
        "rel_err_p99_head": float(np.percentile(rel_head, 99)),
    }


__all__ = ["regression_report", "relative_error"]
