from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.octahedron import sample_octahedra
from polytopes.models.baselines import make_baselines
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng

DEFAULT_SEED = 42
N_SAMPLES = 1000
SIGMA = 0.4
SCALE_RANGE = (1.0, 5.0)
COEF_EPS = 1e-12


@dataclass(frozen=True)
class ModelScore:
    model: str
    r2: float
    mae: float
    rmse: float
    median_rel_err: float
    max_rel_err: float
    nnz: int | None
    extra: str


def _coef_nnz(estimator: BaseEstimator) -> int | None:
    inner = getattr(estimator, "best_estimator_", estimator)
    coef = getattr(inner, "coef_", None)
    if coef is None:
        return None
    arr = np.asarray(coef, dtype=np.float64)
    return int(np.sum(np.abs(arr) > COEF_EPS))


def _score(model_name: str, est: BaseEstimator, X_te, y_te, extra: str) -> ModelScore:
    y_hat = est.predict(X_te)
    rel = np.abs((y_te - y_hat) / y_te)
    return ModelScore(
        model=model_name,
        r2=float(r2_score(y_te, y_hat)),
        mae=float(mean_absolute_error(y_te, y_hat)),
        rmse=float(np.sqrt(mean_squared_error(y_te, y_hat))),
        median_rel_err=float(np.median(rel)),
        max_rel_err=float(np.max(rel)),
        nnz=_coef_nnz(est),
        extra=extra,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    args = parser.parse_args()
    seed: int = args.seed
    n_samples: int = args.n
    print(
        f"# octa 680 single-seed model comparison smoke  n={n_samples}  seed={seed}  sigma={SIGMA}  scale={SCALE_RANGE}"
    )
    t_total = time.time()
    rng = make_rng(seed)
    edges_sq, diags_sq, vols_sq = sample_octahedra(
        n_samples, rng, sigma=SIGMA, scale_range=SCALE_RANGE
    )
    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    X = cubic_monomials(metric_sq)
    y = vols_sq
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    scores: list[ModelScore] = []
    t0 = time.time()
    enet = make_elasticnet_grid(alpha_range=(100.0, 100000000.0), n_alpha=13)
    enet.fit(X_tr, y_tr)
    extra = f"α={enet.best_params_['alpha']:.2e} λ={enet.best_params_['l1_ratio']:.2f}"
    scores.append(_score("elasticnet", enet.best_estimator_, X_te, y_te, extra))
    print(f"elasticnet grid search fit: {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    for name, model in make_baselines(seed=seed, include_boosting=True).items():
        t_m = time.time()
        model.fit(X_tr, y_tr)
        best = getattr(model, "best_params_", None)
        base_extra = "" if best is None else " ".join(f"{k}={v}" for k, v in best.items())
        scores.append(_score(name, model, X_te, y_te, base_extra))
        print(f"baseline {name:14s} fit: {time.time() - t_m:.1f}s", flush=True)
    print(f"baselines total: {time.time() - t1:.0f}s")
    print(
        f"\n  {'model':14s}  {'R²':>10s}  {'MAE':>10s}  {'RMSE':>10s}  {'medRE':>10s}  {'maxRE':>10s}  {'nnz':>9s}  extra"
    )
    for s in scores:
        nnz_str = f"{s.nnz:4d}/680" if s.nnz is not None else "   N/A "
        print(
            f"  {s.model:14s}  {s.r2:10.6f}  {s.mae:10.4f}  {s.rmse:10.4f}  {s.median_rel_err:10.6f}  {s.max_rel_err:10.4f}  {nnz_str}  {s.extra}"
        )
    print(f"\ntotal wall: {time.time() - t_total:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
