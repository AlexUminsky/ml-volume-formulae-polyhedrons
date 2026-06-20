from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.octahedron import sample_octahedra
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng

SEED = 42
SIGMA = 0.4
SCALE_RANGE = (1.0, 5.0)
COEF_EPS = 1e-12
PAPER_TARGETS = {
    "r2": 0.98,
    "nnz": 246,
    "alpha": 3162000.0,
    "l1_ratio": 1.0,
    "median_rel_err": 0.048,
}


def build_design_matrix(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = make_rng(seed)
    edges_sq, diags_sq, vols_sq = sample_octahedra(
        n_samples, rng, sigma=SIGMA, scale_range=SCALE_RANGE
    )
    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    X = cubic_monomials(metric_sq)
    return (X, vols_sq)


def stage1_grid_search(n_subsample: int) -> tuple[float, float, float]:
    print(f"\n## Stage 1: full grid on n={n_subsample} subsample (seed={SEED})")
    t0 = time.time()
    X, y = build_design_matrix(n_subsample, SEED)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=SEED)
    grid = make_elasticnet_grid(alpha_range=(100.0, 100000000.0), n_alpha=13)
    grid.fit(X_tr, y_tr)
    wall = time.time() - t0
    best_alpha = float(grid.best_params_["alpha"])
    best_l1 = float(grid.best_params_["l1_ratio"])
    best_cv_mse = -float(grid.best_score_)
    print(f"stage 1 wall: {wall:.0f}s")
    print(f"stage 1 best: alpha={best_alpha:.3e}  l1_ratio={best_l1:.2f}")
    print(f"stage 1 CV mean_test_mse (at best cell): {best_cv_mse:.6e}")
    print(
        f"paper targets (for eyeball): alpha={PAPER_TARGETS['alpha']:.3e}  l1_ratio={PAPER_TARGETS['l1_ratio']:.2f}"
    )
    return (best_alpha, best_l1, wall)


def stage2_refit(best_alpha: float, best_l1: float, n_full: int) -> float:
    print(f"\n## Stage 2: refit single ElasticNet on n={n_full} with frozen hyperparams")
    t0 = time.time()
    X, y = build_design_matrix(n_full, SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    model = ElasticNet(alpha=best_alpha, l1_ratio=best_l1, fit_intercept=False, max_iter=100000)
    model.fit(X_tr, y_tr)
    y_hat = model.predict(X_te)
    coef = np.asarray(model.coef_, dtype=np.float64)
    nnz = int(np.sum(np.abs(coef) > COEF_EPS))
    r2 = float(r2_score(y_te, y_hat))
    mae = float(mean_absolute_error(y_te, y_hat))
    rmse = float(np.sqrt(mean_squared_error(y_te, y_hat)))
    rel_err = np.abs((y_te - y_hat) / y_te)
    median_rel_err = float(np.median(rel_err))
    max_rel_err = float(np.max(rel_err))
    wall = time.time() - t0
    print(f"stage 2 wall: {wall:.0f}s")
    print(f"stage 2 X_train shape: {X_tr.shape}  X_test shape: {X_te.shape}")
    print(f"stage 2 test R²:             {r2:.6f}   (paper: {PAPER_TARGETS['r2']:.3f})")
    print(f"stage 2 nnz:                 {nnz} / 680   (paper: {PAPER_TARGETS['nnz']} / 680)")
    print(f"stage 2 MAE:                 {mae:.4f}")
    print(f"stage 2 RMSE:                {rmse:.4f}")
    print(
        f"stage 2 median rel err:      {median_rel_err:.6f}   (paper: {PAPER_TARGETS['median_rel_err']:.4f})"
    )
    print(f"stage 2 max rel err:         {max_rel_err:.6f}")
    print(f"stage 2 coef L∞:             {float(np.max(np.abs(coef))):.6e}")
    print(f"stage 2 coef L2:             {float(np.linalg.norm(coef)):.6e}")
    return wall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-subsample", type=int, default=10000)
    parser.add_argument("--n-full", type=int, default=100000)
    args = parser.parse_args()
    print("# octa 680 paper protocol reproduction (single seed)")
    print(f"# seed={SEED}  sigma={SIGMA}  scale={SCALE_RANGE}")
    print(f"# n_subsample={args.n_subsample}  n_full={args.n_full}")
    print("# alpha_range truncated to [1e2, 1e8] per pitfall #4")
    t_total = time.time()
    best_alpha, best_l1, _ = stage1_grid_search(args.n_subsample)
    stage2_refit(best_alpha, best_l1, args.n_full)
    print(f"\n## total wall: {time.time() - t_total:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
