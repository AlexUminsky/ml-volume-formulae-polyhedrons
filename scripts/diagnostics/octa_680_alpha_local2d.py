from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.octahedron import sample_octahedra
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng

SEED = 42
SIGMA = 0.4
SCALE_RANGE = (1.0, 5.0)
ALPHAS: tuple[float, ...] = (
    100000.0,
    316200.0,
    1000000.0,
    3162000.0,
    10000000.0,
    31620000.0,
    100000000.0,
)
L1_RATIOS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


def run_one_n(n_samples: int) -> None:
    print(f"\n# local 2D alpha probe  n={n_samples}  seed={SEED}")
    t0 = time.time()
    rng = make_rng(SEED)
    edges_sq, diags_sq, vols_sq = sample_octahedra(
        n_samples, rng, sigma=SIGMA, scale_range=SCALE_RANGE
    )
    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    X = cubic_monomials(metric_sq)
    y = vols_sq
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=SEED)
    grid = make_elasticnet_grid(
        alpha_range=(ALPHAS[0], ALPHAS[-1]), n_alpha=len(ALPHAS), l1_ratios=L1_RATIOS
    )
    grid.fit(X_tr, y_tr)
    cv_results = grid.cv_results_
    params = cv_results["params"]
    means = np.asarray(cv_results["mean_test_score"], dtype=np.float64)
    stds = np.asarray(cv_results["std_test_score"], dtype=np.float64)
    print(f"{'alpha':>12}  {'l1_ratio':>8}  {'mean_test_neg_mse':>18}  {'std':>12}")
    for p, m, s in zip(params, means, stds, strict=True):
        print(f"{p['alpha']:12.3e}  {p['l1_ratio']:8.2f}  {m:18.6e}  {s:12.3e}")
    best_idx = int(np.argmax(means))
    best = params[best_idx]
    best_mean = means[best_idx]
    best_std = stds[best_idx]
    within_1sigma = sum(1 for m in means if m >= best_mean - best_std)
    print(
        f"\nbest  alpha={best['alpha']:.3e}  l1={best['l1_ratio']:.2f}  mean={best_mean:.6e}  std={best_std:.3e}"
    )
    print(f"cells within 1 sigma of the best: {within_1sigma} / {len(means)}")
    print(f"wall {time.time() - t0:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=[500, 5000],
        help="sample counts to probe (default 500 5000)",
    )
    args = parser.parse_args()
    for n_val in args.n:
        run_one_n(int(n_val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
