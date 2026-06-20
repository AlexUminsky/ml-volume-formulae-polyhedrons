from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.octahedron import sample_octahedra
from polytopes.models.elasticnet import make_elasticnet_grid
from polytopes.seeds import make_rng

CANONICAL_SEEDS: tuple[int, ...] = (0, 1, 42, 123, 2024, 2026)
SIGMA = 0.4
SCALE_RANGE = (1.0, 5.0)
COEF_EPS = 1e-12


@dataclass(frozen=True)
class SeedResult:
    seed: int
    best_alpha: float
    best_l1_ratio: float
    nnz: int
    r2_test: float
    support: frozenset[int]
    wall_sec: float


def run_one_seed(seed: int, n_samples: int) -> SeedResult:
    t_start = time.time()
    rng = make_rng(seed)
    edges_sq, diags_sq, vols_sq = sample_octahedra(
        n_samples, rng, sigma=SIGMA, scale_range=SCALE_RANGE
    )
    metric_sq = np.concatenate([edges_sq, diags_sq], axis=1)
    X = cubic_monomials(metric_sq)
    y = vols_sq
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    grid = make_elasticnet_grid(alpha_range=(100.0, 100000000.0), n_alpha=13)
    grid.fit(X_tr, y_tr)
    coef = np.asarray(grid.best_estimator_.coef_, dtype=np.float64)
    support = frozenset(int(k) for k in np.flatnonzero(np.abs(coef) > COEF_EPS))
    return SeedResult(
        seed=seed,
        best_alpha=float(grid.best_params_["alpha"]),
        best_l1_ratio=float(grid.best_params_["l1_ratio"]),
        nnz=len(support),
        r2_test=float(r2_score(y_te, grid.predict(X_te))),
        support=support,
        wall_sec=time.time() - t_start,
    )


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a and (not b):
        return 1.0
    return len(a & b) / len(a | b)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="samples per seed (default 500)")
    args = parser.parse_args()
    n_samples: int = args.n
    print(f"# octa 680 six-seed stability probe  n={n_samples}  sigma={SIGMA}  scale={SCALE_RANGE}")
    t0 = time.time()
    results: list[SeedResult] = []
    for seed in CANONICAL_SEEDS:
        r = run_one_seed(seed, n_samples)
        results.append(r)
        print(
            f"seed={r.seed:5d}  alpha={r.best_alpha:.3e}  l1={r.best_l1_ratio:.2f}  nnz={r.nnz:4d}/680  R2={r.r2_test:.6f}  ({r.wall_sec:.0f}s)",
            flush=True,
        )
    supports = [r.support for r in results]
    print("\n-- Pairwise Jaccard IoU --")
    print("        " + "  ".join(f"{s:>6d}" for s in CANONICAL_SEEDS))
    for i, si in enumerate(CANONICAL_SEEDS):
        row = [f"{jaccard(supports[i], supports[j]):6.3f}" for j in range(len(CANONICAL_SEEDS))]
        print(f"{si:>6d}  " + "  ".join(row))
    inter = frozenset.intersection(*supports)
    union = frozenset.union(*supports)
    print(f"\nGlobal 6-way intersection: {len(inter)} / 680")
    print(f"Global 6-way union:        {len(union)} / 680")
    if union:
        print(f"Global intersection / union = {len(inter) / len(union):.3f}")
    nnzs = np.array([r.nnz for r in results], dtype=np.float64)
    alphas = np.array([r.best_alpha for r in results], dtype=np.float64)
    l1s = np.array([r.best_l1_ratio for r in results], dtype=np.float64)
    r2s = np.array([r.r2_test for r in results], dtype=np.float64)
    print("\n-- Aggregate --")
    print(f"nnz           : mean={nnzs.mean():.1f}  std={nnzs.std(ddof=0):.1f}")
    print(f"best_alpha    : mean={alphas.mean():.3e}  std={alphas.std(ddof=0):.3e}")
    print(f"best_l1_ratio : mean={l1s.mean():.3f}  std={l1s.std(ddof=0):.3f}")
    print(f"R2_test       : mean={r2s.mean():.6f}  std={r2s.std(ddof=0):.6f}")
    print(f"\nTotal wall time: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
