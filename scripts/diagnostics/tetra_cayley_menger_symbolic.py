from __future__ import annotations

import itertools

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from polytopes.features.monomials import cubic_monomials
from polytopes.geometry.tetrahedron import sample_tetrahedra
from polytopes.seeds import make_rng

FloatArray = NDArray[np.float64]


def build_symbolic_cm_polynomial() -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    d01, d02, d03, d12, d13, d23 = sp.symbols("d01 d02 d03 d12 d13 d23", positive=True)
    zero = sp.Integer(0)
    one = sp.Integer(1)
    matrix = sp.Matrix(
        [
            [zero, one, one, one, one],
            [one, zero, d01, d02, d03],
            [one, d01, zero, d12, d13],
            [one, d02, d12, zero, d23],
            [one, d03, d13, d23, zero],
        ]
    )
    det_expanded = sp.expand(matrix.det())
    v_squared_poly = sp.expand(det_expanded / sp.Integer(288))
    return (v_squared_poly, (d01, d02, d03, d12, d13, d23))


def extract_symbolic_coefficients(poly: sp.Expr, variables: tuple[sp.Symbol, ...]) -> FloatArray:
    triples = list(itertools.combinations_with_replacement(range(6), 3))
    assert len(triples) == 56
    coeffs: list[float] = []
    for i, j, k in triples:
        monomial = variables[i] * variables[j] * variables[k]
        coeff = sp.simplify(poly.coeff(monomial))
        coeffs.append(float(coeff))
    return np.asarray(coeffs, dtype=np.float64)


def numerical_ground_truth(seed: int = 1234, n_samples: int = 96) -> FloatArray:
    rng = make_rng(seed)
    edges_sq, vols_sq = sample_tetrahedra(n_samples, rng)
    X = cubic_monomials(edges_sq)
    c_num, *_ = np.linalg.lstsq(X, vols_sq, rcond=None)
    return np.asarray(c_num, dtype=np.float64)


def main() -> int:
    print("## Plan 7 Task 5 — tetrahedron Cayley–Menger symbolic ground truth")
    print("\nStep 1: build symbolic V² polynomial via sympy(det M / 288)...")
    poly, variables = build_symbolic_cm_polynomial()
    print(f"  symbolic polynomial has {len(poly.args)} additive terms")
    print("\nStep 2: extract 56 cubic-monomial coefficients (c_symbolic)...")
    c_symbolic = extract_symbolic_coefficients(poly, variables)
    nonzero_mask_sym = np.abs(c_symbolic) > 1e-15
    print(f"  non-zero coefficients: {int(nonzero_mask_sym.sum())} / 56")
    unique_vals = np.unique(np.round(c_symbolic[nonzero_mask_sym], 12))
    print(f"  distinct non-zero values: {unique_vals.tolist()}")
    print(f"  1/144  = {1.0 / 144.0:.12e}")
    print(f"  -1/144 = {-1.0 / 144.0:.12e}")
    print("\nStep 3: recover c_numeric via lstsq on 96 random tetrahedra...")
    c_numeric = numerical_ground_truth()
    nonzero_mask_num = np.abs(c_numeric) > 1e-09
    print(
        f"  non-zero (> 1e-9) coefficients in numerical vector: {int(nonzero_mask_num.sum())} / 56"
    )
    print("\nStep 4: compare the two independent derivations...")
    diff = c_symbolic - c_numeric
    l_inf = float(np.max(np.abs(diff)))
    l_two = float(np.linalg.norm(diff))
    print(f"  L∞(c_symbolic − c_numeric) = {l_inf:.6e}")
    print(f"  L2 (c_symbolic − c_numeric) = {l_two:.6e}")
    max_abs = float(np.max(np.abs(c_symbolic)))
    rel_l_inf = l_inf / max_abs
    print(f"  relative L∞ (/ max |c_symbolic|) = {rel_l_inf:.6e}")
    passed = rel_l_inf < 1e-10
    print(f"\n  VERDICT: {('PASS' if passed else 'FAIL')} (threshold rel L∞ < 1e-10)")
    if passed:
        print("  Symbolic and numerical Cayley–Menger coefficients agree to float64 precision.")
    else:
        print("  DISAGREEMENT — inspect the diff vector before using this as ground truth.")
    print("\nStep 5: support-set overlap...")
    support_sym = frozenset(int(k) for k in np.flatnonzero(nonzero_mask_sym))
    support_num = frozenset(int(k) for k in np.flatnonzero(nonzero_mask_num))
    print(f"  |support_sym ∩ support_num| = {len(support_sym & support_num)}")
    print(f"  |support_sym Δ support_num| = {len(support_sym ^ support_num)}")
    assert support_sym == support_num, (
        f"support sets disagree: symbolic {support_sym}, numerical {support_num}"
    )
    print("  Supports agree exactly.")
    print("\n## Done.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
