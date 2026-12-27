"""Exact 3x3 matrix-multiplication tensor benchmark and ER-22 structural test.

Tensor convention:
  T[(i,j),(k,l),(m,n)] = 1 iff i=m, j=k, l=n.
Factors U,V,W have shape (9,r), with T_hat[a,b,c] = sum_s U[a,s]V[b,s]W[c,s].
Exact routines accept only int/Fraction factors; floats belong in numerical diagnostics.
"""
from fractions import Fraction
from math import sqrt
from typing import Sequence

Scalar = int | Fraction

# Laderman's 23 products. Each factor is a tuple of (row-major index, coefficient).
PRODUCTS = (
    (((0,1),(1,1),(2,1),(3,-1),(4,-1),(7,-1),(8,-1)), ((4,1),)),
    (((0,1),(3,-1)), ((1,-1),(4,1))),
    (((4,1),), ((0,-1),(1,1),(3,1),(4,-1),(5,-1),(6,-1),(8,1))),
    (((0,-1),(3,1),(4,1)), ((0,1),(1,-1),(4,1))),
    (((3,1),(4,1)), ((0,-1),(1,1))),
    (((0,1),), ((0,1),)),
    (((0,-1),(6,1),(7,1)), ((0,1),(2,-1),(5,1))),
    (((0,-1),(6,1)), ((2,1),(5,-1))),
    (((6,1),(7,1)), ((0,-1),(2,1))),
    (((0,1),(1,1),(2,1),(4,-1),(5,-1),(6,-1),(7,-1)), ((5,1),)),
    (((7,1),), ((0,-1),(2,1),(3,1),(4,-1),(5,-1),(6,-1),(7,1))),
    (((2,-1),(7,1),(8,1)), ((4,1),(6,1),(7,-1))),
    (((2,1),(8,-1)), ((4,1),(7,-1))),
    (((2,1),), ((6,1),)),
    (((7,1),(8,1)), ((6,-1),(7,1))),
    (((2,-1),(4,1),(5,1)), ((5,1),(6,1),(8,-1))),
    (((2,1),(5,-1)), ((5,1),(8,-1))),
    (((4,1),(5,1)), ((6,-1),(8,1))),
    (((1,1),), ((3,1),)),
    (((5,1),), ((7,1),)),
    (((3,1),), ((2,1),)),
    (((6,1),), ((1,1),)),
    (((8,1),), ((8,1),)),
)
OUTPUTS = (
    (6,14,19), (1,4,5,6,12,14,15), (6,7,9,10,14,16,18),
    (2,3,4,6,14,16,17), (2,4,5,6,20), (14,16,17,18,21),
    (6,7,8,11,12,13,14), (12,13,14,15,22), (6,7,8,9,23),
)


def target_tensor():
    T = [[[0 for _ in range(9)] for _ in range(9)] for _ in range(9)]
    for i in range(3):
        for j in range(3):
            for ell in range(3):
                T[3*i+j][3*j+ell][3*i+ell] = 1
    return T


def laderman_23_factors():
    r = len(PRODUCTS)
    U, V, W = ([[0]*r for _ in range(9)] for _ in range(3))
    for s, (left, right) in enumerate(PRODUCTS):
        for i, a in left:
            U[i][s] = a
        for i, b in right:
            V[i][s] = b
    for out, ids in enumerate(OUTPUTS):
        for s in ids:
            W[out][s-1] = 1
    return U, V, W


def _rank(U, V, W):
    rs = []
    for name, F in zip(("U","V","W"), (U,V,W)):
        if len(F) != 9 or not F or len({len(row) for row in F}) != 1:
            raise ValueError(f"{name} must be a nonempty 9-by-r matrix")
        rs.append(len(F[0]))
    if len(set(rs)) != 1:
        raise ValueError(f"factor ranks differ: {rs}")
    return rs[0]


def _exact(values, name):
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
            raise TypeError(f"{name} contains {type(x).__name__}; exact verifier accepts int/Fraction only")


def _report_scalar(x):
    if isinstance(x, Fraction) and x.denominator != 1:
        return f"{x.numerator}/{x.denominator}"
    return int(x)


def reconstruct_exact(U, V, W):
    r = _rank(U,V,W)
    _exact((x for F in (U,V,W) for row in F for x in row), "factors")
    return [[[sum(U[a][s]*V[b][s]*W[c][s] for s in range(r))
              for c in range(9)] for b in range(9)] for a in range(9)]


def verify_exact(U, V, W):
    got, target = reconstruct_exact(U,V,W), target_tensor()
    errors = [got[a][b][c]-target[a][b][c]
              for a in range(9) for b in range(9) for c in range(9)]
    bad = [abs(e) for e in errors if e != 0]
    return {"rank": _rank(U,V,W), "entries_checked": 729,
            "target_nonzeros": 27, "mismatches": len(bad),
            "max_abs_error": _report_scalar(max(bad, default=0)),
            "exact": not bad}


def build_ZP_exact(U, V):
    """Integer-basis version of V3: Z is 72-by-r, P is 9-by-r."""
    if len(U) != 9 or len(V) != 9 or not U or not V:
        raise ValueError("U and V must each have 9 rows")
    ranks = {len(row) for F in (U,V) for row in F}
    if len(ranks) != 1 or 0 in ranks:
        raise ValueError("U,V must be rectangular with the same positive column count")
    _exact((x for F in (U,V) for row in F for x in row), "U,V")
    r = next(iter(ranks))
    Z, P = [], []
    # All 54 paths with mismatched contracted middle indices must vanish.
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if j != k:
                    for ell in range(3):
                        Z.append([U[3*i+j][s]*V[3*k+ell][s] for s in range(r)])
    # For each output (i,ell), the three legal paths must agree.
    for i in range(3):
        for ell in range(3):
            p0 = [U[3*i][s]*V[ell][s] for s in range(r)]
            p1 = [U[3*i+1][s]*V[3+ell][s] for s in range(r)]
            p2 = [U[3*i+2][s]*V[6+ell][s] for s in range(r)]
            Z.append([p0[s]-p1[s] for s in range(r)])
            Z.append([p0[s]-p2[s] for s in range(r)])
            P.append(p0)
    assert len(Z) == 72 and len(P) == 9
    return Z, P


def verify_ZP_completion(U, V, W):
    """Check Z W^T=0 and P W^T=I; equivalent to the full tensor identity."""
    r = _rank(U,V,W)
    _exact((x for F in (U,V,W) for row in F for x in row), "factors")
    Z, P = build_ZP_exact(U,V)
    Q = [[W[c][s] for c in range(9)] for s in range(r)]
    zerr = [sum(row[s]*Q[s][c] for s in range(r)) for row in Z for c in range(9)]
    perr = [sum(P[i][s]*Q[s][c] for s in range(r))-(1 if i == c else 0)
            for i in range(9) for c in range(9)]
    zb = [abs(x) for x in zerr if x != 0]
    pb = [abs(x) for x in perr if x != 0]
    return {"rank": r, "Z_equations": 648, "PQ_equations": 81,
            "Z_mismatches": len(zb), "PQ_mismatches": len(pb),
            "max_Z_error": _report_scalar(max(zb, default=0)),
            "max_PQ_error": _report_scalar(max(pb, default=0)),
            "exact": not zb and not pb}


def numerical_residual(U, V, W):
    r = _rank(U,V,W)
    T = target_tensor()
    sq, maximum = 0.0, 0.0
    for a in range(9):
        for b in range(9):
            for c in range(9):
                value = sum(float(U[a][s])*float(V[b][s])*float(W[c][s]) for s in range(r))
                e = value-T[a][b][c]
                sq += e*e
                maximum = max(maximum, abs(e))
    return {"rank": r, "entries_checked": 729,
            "frobenius_residual": sqrt(sq), "max_abs_residual": maximum}


def run_audit():
    U,V,W = laderman_23_factors()
    return {"control": "Laderman 23-product exact control",
            "full_tensor": verify_exact(U,V,W),
            "negative_space": verify_ZP_completion(U,V,W),
            "factor_shapes": [[9,23],[9,23],[9,23]],
            "rank22_candidate_found": False,
            "rank22_search_performed": False}


if __name__ == "__main__":
    import json
    print(json.dumps(run_audit(), indent=2))
