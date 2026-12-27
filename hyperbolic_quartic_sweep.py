"""Deterministic exploratory sweep for hyperbolic ternary quartics.

We sample quartics f(x,y,z)=det(x I + y A + z B), where A and B are
real symmetric 4x4 matrices. Their entries may be bounded integers or
Gaussian samples. Such a pencil is hyperbolic with respect to [1:0:0],
because yA+zB is symmetric and therefore has only real eigenvalues.

Bernardi-Blekherman-Ottaviani prove that a hyperbolic ternary quartic with
middle-catalecticant signature (5,1) has real Waring rank at least 8.
They also report that they could not construct such an example and conjecture
that none exists. This script searches one structured determinantal family;
it cannot establish nonexistence, and a floating-point eigenvalue signature
must be exactified before any mathematical claim.

Example:
  python hyperbolic_quartic_sweep.py --samples 20000 --seed 20261226
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from typing import Dict, List, Tuple

import torch

from waring_ternary_quartic import (
    TERNARY_QUARTIC_EXPONENTS,
    numerical_catalecticant_signature,
    pack_ternary_quartic,
)


PERMUTATIONS = list(itertools.permutations(range(4)))


def permutation_sign(permutation: Tuple[int, ...]) -> int:
    inversions = sum(
        permutation[i] > permutation[j]
        for i in range(len(permutation))
        for j in range(i + 1, len(permutation))
    )
    return -1 if inversions % 2 else 1


def multiply_polynomials(
    left: Dict[Tuple[int, int, int], float],
    right: Dict[Tuple[int, int, int], float],
) -> Dict[Tuple[int, int, int], float]:
    result: Dict[Tuple[int, int, int], float] = {}
    for alpha, a_value in left.items():
        for beta, b_value in right.items():
            gamma = tuple(alpha[i] + beta[i] for i in range(3))
            if sum(gamma) <= 4:
                result[gamma] = result.get(gamma, 0) + a_value * b_value
    return result


def determinant_ternary_quartic(
    A: List[List[float]],
    B: List[List[float]],
) -> torch.Tensor:
    """Expand det(x I + y A + z B) by polynomial coefficient arithmetic."""
    total: Dict[Tuple[int, int, int], int] = {}
    for permutation in PERMUTATIONS:
        product: Dict[Tuple[int, int, int], int] = {(0, 0, 0): 1}
        for row, column in enumerate(permutation):
            linear: Dict[Tuple[int, int, int], int] = {}
            if row == column:
                linear[(1, 0, 0)] = 1
            if A[row][column] != 0:
                linear[(0, 1, 0)] = float(A[row][column])
            if B[row][column] != 0:
                linear[(0, 0, 1)] = float(B[row][column])
            product = multiply_polynomials(product, linear)

        sign = permutation_sign(permutation)
        for exponent, value in product.items():
            total[exponent] = total.get(exponent, 0) + sign * value

    return pack_ternary_quartic(total)


def random_symmetric_matrix(rng: random.Random, radius: int) -> List[List[int]]:
    matrix = [[0 for _ in range(4)] for _ in range(4)]
    for row in range(4):
        for column in range(row, 4):
            value = rng.randint(-radius, radius)
            matrix[row][column] = value
            matrix[column][row] = value
    return matrix


def random_symmetric_normal_matrix(rng: random.Random, scale: float = 1.0) -> List[List[float]]:
    """Sample a real symmetric 4x4 matrix with independent Gaussian upper triangle."""
    matrix = [[0.0 for _ in range(4)] for _ in range(4)]
    for row in range(4):
        for column in range(row, 4):
            value = float(rng.gauss(0.0, float(scale)))
            matrix[row][column] = value
            matrix[column][row] = value
    return matrix


def classify_signature(coefficients: torch.Tensor, relative_tolerance: float):
    report = numerical_catalecticant_signature(
        coefficients, relative_tolerance=relative_tolerance
    )
    eigenvalues = report["eigenvalues"]
    return (
        tuple(int(x) for x in report["signature"]),
        [float(x) for x in eigenvalues.tolist()],
        float(report["tolerance"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--distribution", choices=("integer", "normal"), default="integer")
    parser.add_argument("--normal-scale", type=float, default=1.0)
    parser.add_argument("--relative-tolerance", type=float, default=1e-9)
    parser.add_argument("--output", default="hyperbolic_quartic_sweep.json")
    args = parser.parse_args()
    if args.samples < 1 or args.radius < 1 or args.relative_tolerance <= 0 or args.normal_scale <= 0:
        parser.error("--samples, --radius, --normal-scale and --relative-tolerance must be positive")

    rng = random.Random(int(args.seed))
    counts: Dict[str, int] = {}
    minimum_eigenvalue_magnitude = float("inf")
    closest_case = None
    hits = []
    start = time.perf_counter()

    for sample_index in range(int(args.samples)):
        if args.distribution == "integer":
            A = random_symmetric_matrix(rng, int(args.radius))
            B = random_symmetric_matrix(rng, int(args.radius))
        else:
            A = random_symmetric_normal_matrix(rng, float(args.normal_scale))
            B = random_symmetric_normal_matrix(rng, float(args.normal_scale))
        coefficients = determinant_ternary_quartic(A, B)
        signature, eigenvalues, threshold = classify_signature(
            coefficients, float(args.relative_tolerance)
        )
        key = ",".join(str(value) for value in signature)
        counts[key] = counts.get(key, 0) + 1
        min_abs = min(abs(value) for value in eigenvalues)
        if min_abs < minimum_eigenvalue_magnitude:
            minimum_eigenvalue_magnitude = min_abs
            closest_case = {
                "sample_index": sample_index,
                "A": A,
                "B": B,
                "coefficients": coefficients.tolist(),
                "signature": list(signature),
                "eigenvalues": eigenvalues,
                "threshold": threshold,
                "minimum_absolute_eigenvalue": min_abs,
            }

        if signature == (5, 1, 0):
            hits.append({
                "sample_index": sample_index,
                "A": A,
                "B": B,
                "coefficients": coefficients.tolist(),
                "signature": list(signature),
                "eigenvalues": eigenvalues,
                "threshold": threshold,
                "minimum_absolute_eigenvalue": min_abs,
            })
            # Preserve all hits but keep the run bounded.
            if len(hits) >= 20:
                break

    elapsed = time.perf_counter() - start
    payload = {
        "experiment": "hyperbolic determinantal ternary quartic signature sweep",
        "family": "det(x I + y A + z B), with A and B real symmetric 4x4 matrices",
        "hyperbolicity": (
            "By construction: for every real (y,z), yA+zB is symmetric; "
            "the roots in x are the negatives of its real eigenvalues."
        ),
        "seed": int(args.seed),
        "samples_requested": int(args.samples),
        "samples_evaluated": int(sum(counts.values())),
        "distribution": args.distribution,
        "integer_radius": int(args.radius) if args.distribution == "integer" else None,
        "normal_scale": float(args.normal_scale) if args.distribution == "normal" else None,
        "relative_eigenvalue_tolerance": float(args.relative_tolerance),
        "signature_counts": counts,
        "target_signature_5_1_hits": len(hits),
        "hits": hits,
        "closest_sample_by_min_abs_eigenvalue": closest_case,
        "minimum_absolute_eigenvalue_seen": minimum_eigenvalue_magnitude,
        "wall_seconds": float(elapsed),
        "claim_status": (
            "A numerical (5,1) signature candidate was found in this sampled family; "
            "verify inertia exactly before using the literature lower-bound theorem."
            if hits
            else
            "No (5,1) numerical signature was found in this finite sampled family. "
            "This is exploratory evidence only, not a proof that such hyperbolic quartics do not exist."
        ),
        "literature_route": (
            "For a hyperbolic ternary quartic, middle-catalecticant signature (5,1) "
            "implies real Waring rank at least 8 (Bernardi-Blekherman-Ottaviani, Corollary 4.8)."
        ),
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({
        key: value for key, value in payload.items()
        if key not in {"hits", "closest_sample_by_min_abs_eigenvalue"}
    }, indent=2))
    print(f"Saved full search record: {args.output}")


if __name__ == "__main__":
    main()
