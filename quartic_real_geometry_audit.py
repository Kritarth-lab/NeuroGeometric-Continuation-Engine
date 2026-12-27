"""Exact real-geometry audit and certificates for selected ternary quartics.

The module uses Fraction arithmetic only for the catalecticant, inertia, line
restrictions and Sturm root counts. It also gives an explicit exact seven-term
real Waring decomposition for BBO, On Real Typical Ranks, Example 4.6.

This is a validation module, not a rank-eight solver.
"""
from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from waring_ternary_quartic import (
    TERNARY_QUARTIC_EXPONENTS,
    verify_exact_rational_ternary_quartic,
)

Exponent = Tuple[int, int, int]
Matrix = List[List[Fraction]]
Polynomial = List[Fraction]  # ascending powers


def _q(value: object) -> Fraction:
    """Strict exact rational conversion; binary floats are deliberately rejected."""
    if isinstance(value, bool):
        raise TypeError("Boolean values are not rational coefficients.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError("Exact audit accepts int, Fraction or rational-string values; floats are rejected.")


SCORZA_QUARTIC: Dict[Exponent, Fraction] = {
    (4, 0, 0): Fraction(1),
    (0, 4, 0): Fraction(1),
    (0, 0, 4): Fraction(1),
    (2, 2, 0): Fraction(-5),
    (2, 0, 2): Fraction(-5),
    (0, 2, 2): Fraction(-5),
}

BBO_EXAMPLE_4_6: Dict[Exponent, Fraction] = {
    (0, 0, 4): Fraction(1),
    (2, 2, 0): Fraction(2),
    (2, 0, 2): Fraction(2),
    (0, 2, 2): Fraction(2),
    (4, 0, 0): Fraction(-1, 10),
    (0, 4, 0): Fraction(-1, 10),
}

BBO_EXAMPLE_4_10: Dict[Exponent, Fraction] = {
    (4, 0, 0): Fraction(1),
    (0, 4, 0): Fraction(1),
    (0, 0, 4): Fraction(1),
    (2, 2, 0): Fraction(-3),
    (2, 0, 2): Fraction(-3),
    (0, 2, 2): Fraction(1),
}


def coefficient_vector(coefficients: Mapping[Exponent, object]) -> List[Fraction]:
    """Pack a quartic in the repository's 15-entry monomial order."""
    return [_q(coefficients.get(exponent, 0)) for exponent in TERNARY_QUARTIC_EXPONENTS]


def exact_middle_catalecticant(coefficients: Mapping[Exponent, object]) -> Matrix:
    """Build the derivative-pairing middle catalecticant over Q.

    Basis order: x^2, y^2, z^2, xy, xz, yz.
    Entry (alpha,beta) is (partial^(alpha+beta) f), evaluated as a constant.
    Positive diagonal rescalings of this basis do not change inertia.
    """
    import math

    basis = (
        (2, 0, 0),
        (0, 2, 0),
        (0, 0, 2),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
    )
    coeffs = {key: _q(value) for key, value in coefficients.items()}
    matrix: Matrix = []
    for alpha in basis:
        row = []
        for beta in basis:
            gamma = tuple(alpha[i] + beta[i] for i in range(3))
            multiplier = math.prod(math.factorial(value) for value in gamma)
            row.append(Fraction(multiplier) * coeffs.get(gamma, Fraction(0)))
        matrix.append(row)
    return matrix


def _swap_symmetric(matrix: Matrix, i: int, j: int) -> None:
    if i == j:
        return
    matrix[i], matrix[j] = matrix[j], matrix[i]
    for row in matrix:
        row[i], row[j] = row[j], row[i]


def exact_symmetric_inertia(matrix: Sequence[Sequence[object]]) -> Dict[str, object]:
    """Compute exact inertia by rational symmetric Schur complements.

    A nonzero diagonal pivot contributes its sign. If all remaining diagonal
    entries vanish but an off-diagonal entry is nonzero, the corresponding
    [[0,b],[b,0]] block contributes one positive and one negative eigenvalue.
    This is an exact congruence algorithm (Sylvester's law of inertia).
    """
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("The matrix must be square.")
    work = [[_q(value) for value in row] for row in matrix]
    for i in range(n):
        for j in range(n):
            if work[i][j] != work[j][i]:
                raise ValueError("The matrix must be exactly symmetric.")

    positive = negative = zero = 0
    blocks: List[Dict[str, object]] = []
    while work:
        size = len(work)
        diagonal_pivot = next((i for i in range(size) if work[i][i] != 0), None)
        if diagonal_pivot is not None:
            _swap_symmetric(work, 0, diagonal_pivot)
            pivot = work[0][0]
            if pivot > 0:
                positive += 1
                sign_label = "+"
            else:
                negative += 1
                sign_label = "-"
            blocks.append({"size": 1, "pivot": str(pivot), "sign": sign_label})
            work = [
                [
                    work[i][j] - work[i][0] * work[0][j] / pivot
                    for j in range(1, size)
                ]
                for i in range(1, size)
            ]
            continue

        off_diagonal = next(
            (
                (i, j)
                for i in range(size)
                for j in range(i + 1, size)
                if work[i][j] != 0
            ),
            None,
        )
        if off_diagonal is None:
            zero += size
            blocks.append({"size": size, "zero_block": True})
            break

        i, j = off_diagonal
        _swap_symmetric(work, 0, i)
        _swap_symmetric(work, 1, j)
        pivot = work[0][1]
        if pivot == 0:
            raise ArithmeticError("Failed to form a nonsingular 2-by-2 pivot block.")

        positive += 1
        negative += 1
        blocks.append(
            {"size": 2, "off_diagonal_pivot": str(pivot), "inertia": [1, 1]}
        )
        # The inverse of [[0,b],[b,0]] is [[0,1/b],[1/b,0]].
        reduced: Matrix = []
        for row_index in range(2, size):
            reduced_row = []
            for column_index in range(2, size):
                correction = (
                    work[row_index][0] * work[1][column_index]
                    + work[row_index][1] * work[0][column_index]
                ) / pivot
                reduced_row.append(work[row_index][column_index] - correction)
            reduced.append(reduced_row)
        work = reduced

    return {
        "positive": positive,
        "negative": negative,
        "zero": zero,
        "rank": positive + negative,
        "pivot_blocks": blocks,
        "arithmetic": "exact rational congruence",
    }


def _trim_polynomial(poly: Sequence[object]) -> Polynomial:
    result = [_q(value) for value in poly]
    if not result:
        return [Fraction(0)]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _differentiate_polynomial(poly: Polynomial) -> Polynomial:
    if len(poly) <= 1:
        return [Fraction(0)]
    return _trim_polynomial([Fraction(i) * poly[i] for i in range(1, len(poly))])


def _polynomial_remainder(dividend: Polynomial, divisor: Polynomial) -> Polynomial:
    remainder = list(_trim_polynomial(dividend))
    divisor = _trim_polynomial(divisor)
    if len(divisor) == 1 and divisor[0] == 0:
        raise ZeroDivisionError("Polynomial division by zero.")
    while not (len(remainder) == 1 and remainder[0] == 0) and len(remainder) >= len(divisor):
        shift = len(remainder) - len(divisor)
        factor = remainder[-1] / divisor[-1]
        for i, coefficient in enumerate(divisor):
            remainder[i + shift] -= factor * coefficient
        remainder = _trim_polynomial(remainder)
    return remainder


def sturm_sequence(poly: Sequence[object]) -> List[Polynomial]:
    """Return the exact Sturm chain for a univariate rational polynomial."""
    polynomial = _trim_polynomial(poly)
    derivative = _differentiate_polynomial(polynomial)
    if len(derivative) == 1 and derivative[0] == 0:
        return [polynomial]
    sequence = [polynomial, derivative]
    while True:
        remainder = _polynomial_remainder(sequence[-2], sequence[-1])
        if len(remainder) == 1 and remainder[0] == 0:
            break
        next_polynomial = _trim_polynomial([-value for value in remainder])
        sequence.append(next_polynomial)
        if len(next_polynomial) == 1:
            break
    return sequence


def _variations_at_infinity(sequence: Sequence[Polynomial], direction: int) -> int:
    signs: List[int] = []
    for polynomial in sequence:
        sign = 1 if polynomial[-1] > 0 else -1
        if direction == -1 and (len(polynomial) - 1) % 2:
            sign *= -1
        signs.append(sign)
    return sum(signs[i] != signs[i - 1] for i in range(1, len(signs)))


def exact_distinct_real_root_count(poly: Sequence[object]) -> Dict[str, object]:
    """Count distinct affine real roots exactly using Sturm's theorem."""
    polynomial = _trim_polynomial(poly)
    if len(polynomial) == 1 and polynomial[0] == 0:
        raise ValueError("The zero polynomial has infinitely many roots.")
    sequence = sturm_sequence(polynomial)
    minus_infinity = _variations_at_infinity(sequence, -1)
    plus_infinity = _variations_at_infinity(sequence, 1)
    return {
        "distinct_real_roots": minus_infinity - plus_infinity,
        "degree": len(polynomial) - 1,
        "polynomial_coefficients_ascending": [str(value) for value in polynomial],
        "sturm_sequence_ascending": [
            [str(value) for value in item] for item in sequence
        ],
        "variations_at_minus_infinity": minus_infinity,
        "variations_at_plus_infinity": plus_infinity,
        "arithmetic": "exact rational Sturm sequence",
    }


def exact_coordinate_line_intersection(
    coefficients: Mapping[Exponent, object],
    *,
    zero_variable: int,
    parameter_variable: int,
    unit_variable: int,
) -> Dict[str, object]:
    """Count distinct real projective intersections with one coordinate line.

    On the selected line, set the parameter variable to t and the unit
    variable to 1. If the resulting affine polynomial has degree below four,
    the projective point at infinity is also a root.
    """
    indices = {zero_variable, parameter_variable, unit_variable}
    if indices != {0, 1, 2}:
        raise ValueError("The three variable indices must be a permutation of 0, 1, 2.")
    polynomial = [Fraction(0)] * 5
    for exponent, raw_value in coefficients.items():
        value = _q(raw_value)
        if exponent[zero_variable] == 0:
            polynomial[exponent[parameter_variable]] += value
    polynomial = _trim_polynomial(polynomial)
    affine = exact_distinct_real_root_count(polynomial)
    infinity_root = int(affine["degree"] < 4)
    return {
        "zero_variable_index": zero_variable,
        "parameter_variable_index": parameter_variable,
        "unit_variable_index": unit_variable,
        "affine": affine,
        "projective_point_at_infinity_is_a_root": bool(infinity_root),
        "distinct_real_projective_intersections": (
            int(affine["distinct_real_roots"]) + infinity_root
        ),
    }


def bbo_example_4_6_exact_seven_term_witness():
    """Return an exact Q-decomposition of BBO Example 4.6.

    If p = z^4 + 2(x^2 y^2+x^2 z^2+y^2 z^2)
            - x^4/10 - y^4/10, then

    p = 1/12 * sum_{eps,delta in {+1,-1}} (x+eps*y+delta*z)^4
        + 2/3*z^4 - 13/30*x^4 - 13/30*y^4.

    This is derived by first writing p + 13/30*x^4 + 13/30*y^4
    as a positive five-term sum of fourth powers.
    """
    target = coefficient_vector(BBO_EXAMPLE_4_6)
    forms = [
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [1, -1, -1],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
    ]
    weights = [
        Fraction(1, 12),
        Fraction(1, 12),
        Fraction(1, 12),
        Fraction(1, 12),
        Fraction(2, 3),
        Fraction(-13, 30),
        Fraction(-13, 30),
    ]
    return target, forms, weights



def scorza_quartic_exact_rank7_witness():
    """Return an exact rational seven-term decomposition of the Scorza quartic.

    s = 11/6*(x^4+y^4+z^4)
        - 5/24*[(x+y+z)^4+(x+y-z)^4
                +(x-y+z)^4+(-x+y+z)^4].

    The quartic is (-5/6)*f_a from BBO's symmetric-even family at a=-6/5.
    BBO Theorem 5.3 proves its real Waring rank is exactly seven.
    """
    target = coefficient_vector(SCORZA_QUARTIC)
    forms = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1],
    ]
    weights = [
        Fraction(11, 6), Fraction(11, 6), Fraction(11, 6),
        Fraction(-5, 24), Fraction(-5, 24), Fraction(-5, 24), Fraction(-5, 24),
    ]
    return target, forms, weights

def run_audit() -> Dict[str, object]:
    """Run all exact controls and return a JSON-serializable research report."""
    start = time.perf_counter()

    bbo_witness = bbo_example_4_6_exact_seven_term_witness()
    bbo_exact_check = verify_exact_rational_ternary_quartic(*bbo_witness)
    scorza_witness = scorza_quartic_exact_rank7_witness()
    scorza_exact_check = verify_exact_rational_ternary_quartic(*scorza_witness)

    bbo_y_zero = exact_coordinate_line_intersection(
        BBO_EXAMPLE_4_6, zero_variable=1, parameter_variable=0, unit_variable=2
    )
    bbo_z_zero = exact_coordinate_line_intersection(
        BBO_EXAMPLE_4_6, zero_variable=2, parameter_variable=0, unit_variable=1
    )

    bbo46_inertia = exact_symmetric_inertia(
        exact_middle_catalecticant(BBO_EXAMPLE_4_6)
    )
    scorza_inertia = exact_symmetric_inertia(
        exact_middle_catalecticant(SCORZA_QUARTIC)
    )
    bbo410_inertia = exact_symmetric_inertia(
        exact_middle_catalecticant(BBO_EXAMPLE_4_10)
    )

    scorza_z_zero = exact_coordinate_line_intersection(
        SCORZA_QUARTIC, zero_variable=2, parameter_variable=0, unit_variable=1
    )

    bbo_lower_bound = (
        int(bbo46_inertia["positive"]) + 2
        if int(bbo_z_zero["distinct_real_projective_intersections"]) == 4
        else None
    )
    bbo_exact_rank = (
        7
        if bbo_exact_check["exact_match"] and bbo_lower_bound == 7
        else None
    )

    report = {
        "schema_version": 1,
        "experiment": "exact real-geometry audit for ternary quartics",
        "arithmetic": "Fraction arithmetic for coefficients, catalecticants, inertia, and Sturm chains",
        "bbo_example_4_6": {
            "polynomial": (
                "z^4 + 2*(x^2*y^2+x^2*z^2+y^2*z^2) - x^4/10 - y^4/10"
            ),
            "middle_catalecticant": bbo46_inertia,
            "printed_paper_line_y_equals_zero": bbo_y_zero,
            "corrected_line_z_equals_zero": bbo_z_zero,
            "seven_term_witness": {
                "linear_forms": bbo_witness[1],
                "weights": [str(value) for value in bbo_witness[2]],
                "exact_reconstruction": bool(bbo_exact_check["exact_match"]),
                "max_abs_residual": str(bbo_exact_check["max_abs_residual"]),
                "terms": int(bbo_exact_check["rank_terms"]),
            },
            "lower_bound": {
                "value": bbo_lower_bound,
                "reason": (
                    "The exact catalecticant signature is (5,1), forcing at least "
                    "five positive summands; the exact z=0 restriction has four "
                    "distinct real projective roots, so BBO Proposition 4.4 forces "
                    "at least two negative summands."
                ),
                "source": "Bernardi-Blekherman-Ottaviani, On Real Typical Ranks, Corollary 4.5 and Proposition 4.4.",
            },
            "exact_real_waring_rank": bbo_exact_rank,
            "line_label_audit": (
                "As printed, y=0 gives only two distinct real intersections in the "
                "coordinates of Example 4.6; z=0 gives four. The z=0 line satisfies "
                "the stated hypothesis, so the lower-bound argument is available "
                "with that corrected line."
            ),
        },
        "scorza_quartic": {
            "polynomial": "x^4+y^4+z^4-5*(x^2*y^2+x^2*z^2+y^2*z^2)",
            "middle_catalecticant": scorza_inertia,
            "line_z_equals_zero": scorza_z_zero,
            "seven_term_witness": {
                "linear_forms": scorza_witness[1],
                "weights": [str(value) for value in scorza_witness[2]],
                "exact_reconstruction": bool(scorza_exact_check["exact_match"]),
                "max_abs_residual": str(scorza_exact_check["max_abs_residual"]),
                "terms": int(scorza_exact_check["rank_terms"]),
            },
            "exact_real_waring_rank": 7 if scorza_exact_check["exact_match"] else None,
            "literature_lower_bound": (
                "BBO Theorem 5.3: this quartic is (-5/6)*f_a at a=-6/5; "
                "for -2<a<=0, BBO prove real Waring rank seven."
            ),
            "interpretation": (
                "This previously proposed difficult target is already a known "
                "rank-seven quartic. Its exact rational seven-term identity is "
                "independently checked here. Remove it from the rank-eight target list."
            ),
            "rank_eight_candidate": False,
        },
        "bbo_example_4_10": {
            "polynomial": "x^4+y^4+z^4-3*x^2*y^2-3*x^2*z^2+y^2*z^2",
            "middle_catalecticant": bbo410_inertia,
            "literature_context": (
                "BBO Example 4.10 is hyperbolic and has signature (4,2), giving "
                "real Waring rank at least seven by Corollary 4.8, not eight."
            ),
        },
        "rank_eight_claim": False,
        "interpretation": (
            "This audit produces a rigorous rank-seven benchmark and rules out "
            "two mistaken shortcuts. It does not solve the open real ternary "
            "quartic rank-eight question."
        ),
        "wall_seconds": round(time.perf_counter() - start, 6),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("quartic_real_geometry_audit.json"),
    )
    args = parser.parse_args()
    report = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "experiment": report["experiment"],
        "bbo46_signature": [
            report["bbo_example_4_6"]["middle_catalecticant"]["positive"],
            report["bbo_example_4_6"]["middle_catalecticant"]["negative"],
            report["bbo_example_4_6"]["middle_catalecticant"]["zero"],
        ],
        "bbo46_y0_projective_real_intersections": report["bbo_example_4_6"]["printed_paper_line_y_equals_zero"]["distinct_real_projective_intersections"],
        "bbo46_z0_projective_real_intersections": report["bbo_example_4_6"]["corrected_line_z_equals_zero"]["distinct_real_projective_intersections"],
        "bbo46_exact_reconstruction": report["bbo_example_4_6"]["seven_term_witness"]["exact_reconstruction"],
        "bbo46_exact_real_rank": report["bbo_example_4_6"]["exact_real_waring_rank"],
        "scorza_signature": [
            report["scorza_quartic"]["middle_catalecticant"]["positive"],
            report["scorza_quartic"]["middle_catalecticant"]["negative"],
            report["scorza_quartic"]["middle_catalecticant"]["zero"],
        ],
        "rank_eight_claim": report["rank_eight_claim"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
