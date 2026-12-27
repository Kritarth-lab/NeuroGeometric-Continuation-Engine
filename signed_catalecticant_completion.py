"""Exact signed-catalecticant completion tools for real ternary quartics.

For a real ternary quartic f, let M be its normalized middle catalecticant in
the basis (x^2, y^2, z^2, xy, xz, yz). A linear form l=ax+by+cz contributes
the rank-one matrix v(l)v(l)^T, where
v(l)=(a^2,b^2,c^2,ab,ac,bc).

This module makes signed completions exact over Q. It also implements a
necessary geometric test for a length-seven decomposition when M has inertia
(5,1). The resulting global rank-eight condition is sufficient, not known to
be realizable, and not an automatic global positivity prover.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, Mapping, Sequence, Tuple

from quartic_real_geometry_audit import exact_middle_catalecticant, exact_symmetric_inertia

Exponent = Tuple[int, int, int]
Vector = Tuple[Fraction, ...]
Matrix = Tuple[Tuple[Fraction, ...], ...]


def _q(value: object) -> Fraction:
    if isinstance(value, bool):
        raise TypeError("Boolean values are not rational coefficients.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError("Exact routines accept only int, Fraction or rational strings; floats are rejected.")


def _transpose(matrix: Sequence[Sequence[Fraction]]) -> Matrix:
    return tuple(tuple(matrix[i][j] for i in range(len(matrix))) for j in range(len(matrix[0])))


def _matmul(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> Matrix:
    if not a or not b or len(a[0]) != len(b):
        raise ValueError("Incompatible matrix dimensions.")
    bt = _transpose(b)
    return tuple(
        tuple(sum(a[i][k] * bt[j][k] for k in range(len(bt[j]))) for j in range(len(bt)))
        for i in range(len(a))
    )


def _inverse(matrix: Sequence[Sequence[Fraction]]) -> Matrix:
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be nonempty and square.")
    work = [
        [_q(value) for value in row] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next((row for row in range(col, n) if work[row][col] != 0), None)
        if pivot is None:
            raise ValueError("Middle catalecticant is singular.")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [value / scale for value in work[col]]
        for row in range(n):
            if row == col:
                continue
            scale = work[row][col]
            if scale:
                work[row] = [work[row][j] - scale * work[col][j] for j in range(2 * n)]
    return tuple(tuple(work[i][n:]) for i in range(n))


def _normalized_middle_catalecticant(
    coefficients: Mapping[Exponent, object],
) -> Matrix:
    """Return M(f) with the rank-one normalization M(L^4)=v(L)v(L)^T.

    exact_middle_catalecticant stores the raw fourth-derivative pairing, which
    is 4! times the normalized catalecticant in the basis used here.
    """
    raw = exact_middle_catalecticant(coefficients)
    return tuple(tuple(_q(value) / 24 for value in row) for row in raw)


def veronese_quadratic_vector(linear_form: Sequence[object]) -> Vector:
    """Return (a^2,b^2,c^2,ab,ac,bc) exactly."""
    if len(linear_form) != 3:
        raise ValueError("A ternary linear form requires exactly three coefficients.")
    a, b, c = (_q(value) for value in linear_form)
    if a == b == c == 0:
        raise ValueError("The zero linear form is not a projective point.")
    return (a * a, b * b, c * c, a * b, a * c, b * c)


def middle_catalecticant_inverse(
    coefficients: Mapping[Exponent, object],
) -> Tuple[Matrix, Matrix, Dict[str, object]]:
    """Return the exact normalized middle catalecticant M and M^{-1}."""
    matrix = _normalized_middle_catalecticant(coefficients)
    inverse = _inverse(matrix)
    inertia = exact_symmetric_inertia(matrix)
    return matrix, inverse, inertia


def anti_polar_quartic(
    coefficients: Mapping[Exponent, object],
) -> Dict[Exponent, Fraction]:
    """Compute q_f(a,b,c)=v(a,b,c)^T M(f)^{-1}v(a,b,c) exactly."""
    _, inverse, _ = middle_catalecticant_inverse(coefficients)
    monomials: Tuple[Exponent, ...] = (
        (2, 0, 0), (0, 2, 0), (0, 0, 2),
        (1, 1, 0), (1, 0, 1), (0, 1, 1),
    )
    result: Dict[Exponent, Fraction] = {}
    for i in range(6):
        for j in range(6):
            exponent = tuple(monomials[i][k] + monomials[j][k] for k in range(3))
            result[exponent] = result.get(exponent, Fraction(0)) + inverse[i][j]
    return {exponent: value for exponent, value in result.items() if value}


def evaluate_anti_polar(
    anti_polar: Mapping[Exponent, object],
    linear_form: Sequence[object],
) -> Fraction:
    a, b, c = (_q(value) for value in linear_form)
    return sum(
        _q(coefficient) * (a ** exponent[0]) * (b ** exponent[1]) * (c ** exponent[2])
        for exponent, coefficient in anti_polar.items()
    )


def signed_catalecticant_completion(
    coefficients: Mapping[Exponent, object],
    negative_forms: Sequence[Sequence[object]],
    negative_weights: Sequence[object],
) -> Dict[str, object]:
    """Form P=M(f)+sum_j w_j v(m_j)v(m_j)^T exactly.

    Every weight must be strictly positive. If P is PSD, Reznick's theorem
    implies real Waring rank(f) <= rank(P)+number_of_updates.
    """
    if len(negative_forms) != len(negative_weights):
        raise ValueError("Provide one positive weight per negative linear form.")
    normalized = _normalized_middle_catalecticant(coefficients)
    matrix = [[_q(value) for value in row] for row in normalized]
    updates = []
    for form, raw_weight in zip(negative_forms, negative_weights):
        weight = _q(raw_weight)
        if weight <= 0:
            raise ValueError("Negative-term completion weights must be strictly positive.")
        vector = veronese_quadratic_vector(form)
        updates.append({"form": [str(_q(value)) for value in form], "weight": str(weight)})
        for i in range(6):
            for j in range(6):
                matrix[i][j] += weight * vector[i] * vector[j]
    inertia = exact_symmetric_inertia(matrix)
    psd = inertia["negative"] == 0
    rank = int(inertia["rank"])
    return {
        "completion_matrix": [[str(value) for value in row] for row in matrix],
        "inertia": inertia,
        "is_positive_semidefinite": bool(psd),
        "matrix_rank": rank,
        "negative_updates": updates,
        "reznick_upper_bound": rank + len(updates) if psd else None,
    }


def one_negative_completion_from_anti_polar(
    coefficients: Mapping[Exponent, object],
    linear_form: Sequence[object],
) -> Dict[str, object]:
    """Test the exact one-negative-update criterion for inertia (5,1).

    If q_f(l)=v(l)^T M^{-1}v(l)<0, weight w=-1/q_f(l) makes
    M+w*v(l)v(l)^T PSD of rank five. Reznick then gives rank_R(f)<=6.
    """
    _, _, inertia = middle_catalecticant_inverse(coefficients)
    anti = anti_polar_quartic(coefficients)
    q_value = evaluate_anti_polar(anti, linear_form)
    signature = (int(inertia["positive"]), int(inertia["negative"]), int(inertia["zero"]))
    if signature != (5, 1, 0):
        return {
            "applicable": False,
            "reason": "The exact catalecticant inertia is not (5,1,0).",
            "signature": signature,
            "anti_polar_value": str(q_value),
        }
    if q_value >= 0:
        return {
            "applicable": True,
            "one_negative_completion_exists": False,
            "anti_polar_value": str(q_value),
            "reason": "A one-term PSD update requires q_f(l)<0 for inertia (5,1).",
        }
    weight = -Fraction(1, 1) / q_value
    completion = signed_catalecticant_completion(coefficients, [linear_form], [weight])
    return {
        "applicable": True,
        "one_negative_completion_exists": completion["is_positive_semidefinite"],
        "anti_polar_value": str(q_value),
        "weight": str(weight),
        "completion": completion,
        "upper_bound": completion["reznick_upper_bound"],
    }


def line_product_restriction(
    coefficients: Mapping[Exponent, object],
    line: Sequence[object],
) -> Dict[str, object]:
    """Restrict M(f) to the 3D subspace L*R_1 of quadrics divisible by L."""
    if len(line) != 3:
        raise ValueError("A projective line has three coefficients.")
    r, s, t = (_q(value) for value in line)
    if r == s == t == 0:
        raise ValueError("The zero vector does not define a projective line.")
    normalized = _normalized_middle_catalecticant(coefficients)
    m = [[_q(value) for value in row] for row in normalized]
    # 6x3 columns are xL, yL, zL in (x^2,y^2,z^2,xy,xz,yz).
    R = [
        [r, 0, 0],
        [0, s, 0],
        [0, 0, t],
        [s, r, 0],
        [t, 0, r],
        [0, t, s],
    ]
    restriction = _matmul(_matmul(_transpose(R), m), R)
    inertia = exact_symmetric_inertia(restriction)
    return {
        "line": [str(r), str(s), str(t)],
        "basis": ["x*L", "y*L", "z*L"],
        "restriction_matrix": [[str(value) for value in row] for row in restriction],
        "inertia": inertia,
        "positive_definite": (
            inertia["positive"] == 3 and inertia["negative"] == 0 and inertia["zero"] == 0
        ),
    }


def _poly_add(a: Mapping[Exponent, Fraction], b: Mapping[Exponent, Fraction]) -> Dict[Exponent, Fraction]:
    out = dict(a)
    for exponent, value in b.items():
        out[exponent] = out.get(exponent, Fraction(0)) + value
    return {exponent: value for exponent, value in out.items() if value}


def _poly_mul(a: Mapping[Exponent, Fraction], b: Mapping[Exponent, Fraction]) -> Dict[Exponent, Fraction]:
    out: Dict[Exponent, Fraction] = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            exponent = tuple(ea[i] + eb[i] for i in range(3))
            out[exponent] = out.get(exponent, Fraction(0)) + ca * cb
    return {exponent: value for exponent, value in out.items() if value}


def line_restriction_determinant_polynomial(
    coefficients: Mapping[Exponent, object],
) -> Dict[Exponent, Fraction]:
    """Compute D(r,s,t)=det(M(f)|_{L*R_1}) exactly, where L=rx+sy+tz.

    For a nonsingular M of inertia (5,1), every three-dimensional restriction
    has at most one negative eigenvalue. Consequently D(L)>0 iff the restriction
    is positive definite. Thus D(L)<=0 for all real (r,s,t) rules out every
    two-negative-term rank-seven completion.
    """
    m = _normalized_middle_catalecticant(coefficients)
    # Each entry of R is a homogeneous linear polynomial in (r,s,t).
    zero: Dict[Exponent, Fraction] = {}
    R = [
        [{(1, 0, 0): Fraction(1)}, zero, zero],
        [zero, {(0, 1, 0): Fraction(1)}, zero],
        [zero, zero, {(0, 0, 1): Fraction(1)}],
        [{(0, 1, 0): Fraction(1)}, {(1, 0, 0): Fraction(1)}, zero],
        [{(0, 0, 1): Fraction(1)}, zero, {(1, 0, 0): Fraction(1)}],
        [zero, {(0, 0, 1): Fraction(1)}, {(0, 1, 0): Fraction(1)}],
    ]
    qmat: list[list[Dict[Exponent, Fraction]]] = []
    for a in range(3):
        row = []
        for b in range(3):
            entry: Dict[Exponent, Fraction] = {}
            for i in range(6):
                for j in range(6):
                    scalar = m[i][j]
                    if scalar:
                        product = _poly_mul(R[i][a], R[j][b])
                        entry = _poly_add(
                            entry,
                            {exponent: scalar * value for exponent, value in product.items()},
                        )
            row.append(entry)
        qmat.append(row)

    term1 = _poly_mul(_poly_mul(qmat[0][0], qmat[1][1]), qmat[2][2])
    term2 = _poly_mul(_poly_mul(qmat[0][1], qmat[0][2]), qmat[1][2])
    term3 = _poly_mul(_poly_mul(qmat[0][0], qmat[1][2]), qmat[1][2])
    term4 = _poly_mul(_poly_mul(qmat[1][1], qmat[0][2]), qmat[0][2])
    term5 = _poly_mul(_poly_mul(qmat[2][2], qmat[0][1]), qmat[0][1])
    determinant = _poly_add(term1, {e: 2 * c for e, c in term2.items()})
    for term in (term3, term4, term5):
        determinant = _poly_add(determinant, {e: -c for e, c in term.items()})
    return {exponent: value for exponent, value in determinant.items() if value}


def evaluate_homogeneous_polynomial(
    polynomial: Mapping[Exponent, object],
    point: Sequence[object],
) -> Fraction:
    """Evaluate a homogeneous polynomial in three variables exactly."""
    if len(point) != 3:
        raise ValueError("A ternary projective point has three coordinates.")
    x, y, z = (_q(value) for value in point)
    return sum(
        _q(value) * x ** exponent[0] * y ** exponent[1] * z ** exponent[2]
        for exponent, value in polynomial.items()
    )


def verify_sos_gram_matrix(
    polynomial: Mapping[Exponent, object],
    gram_matrix: Sequence[Sequence[object]],
    monomial_basis: Sequence[Exponent],
) -> Dict[str, object]:
    """Verify exactly that polynomial = z^T G z with G positive semidefinite.

    The monomial_basis lists the exponent triple for each entry of z. Exact
    rational inertia checks G>=0, and Fraction expansion checks every term.
    This is a certificate checker, not an SOS Gram-matrix search routine.
    """
    n = len(monomial_basis)
    if n == 0 or len(gram_matrix) != n or any(len(row) != n for row in gram_matrix):
        raise ValueError("The Gram matrix must be square with one row per basis monomial.")
    basis = [tuple(int(value) for value in exponent) for exponent in monomial_basis]
    if any(len(exponent) != 3 or min(exponent) < 0 for exponent in basis):
        raise ValueError("Each monomial exponent must be a nonnegative triple.")
    G = [[_q(value) for value in row] for row in gram_matrix]
    for i in range(n):
        for j in range(n):
            if G[i][j] != G[j][i]:
                raise ValueError("The Gram matrix must be exactly symmetric.")
    rebuilt: Dict[Exponent, Fraction] = {}
    for i in range(n):
        for j in range(n):
            exponent = tuple(basis[i][k] + basis[j][k] for k in range(3))
            rebuilt[exponent] = rebuilt.get(exponent, Fraction(0)) + G[i][j]
    target = {tuple(e): _q(value) for e, value in polynomial.items() if _q(value)}
    residual = _poly_add(rebuilt, {e: -c for e, c in target.items()})
    inertia = exact_symmetric_inertia(G)
    return {
        "exact_polynomial_match": not residual,
        "residual": {str(e): str(c) for e, c in residual.items()},
        "gram_inertia": inertia,
        "gram_is_positive_semidefinite": inertia["negative"] == 0,
        "is_exact_sos_certificate": (not residual) and inertia["negative"] == 0,
        "arithmetic": "exact rational",
    }


def rank_eight_lower_bound_sos_certificate(
    coefficients: Mapping[Exponent, object],
    anti_polar_gram: Sequence[Sequence[object]],
    anti_polar_basis: Sequence[Exponent],
    negative_line_determinant_gram: Sequence[Sequence[object]],
    cubic_basis: Sequence[Exponent],
) -> Dict[str, object]:
    """Check a complete SOS sufficient certificate for real rank >= 8.

    Requires exact inertia (5,1), an SOS Gram certificate for the anti-polar
    quartic q_f>=0, and an SOS Gram certificate for -D(L)>=0, where
    D(L)=det(M(f)|_{L*R_1}). Since M has only one negative direction,
    D(L)>0 is equivalent to positive definiteness of that restriction. If
    -D is globally nonnegative, no two-negative-term PSD completion exists.
    """
    _, _, inertia = middle_catalecticant_inverse(coefficients)
    signature = (int(inertia["positive"]), int(inertia["negative"]), int(inertia["zero"]))
    anti = anti_polar_quartic(coefficients)
    determinant = line_restriction_determinant_polynomial(coefficients)
    negative_determinant = {e: -value for e, value in determinant.items()}
    anti_certificate = verify_sos_gram_matrix(anti, anti_polar_gram, anti_polar_basis)
    determinant_certificate = verify_sos_gram_matrix(
        negative_determinant, negative_line_determinant_gram, cubic_basis
    )
    complete = (
        signature == (5, 1, 0)
        and anti_certificate["is_exact_sos_certificate"]
        and determinant_certificate["is_exact_sos_certificate"]
    )
    return {
        "signature": signature,
        "anti_polar_sos": anti_certificate,
        "negative_line_determinant_sos": determinant_certificate,
        "rank_at_least_8_certified": complete,
        "criterion": rank_eight_lower_bound_criterion(),
        "important_limit": (
            "A successful report proves rank >= 8. An unsuccessful SOS search or "
            "missing Gram matrix proves nothing; SOS is sufficient, not necessary, "
            "for a nonnegative ternary sextic."
        ),
    }


def line_through_two_forms(
    first: Sequence[object],
    second: Sequence[object],
) -> Tuple[Fraction, Fraction, Fraction]:
    """Return the line through two distinct projective points in coefficient space."""
    if len(first) != 3 or len(second) != 3:
        raise ValueError("Both linear forms must have three coefficients.")
    a, b, c = (_q(value) for value in first)
    d, e, f = (_q(value) for value in second)
    line = (b * f - c * e, c * d - a * f, a * e - b * d)
    if line == (0, 0, 0):
        raise ValueError("The two projective points must be distinct.")
    return line


def two_negative_terms_line_test(
    coefficients: Mapping[Exponent, object],
    first_negative_form: Sequence[object],
    second_negative_form: Sequence[object],
) -> Dict[str, object]:
    """Necessary test for two negative summands in a length-seven rank-(5,1) case.

    A length-seven decomposition with two negative summands must have exactly
    five positive summands. The PSD completion is then rank five. Its restriction
    to the common kernel of the two negative Veronese vectors is positive
    definite. That kernel contains L*R_1, where L is the line through the two
    negative points. Thus M restricted to L*R_1 must be positive definite.
    """
    _, _, inertia = middle_catalecticant_inverse(coefficients)
    signature = (int(inertia["positive"]), int(inertia["negative"]), int(inertia["zero"]))
    if signature != (5, 1, 0):
        return {"applicable": False, "signature": signature}
    line = line_through_two_forms(first_negative_form, second_negative_form)
    restriction = line_product_restriction(coefficients, line)
    return {
        "applicable": True,
        "signature": signature,
        "line_restriction": restriction,
        "necessary_condition_for_this_pair": restriction["positive_definite"],
        "interpretation": (
            "The pair passes this necessary test; it does not prove a decomposition exists."
            if restriction["positive_definite"] else
            "This pair cannot be the two negative summands of a length-seven decomposition."
        ),
    }


def rank_eight_lower_bound_criterion() -> str:
    """Return the sufficient (5,1) rank-eight criterion derived from inertia."""
    return (
        "If M(f) is nonsingular with inertia (5,1), q_f(l)=v(l)^T M(f)^(-1)v(l) "
        "is nonnegative for every real l, and M(f) restricted to L*R_1 is not "
        "positive definite for every real projective line L, then rank_R(f)>=8. "
        "The anti-polar condition excludes a one-negative-term PSD completion; "
        "the line condition excludes every two-negative-term completion. Inertia "
        "(5,1) forces at least five positive terms, so any decomposition with at "
        "most seven terms would have at most two negative terms. This is a "
        "sufficient certificate route, not a claim that such a quartic exists."
    )
