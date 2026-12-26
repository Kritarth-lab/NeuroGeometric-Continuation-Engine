"""Exact-rational scout for De Paris' projective-cycle construction.

This is a candidate generator for a special sufficient construction of a
seven-term ternary-quartic Waring decomposition. It is deliberately
rational-only: it searches rational GL(3) coordinate frames, rational fixed
points of the induced projective cycle, and rational real roots of the three
binary quadratics. A failed scout is not a rank lower-bound certificate.

The construction follows De Paris, *Structures of the Length Seven Power Sum
Decompositions of Ternary Quartics*, Geometry 2026, 3(4), 20,
https://doi.org/10.3390/geometry3040020, Remarks 1--3 and Proposition 1.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import isqrt
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

Exponent = Tuple[int, int, int]
Matrix2 = Tuple[Tuple[Fraction, Fraction], Tuple[Fraction, Fraction]]
Poly = Dict[Exponent, Fraction]


def Q(value) -> Fraction:
    """Convert integers, Fraction, or rational strings without float coercion."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("Boolean values are not rational coefficients.")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError("Exact scout inputs must be int, Fraction, or rational strings; floats are rejected.")


def _clean(poly: Mapping[Exponent, Fraction]) -> Poly:
    return {e: Q(c) for e, c in poly.items() if Q(c) != 0}


def _add(a: Mapping[Exponent, Fraction], b: Mapping[Exponent, Fraction]) -> Poly:
    out = dict(a)
    for e, c in b.items():
        out[e] = out.get(e, Fraction(0)) + c
    return _clean(out)


def _scale(a: Mapping[Exponent, Fraction], scalar) -> Poly:
    s = Q(scalar)
    return _clean({e: s * c for e, c in a.items()})


def _mul(a: Mapping[Exponent, Fraction], b: Mapping[Exponent, Fraction]) -> Poly:
    out: Poly = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = tuple(ea[i] + eb[i] for i in range(3))
            out[e] = out.get(e, Fraction(0)) + ca * cb
    return _clean(out)


def _pow(a: Mapping[Exponent, Fraction], n: int) -> Poly:
    if n < 0:
        raise ValueError("Polynomial powers must be nonnegative.")
    out: Poly = {(0, 0, 0): Fraction(1)}
    base = dict(a)
    k = n
    while k:
        if k & 1:
            out = _mul(out, base)
        base = _mul(base, base)
        k >>= 1
    return out


def _linear_form(coeffs: Sequence[Fraction]) -> Poly:
    if len(coeffs) != 3:
        raise ValueError("A ternary linear form has exactly three coefficients.")
    out = {}
    for i, c in enumerate(coeffs):
        if c:
            e = [0, 0, 0]
            e[i] = 1
            out[tuple(e)] = Q(c)
    return out


def _differentiate(poly: Mapping[Exponent, Fraction], direction: Sequence[Fraction]) -> Poly:
    if len(direction) != 3:
        raise ValueError("A differential direction has exactly three coordinates.")
    out: Poly = {}
    for e, c in poly.items():
        for i, di in enumerate(direction):
            di = Q(di)
            if di and e[i]:
                new_e = list(e)
                factor = new_e[i]
                new_e[i] -= 1
                key = tuple(new_e)
                out[key] = out.get(key, Fraction(0)) + c * di * factor
    return _clean(out)


def _differentiate_index(poly: Mapping[Exponent, Fraction], i: int) -> Poly:
    d = [Fraction(0)] * 3
    d[i] = Fraction(1)
    return _differentiate(poly, d)


def _det3(a: Sequence[Sequence[Fraction]]) -> Fraction:
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def _inverse3(a: Sequence[Sequence[Fraction]]) -> Tuple[Tuple[Fraction, ...], ...]:
    d = _det3(a)
    if d == 0:
        raise ValueError("The coordinate-frame matrix must be invertible.")
    cof = []
    for i in range(3):
        row = []
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [c for c in range(3) if c != j]
            minor = a[rows[0]][cols[0]] * a[rows[1]][cols[1]] - a[rows[0]][cols[1]] * a[rows[1]][cols[0]]
            row.append(((-1) ** (i + j)) * minor)
        cof.append(row)
    return tuple(tuple(cof[j][i] / d for j in range(3)) for i in range(3))


def _substitute_linear_forms(poly: Mapping[Exponent, Fraction], forms: Sequence[Sequence[Fraction]]) -> Poly:
    """Substitute old variables x_j = sum_k forms[j][k] * t_k."""
    linear = [_linear_form(row) for row in forms]
    out: Poly = {}
    for exponent, coeff in poly.items():
        term: Poly = {(0, 0, 0): coeff}
        for i in range(3):
            if exponent[i]:
                term = _mul(term, _pow(linear[i], exponent[i]))
        out = _add(out, term)
    return out


def _coeff(poly: Mapping[Exponent, Fraction], exponent: Exponent) -> Fraction:
    return poly.get(exponent, Fraction(0))


def _homogeneous_degree(poly: Mapping[Exponent, Fraction]) -> int | None:
    degrees = {sum(e) for e, c in poly.items() if c}
    if not degrees:
        return None
    if len(degrees) != 1:
        raise ValueError("Input polynomial is not homogeneous.")
    return next(iter(degrees))


def _fraction_sqrt(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    n, d = isqrt(value.numerator), isqrt(value.denominator)
    if n * n == value.numerator and d * d == value.denominator:
        return Fraction(n, d)
    return None


def _matrix2_mul(a: Matrix2, b: Matrix2) -> Matrix2:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)) for i in range(2))  # type: ignore[return-value]


def _matrix2_inverse(a: Matrix2) -> Matrix2:
    d = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if d == 0:
        raise ValueError("A projective map became singular; the paper's open hypotheses fail.")
    return ((a[1][1] / d, -a[0][1] / d), (-a[1][0] / d, a[0][0] / d))


def _matrix2_vec(a: Matrix2, v: Sequence[Fraction]) -> Tuple[Fraction, Fraction]:
    return (a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1])


def _normalize_projective(v: Sequence[Fraction]) -> Tuple[Fraction, Fraction]:
    if v[0] == 0 and v[1] == 0:
        raise ValueError("Zero vector cannot represent a projective point.")
    pivot = v[0] if v[0] else v[1]
    return (v[0] / pivot, v[1] / pivot)


def _nullspace_row_2(row: Sequence[Fraction]) -> Tuple[Fraction, Fraction]:
    if row[0] == 0 and row[1] == 0:
        raise ValueError("Expected a nonzero linear condition.")
    return _normalize_projective((-row[1], row[0]))


def _binary_coefficients(poly: Mapping[Exponent, Fraction], variables: Tuple[int, int]) -> Tuple[Fraction, Fraction, Fraction]:
    j, k = variables
    a = [0, 0, 0]
    b = [0, 0, 0]
    c = [0, 0, 0]
    a[j] = 2
    b[j], b[k] = 1, 1
    c[k] = 2
    return (_coeff(poly, tuple(a)), _coeff(poly, tuple(b)), _coeff(poly, tuple(c)))


def _quadratic_is_square(q: Sequence[Fraction]) -> bool:
    a, b, c = q
    return b * b == 4 * a * c


def _q_perp_basis(q: Sequence[Fraction]) -> Tuple[Tuple[Fraction, Fraction, Fraction], Tuple[Fraction, Fraction, Fraction]]:
    """Basis of binary quadratic differential operators apolar to q."""
    a, b, c = q
    row = (2 * a, b, 2 * c)
    pivot = next((i for i, value in enumerate(row) if value != 0), None)
    if pivot is None:
        raise ValueError("A zero quadratic has no projective apolar plane.")
    free = [i for i in range(3) if i != pivot]
    basis = []
    for index in free:
        v = [Fraction(0)] * 3
        v[index] = Fraction(1)
        v[pivot] = -row[index] / row[pivot]
        basis.append(tuple(v))
    return tuple(basis)  # type: ignore[return-value]


def _apply_binary_quadratic_operator(
    h: Sequence[Fraction], poly: Mapping[Exponent, Fraction], variables: Tuple[int, int]
) -> Poly:
    j, k = variables
    aa, ab, bb = h
    djj = _differentiate_index(_differentiate_index(poly, j), j)
    djk = _differentiate_index(_differentiate_index(poly, j), k)
    dkk = _differentiate_index(_differentiate_index(poly, k), k)
    return _add(_add(_scale(djj, aa), _scale(djk, ab)), _scale(dkk, bb))


def _integrate_binary_quadratic(q: Sequence[Fraction], variables: Tuple[int, int], direction: int) -> Poly:
    """One exact antiderivative in direction, with no pure kernel-cubic term."""
    j, k = variables
    a, b, c = q
    if direction == j:
        return _clean({
            tuple(3 if z == j else 0 for z in range(3)): a / 3,
            tuple(2 if z == j else 1 if z == k else 0 for z in range(3)): b / 2,
            tuple(1 if z == j else 2 if z == k else 0 for z in range(3)): c,
        })
    if direction == k:
        return _clean({
            tuple(3 if z == k else 0 for z in range(3)): c / 3,
            tuple(2 if z == k else 1 if z == j else 0 for z in range(3)): b / 2,
            tuple(1 if z == k else 2 if z == j else 0 for z in range(3)): a,
        })
    raise ValueError("Integration direction must belong to the binary variable pair.")


def _omega_matrix(q: Sequence[Fraction], variables: Tuple[int, int], direction: int) -> Matrix2:
    """Exact 2x2 matrix for Remark 1's projective map omega."""
    j, k = variables
    kernel = k if direction == j else j
    if direction not in variables:
        raise ValueError("Direction must be one of the binary variables.")
    G = _integrate_binary_quadratic(q, variables, direction)
    K = _linear_form(tuple(Fraction(0) if i != kernel else Fraction(1) for i in range(3)))
    K = _pow(K, 3)
    h_basis = _q_perp_basis(q)
    # D(h) is the 2x2 matrix whose columns are the linear forms h(G), h(K),
    # and whose rows are coefficients of t_j and t_k.
    derivative_matrices = []
    for h in h_basis:
        applied = [_apply_binary_quadratic_operator(h, G, variables), _apply_binary_quadratic_operator(h, K, variables)]
        row_j = tuple(_coeff(applied[col], tuple(1 if z == j else 0 for z in range(3))) for col in range(2))
        row_k = tuple(_coeff(applied[col], tuple(1 if z == k else 0 for z in range(3))) for col in range(2))
        derivative_matrices.append((row_j, row_k))
    chosen = None
    for row_index in (0, 1):
        first = derivative_matrices[0][row_index]
        second = derivative_matrices[1][row_index]
        if any(first) or any(second):
            chosen = (first, second)
            break
    if chosen is None:
        raise ValueError("omega is undefined: the derivative pairing has rank zero.")
    row_for_h1, row_for_h2 = chosen
    # The selected derivative row is (a(h), b(h)); (b(h), -a(h)) spans
    # its kernel and is linear in h. This fixes a consistent projective scale.
    W: Matrix2 = ((row_for_h1[1], row_for_h2[1]), (-row_for_h1[0], -row_for_h2[0]))
    detW = W[0][0] * W[1][1] - W[0][1] * W[1][0]
    if detW == 0:
        raise ValueError("omega is not an isomorphism for this quadratic.")
    # Verify the full two-component differential condition exactly, including
    # the mixed term in h (testing e1, e2 and e1+e2 determines this quadratic identity).
    for z in ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(1), Fraction(1))):
        h = tuple(h_basis[0][i] * z[0] + h_basis[1][i] * z[1] for i in range(3))
        Fcoord = _matrix2_vec(W, z)
        F = _add(_scale(G, Fcoord[0]), _scale(K, Fcoord[1]))
        derivative = _apply_binary_quadratic_operator(h, F, variables)
        if derivative:
            raise ValueError("The exact omega identity failed; this frame is outside the valid chart.")
    return W


def _theta_matrix(g: Mapping[Exponent, Fraction], q_list: Sequence[Mapping[Exponent, Fraction]], i: int) -> Matrix2:
    """Construct theta_i : P(q_i^perp) -> P(q_(i+1)^perp) exactly."""
    ip, ipp = (i + 1) % 3, (i + 2) % 3
    q_i = _binary_coefficients(q_list[i], (ip, ipp))
    q_next = _binary_coefficients(q_list[ip], (i, ipp))
    if _quadratic_is_square(q_i) or _quadratic_is_square(q_next):
        raise ValueError("A q_i is a square; the paper's omega isomorphism does not apply.")
    W0 = _omega_matrix(q_i, (ip, ipp), ip)
    W1 = _omega_matrix(q_next, (i, ipp), i)
    # In Remark 2, psi(F)=lambda(F)c-F, where c=partial_(i'') g and
    # partial_(i')F=lambda(F) q_i. The chosen L0 basis has lambda=1,0.
    c = _differentiate_index(g, ipp)
    gamma = _coeff(c, tuple(3 if z == ipp else 0 for z in range(3)))
    P: Matrix2 = ((Fraction(1), Fraction(0)), (gamma, Fraction(-1)))
    return _matrix2_mul(_matrix2_inverse(W1), _matrix2_mul(P, W0))


def _rational_eigenvectors(matrix: Matrix2) -> Tuple[Tuple[Fraction, Fraction], ...]:
    a, b = matrix[0]
    c, d = matrix[1]
    trace = a + d
    disc = trace * trace - 4 * (a * d - b * c)
    root = _fraction_sqrt(disc)
    if root is None:
        return ()
    values = {(trace + root) / 2, (trace - root) / 2}
    vectors = []
    for lam in sorted(values):
        row0 = (a - lam, b)
        row1 = (c, d - lam)
        row = row0 if any(row0) else row1
        if not any(row):
            # Scalar matrix: every projective point is fixed. Try a deterministic
            # finite sample of rational lines; this is candidate generation, not
            # an exhaustive search of the infinite fixed-point family.
            candidates = tuple(
                (Fraction(1), Fraction(0))
                if slope is None
                else (Fraction(1), Fraction(slope))
                for slope in (None, -3, -2, -1, 0, 1, 2, 3)
            ) + ((Fraction(0), Fraction(1)),)
        else:
            candidates = (_nullspace_row_2(row),)
        for v in candidates:
            v = _normalize_projective(v)
            if _matrix2_vec(matrix, v) == (lam * v[0], lam * v[1]) and v not in vectors:
                vectors.append(v)
    return tuple(vectors)


def _binary_roots(h: Sequence[Fraction]) -> Tuple[Tuple[Fraction, Fraction], Tuple[Fraction, Fraction]]:
    a, b, c = h
    disc = b * b - 4 * a * c
    sqrt_disc = _fraction_sqrt(disc)
    if sqrt_disc is None or disc <= 0:
        raise ValueError("A cycle quadratic does not have two distinct rational real roots.")
    if a != 0:
        r1 = (-b + sqrt_disc) / (2 * a)
        r2 = (-b - sqrt_disc) / (2 * a)
        return ((r1, Fraction(1)), (r2, Fraction(1)))
    if b == 0:
        raise ValueError("Degenerate binary quadratic has no two distinct roots.")
    return ((Fraction(0), Fraction(1)), (Fraction(1), -c / b))


def _decompose_binary_quadratic_in_root_squares(
    q: Sequence[Fraction], roots: Sequence[Sequence[Fraction]]
) -> Tuple[Fraction, Fraction]:
    a, b, c = q
    (u0, u1), (w0, w1) = roots
    square_u = (u0 * u0, 2 * u0 * u1, u1 * u1)
    square_w = (w0 * w0, 2 * w0 * w1, w1 * w1)
    target = (a, b, c)
    solution = None
    for r, s in ((0, 1), (0, 2), (1, 2)):
        det = square_u[r] * square_w[s] - square_u[s] * square_w[r]
        if det:
            alpha = (target[r] * square_w[s] - target[s] * square_w[r]) / det
            beta = (square_u[r] * target[s] - square_u[s] * target[r]) / det
            solution = (alpha, beta)
            break
    if solution is None:
        raise ValueError("The two roots do not give independent square forms.")
    alpha, beta = solution
    if tuple(alpha * square_u[i] + beta * square_w[i] for i in range(3)) != target:
        raise ValueError("Apolar orthogonality did not yield the expected two-square span.")
    return alpha, beta


def _term_poly(weight: Fraction, form: Sequence[Fraction]) -> Poly:
    return _scale(_pow(_linear_form(form), 4), weight)


def _verify_terms_exact(target: Mapping[Exponent, Fraction], terms: Sequence[Tuple[Fraction, Sequence[Fraction]]]) -> bool:
    total: Poly = {}
    for weight, form in terms:
        total = _add(total, _term_poly(weight, form))
    exponents = [e for e in product(range(5), repeat=3) if sum(e) == 4]
    return all(_coeff(total, e) == _coeff(target, e) for e in exponents)


def _from_input(coefficients: Mapping[Exponent, object] | Sequence[object]) -> Poly:
    ternary_quartic_exponents = tuple(
        (a, b, 4 - a - b)
        for a in range(4, -1, -1)
        for b in range(4 - a, -1, -1)
    )
    if isinstance(coefficients, Mapping):
        out = {}
        for exponent, value in coefficients.items():
            if (
                not isinstance(exponent, (tuple, list))
                or len(exponent) != 3
                or any(isinstance(x, bool) or not isinstance(x, int) for x in exponent)
                or sum(exponent) != 4
                or min(exponent) < 0
            ):
                raise ValueError(f"Invalid quartic exponent: {exponent}")
            out[tuple(exponent)] = Q(value)
        return _clean(out)
    values = list(coefficients)
    if len(values) != 15:
        raise ValueError("A ternary quartic coefficient vector must have length 15.")
    return _clean({exponent: Q(value) for exponent, value in zip(ternary_quartic_exponents, values)})


def exact_projective_cycle_rank7_scout(
    coefficients: Mapping[Exponent, object] | Sequence[object],
    coordinate_frame: Sequence[Sequence[object]],
) -> Dict[str, object]:
    """Try De Paris' rational projective-cycle construction on one quartic/frame.

    Args:
        coefficients: 15 coefficients in the existing quartic coefficient order, or
            a sparse exponent-to-rational mapping. Floats are deliberately rejected.
        coordinate_frame: an invertible 3x3 rational matrix D defining t = D x.
            The differential operators used internally are the dual basis
            d/dt_i. To start from a matrix E whose rows are desired differential
            directions in the original x-coordinates, pass D = E^{-T}.

    Returns a status report. On success, the returned term list contains seven
    real rational fourth-power terms and exact_reconstruction is True. This
    establishes only a rank-at-most-seven witness for this input; it is not a
    minimality proof.
    """
    try:
        target_old = _from_input(coefficients)
        if _homogeneous_degree(target_old) != 4:
            raise ValueError("Target must be a nonzero homogeneous quartic.")
        raw_frame = tuple(tuple(row) for row in coordinate_frame)
        if len(raw_frame) != 3 or any(len(row) != 3 for row in raw_frame):
            raise ValueError("coordinate_frame must be a 3x3 matrix.")
        D = tuple(tuple(Q(x) for x in row) for row in raw_frame)
        Dinv = _inverse3(D)
        f = _substitute_linear_forms(target_old, Dinv)

        # Step 1 of Remark 3: v = partial_0 partial_1 partial_2 f.
        v_poly = _differentiate_index(_differentiate_index(_differentiate_index(f, 0), 1), 2)
        v = tuple(_coeff(v_poly, tuple(1 if i == j else 0 for i in range(3))) for j in range(3))
        if not any(v):
            return {"status": "triple_derivative_zero", "reason": "The chosen frame has v=0; choose another frame."}
        if any(value == 0 for value in v):
            return {"status": "invalid_antiderivative_frame", "reason": "At least one partial_i(v) is zero; the peeled term is undefined."}

        # Exact x0*x1*x2-antiderivative of v relative to itself.
        V_weight = Fraction(1, 24) / (v[0] * v[1] * v[2])
        V_poly = _term_poly(V_weight, v)
        g = _add(f, _scale(V_poly, -1))
        residual_triple = _differentiate_index(_differentiate_index(_differentiate_index(g, 0), 1), 2)
        if residual_triple:
            raise ArithmeticError("Exact peeling failed: triple derivative of g is nonzero.")

        q_list = []
        for i in range(3):
            ip, ipp = (i + 1) % 3, (i + 2) % 3
            q = _differentiate_index(_differentiate_index(g, ip), ipp)
            if not q:
                return {"status": "zero_second_derivative", "reason": f"q_{i} is zero."}
            if any(e[i] != 0 for e in q):
                raise ArithmeticError(f"q_{i} unexpectedly depends on the omitted coordinate.")
            qb = _binary_coefficients(q, (ip, ipp))
            if _quadratic_is_square(qb):
                return {"status": "square_second_derivative", "reason": f"q_{i} is a square; Proposition 1 does not apply."}
            q_list.append(q)

        # Build the three exact projective maps and their cyclic composition.
        theta = tuple(_theta_matrix(g, q_list, i) for i in range(3))
        cycle = _matrix2_mul(theta[2], _matrix2_mul(theta[1], theta[0]))
        fixed_points = _rational_eigenvectors(cycle)
        if not fixed_points:
            return {
                "status": "no_rational_fixed_point",
                "reason": "The projective cycle has no rational eigenline. Real/algebraic fixed points are outside this rational-only scout.",
                "theta_matrices": theta,
                "cycle_matrix": cycle,
            }

        last_reasons = []
        for h0_coords in fixed_points:
            h_coords = [h0_coords]
            h_coords.append(_normalize_projective(_matrix2_vec(theta[0], h_coords[-1])))
            h_coords.append(_normalize_projective(_matrix2_vec(theta[1], h_coords[-1])))
            returned = _normalize_projective(_matrix2_vec(theta[2], h_coords[-1]))
            if returned != _normalize_projective(h0_coords):
                raise ArithmeticError("Eigenline did not close under the exact projective cycle.")

            h_vectors = []
            for i in range(3):
                ip, ipp = (i + 1) % 3, (i + 2) % 3
                q_i = _binary_coefficients(q_list[i], (ip, ipp))
                basis = _q_perp_basis(q_i)
                h_vec = tuple(basis[0][j] * h_coords[i][0] + basis[1][j] * h_coords[i][1] for j in range(3))
                h_vectors.append(h_vec)

            try:
                roots_by_i = []
                for i in range(3):
                    ip, ipp = (i + 1) % 3, (i + 2) % 3
                    q_i = _binary_coefficients(q_list[i], (ip, ipp))
                    W_i = _omega_matrix(q_i, (ip, ipp), ip)
                    F_i_coordinates = _matrix2_vec(W_i, h_coords[i])
                    # The second basis vector is the exceptional pure kernel
                    # cubic t_(i'')^3 from Remark 2. The proposition's excluded
                    # point is avoided precisely when the omega image is not
                    # this exceptional cubic.
                    if F_i_coordinates[0] == 0:
                        raise ValueError("A cycle point maps to the exceptional pure kernel cubic.")
                    roots = _binary_roots(h_vectors[i])
                    roots_by_i.append(roots)
            except ValueError as exc:
                last_reasons.append(str(exc))
                continue

            # The six-term part is built by the three exact binary antiderivatives.
            terms_in_frame: List[Tuple[Fraction, Sequence[Fraction]]] = []
            valid = True
            for i in range(3):
                ip, ipp = (i + 1) % 3, (i + 2) % 3
                q_i = _binary_coefficients(q_list[i], (ip, ipp))
                try:
                    alpha, beta = _decompose_binary_quadratic_in_root_squares(q_i, roots_by_i[i])
                except ValueError as exc:
                    last_reasons.append(str(exc))
                    valid = False
                    break
                (u0, u1), (w0, w1) = roots_by_i[i]
                u = [Fraction(0)] * 3
                w = [Fraction(0)] * 3
                u[ip], u[ipp] = u0, u1
                w[ip], w[ipp] = w0, w1
                du = u[ip] * u[ipp]
                dw = w[ip] * w[ipp]
                if du == 0 or dw == 0:
                    last_reasons.append("A root is annihilated by one of the two integrating directions.")
                    valid = False
                    break
                wu = alpha / (12 * du)
                ww = beta / (12 * dw)
                if wu == 0 or ww == 0:
                    last_reasons.append("A quadratic summand has zero coefficient; this is not a seven-nonzero-term witness.")
                    valid = False
                    break
                terms_in_frame.extend(((wu, tuple(u)), (ww, tuple(w))))
            if not valid:
                continue

            # Append the peeled fourth power and return to the original coordinates.
            terms_old = []
            for weight, form in terms_in_frame + [(V_weight, v)]:
                old_form = tuple(sum(form[i] * D[i][j] for i in range(3)) for j in range(3))
                terms_old.append((weight, old_form))
            if len(terms_old) != 7 or not _verify_terms_exact(target_old, terms_old):
                last_reasons.append("The independently expanded seven-term identity did not match the input quartic.")
                continue

            return {
                "status": "exact_rational_rank_at_most_7_witness",
                "rank_terms": 7,
                "exact_reconstruction": True,
                "minimality_proved": False,
                "terms": [
                    {"weight": str(weight), "form": [str(x) for x in form]}
                    for weight, form in terms_old
                ],
                "coordinate_frame": [[str(x) for x in row] for row in D],
                "peeled_linear_form": [str(x) for x in v],
                "theta_matrices": [[[str(x) for x in row] for row in mat] for mat in theta],
                "cycle_matrix": [[str(x) for x in row] for row in cycle],
                "fixed_point": [str(x) for x in h0_coords],
                "cycle_points": [[str(x) for x in h] for h in h_coords],
                "middle_catalecticant": "not used as a lower-bound certificate",
                "field": "Q (embedded in R)",
            }
        return {
            "status": "fixed_points_fail_real_rational_root_conditions",
            "reason": last_reasons[-1] if last_reasons else (
                "Every rational fixed point tested failed the real rational-root/open-condition checks. "
                "For a scalar cycle matrix, the scout tests a finite deterministic sample because every projective point is fixed."
            ),
            "theta_matrices": theta,
            "cycle_matrix": cycle,
        }
    except (TypeError, ValueError, ArithmeticError, ZeroDivisionError) as exc:
        return {"status": "invalid_or_degenerate_frame", "reason": str(exc)}


def iter_small_integer_coordinate_frames(bound: int = 1) -> Iterable[Tuple[Tuple[int, int, int], ...]]:
    """Yield nonsingular small-integer coordinate frames D, identity first.

    Each frame defines t = D x; its dual differential operators are d/dt_i.
    The enumeration is deterministic. A bound of one considers entries in
    {-1,0,1}; use a caller-side frame limit to keep exploratory searches finite.
    """
    if isinstance(bound, bool) or not isinstance(bound, int) or bound < 1:
        raise ValueError("bound must be a positive integer")

    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    yield identity
    values = range(-bound, bound + 1)
    for flat in product(values, repeat=9):
        frame = (tuple(flat[0:3]), tuple(flat[3:6]), tuple(flat[6:9]))
        if frame == identity:
            continue
        if _det3(frame) != 0:
            yield frame


def search_coordinate_frames(
    coefficients: Mapping[Exponent, object] | Sequence[object],
    coordinate_frames: Iterable[Sequence[Sequence[object]]],
    *,
    max_frames: int | None = None,
) -> Dict[str, object]:
    """Try a deterministic caller-supplied stream of rational coordinate frames."""
    if max_frames is not None and (
        isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
    ):
        raise ValueError("max_frames must be a positive integer or None.")
    attempts = []
    for index, frame in enumerate(coordinate_frames):
        if max_frames is not None and index >= max_frames:
            break
        result = exact_projective_cycle_rank7_scout(coefficients, frame)
        attempts.append({"index": index, "status": result.get("status"), "reason": result.get("reason")})
        if result.get("exact_reconstruction"):
            result["frames_examined"] = index + 1
            result["failed_frame_summary"] = attempts[:-1]
            return result
    return {"status": "no_rational_candidate_found", "frames_examined": len(attempts), "attempts": attempts, "minimality_proved": False}


def scan_small_integer_coordinate_frames(
    coefficients: Mapping[Exponent, object] | Sequence[object],
    *,
    bound: int = 1,
    max_frames: int = 256,
) -> Dict[str, object]:
    """Convenience search over a bounded deterministic stream of GL(3,Q) coordinate frames."""
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer")
    return search_coordinate_frames(
        coefficients,
        iter_small_integer_coordinate_frames(bound),
        max_frames=max_frames,
    )


__all__ = [
    "exact_projective_cycle_rank7_scout",
    "iter_small_integer_coordinate_frames",
    "search_coordinate_frames",
    "scan_small_integer_coordinate_frames",
]
