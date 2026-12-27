"""Structured tools for real ternary quartic Waring decompositions.

A decomposition is represented as
    f(x,y,z) = sum_r weights[r] * (a[r]*x + b[r]*y + c[r]*z)**4.

The scalar weights remain separate from real linear forms; for even degree,
negative coefficients cannot be absorbed into a real fourth power.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, Iterable, Sequence, Tuple

import torch
from torch.func import jacrev

from neuro_geometric_engine import damped_least_squares

TERNARY_QUARTIC_EXPONENTS: Tuple[Tuple[int, int, int], ...] = tuple(
    (a, b, 4 - a - b)
    for a in range(4, -1, -1)
    for b in range(4 - a, -1, -1)
)
TERNARY_QUADRATIC_EXPONENTS: Tuple[Tuple[int, int, int], ...] = (
    (2, 0, 0), (0, 2, 0), (0, 0, 2),
    (1, 1, 0), (1, 0, 1), (0, 1, 1),
)


def _multinomial(exponents: Sequence[int]) -> int:
    total = sum(int(value) for value in exponents)
    result = math.factorial(total)
    for value in exponents:
        result //= math.factorial(int(value))
    return result


def pack_ternary_quartic(monomials: Dict[Tuple[int, int, int], float]) -> torch.Tensor:
    """Pack a sparse polynomial dictionary into the documented 15-coefficient order."""
    unknown = set(monomials) - set(TERNARY_QUARTIC_EXPONENTS)
    if unknown:
        raise ValueError(f"Unknown/non-quartic monomial exponents: {sorted(unknown)}")
    values = [float(monomials.get(exponent, 0.0)) for exponent in TERNARY_QUARTIC_EXPONENTS]
    return torch.tensor(values, dtype=torch.float64)


def unpack_ternary_quartic(coefficients: torch.Tensor) -> Dict[Tuple[int, int, int], float]:
    """Return a sparse dictionary, omitting zero coefficients."""
    vector = torch.as_tensor(coefficients)
    if vector.is_complex():
        raise TypeError("Ternary quartic coefficients must be real.")
    vector = vector.to(dtype=torch.float64).reshape(-1)
    if vector.numel() != 15:
        raise ValueError("A ternary quartic coefficient vector must contain 15 values.")
    return {
        exponent: float(value)
        for exponent, value in zip(TERNARY_QUARTIC_EXPONENTS, vector)
        if float(value) != 0.0
    }


def _quartic_coefficients_unchecked(forms: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
    """Autodiff-safe quartic coefficient expansion (validation is performed at API boundaries)."""
    coefficients = []
    x_values, y_values, z_values = forms.unbind(dim=1)
    for a, b, c in TERNARY_QUARTIC_EXPONENTS:
        term_values = scalars * x_values.pow(a) * y_values.pow(b) * z_values.pow(c)
        coefficients.append(_multinomial((a, b, c)) * term_values.sum())
    return torch.stack(coefficients)


def quartic_coefficients_from_decomposition(
    linear_forms: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable expansion of real fourth powers into 15 monomial coefficients."""
    forms = torch.as_tensor(linear_forms)
    if forms.is_complex():
        raise TypeError("Real Waring decompositions require real factors and weights.")
    forms = forms.to(dtype=torch.float64)
    raw_scalars = torch.as_tensor(weights, device=forms.device)
    if raw_scalars.is_complex():
        raise TypeError("Real Waring decompositions require real factors and weights.")
    scalars = raw_scalars.to(dtype=torch.float64).reshape(-1)
    if forms.ndim != 2 or forms.shape[1] != 3:
        raise ValueError("linear_forms must have shape (rank, 3).")
    if forms.shape[0] != scalars.numel() or forms.shape[0] < 1:
        raise ValueError("weights must have one scalar per linear form.")
    if not torch.isfinite(forms).all() or not torch.isfinite(scalars).all():
        raise ValueError("Decomposition parameters must be finite.")
    return _quartic_coefficients_unchecked(forms, scalars)


def canonicalize_waring_terms(
    linear_forms: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize each nonzero linear form and transfer its fourth-power scale to its weight."""
    forms = torch.as_tensor(linear_forms)
    if forms.is_complex():
        raise TypeError("Real Waring decompositions require real parameters.")
    forms = forms.to(dtype=torch.float64)
    raw_scalars = torch.as_tensor(weights, device=forms.device)
    if raw_scalars.is_complex():
        raise TypeError("Real Waring decompositions require real parameters.")
    scalars = raw_scalars.to(dtype=torch.float64).reshape(-1)
    if forms.ndim != 2 or forms.shape[1] != 3 or forms.shape[0] != scalars.numel():
        raise ValueError("Expected linear_forms=(rank,3) and weights=(rank,).")
    if not torch.isfinite(forms).all() or not torch.isfinite(scalars).all():
        raise ValueError("Decomposition parameters must be finite.")

    norms = torch.linalg.vector_norm(forms, dim=1)
    nonzero = norms > 0
    normalized = forms.clone()
    normalized_weights = scalars.clone()
    normalized[nonzero] = forms[nonzero] / norms[nonzero, None]
    normalized_weights[nonzero] = scalars[nonzero] * norms[nonzero].pow(4)
    if (~nonzero).any():
        normalized[~nonzero] = torch.tensor([1.0, 0.0, 0.0], dtype=forms.dtype, device=forms.device)
        normalized_weights[~nonzero] = 0.0
    return normalized, normalized_weights


def verify_ternary_quartic_decomposition(
    target_coefficients: torch.Tensor,
    linear_forms: torch.Tensor,
    weights: torch.Tensor,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> Dict[str, object]:
    """Independently rebuild each monomial coefficient with explicit scalar arithmetic."""
    target_raw = torch.as_tensor(target_coefficients)
    forms_raw = torch.as_tensor(linear_forms)
    scalars_raw = torch.as_tensor(weights)
    if target_raw.is_complex() or forms_raw.is_complex() or scalars_raw.is_complex():
        raise TypeError("Independent real Waring verification rejects complex inputs.")
    target = target_raw.to(dtype=torch.float64).reshape(-1).detach().cpu()
    forms = forms_raw.to(dtype=torch.float64).detach().cpu()
    scalars = scalars_raw.to(dtype=torch.float64).reshape(-1).detach().cpu()
    if target.numel() != 15:
        raise ValueError("target_coefficients must contain 15 values.")
    if forms.ndim != 2 or forms.shape[1] != 3 or forms.shape[0] != scalars.numel():
        raise ValueError("Expected linear_forms=(rank,3) and weights=(rank,).")
    if not torch.isfinite(target).all() or not torch.isfinite(forms).all() or not torch.isfinite(scalars).all():
        raise ValueError("Verifier inputs must be finite.")

    rebuilt_values = []
    for a, b, c in TERNARY_QUARTIC_EXPONENTS:
        accumulated = 0.0
        for term_index in range(forms.shape[0]):
            x, y, z = (float(value) for value in forms[term_index])
            scalar = float(scalars[term_index])
            accumulated += scalar * (x ** a) * (y ** b) * (z ** c)
        rebuilt_values.append(float(_multinomial((a, b, c))) * accumulated)

    rebuilt = torch.tensor(rebuilt_values, dtype=torch.float64)
    residual = rebuilt - target
    max_abs = float(torch.max(torch.abs(residual)).item())
    target_norm = float(torch.linalg.vector_norm(target).item())
    residual_norm = float(torch.linalg.vector_norm(residual).item())
    relative_error = residual_norm / max(target_norm, torch.finfo(torch.float64).tiny)
    scale = float(torch.max(torch.abs(target)).item())
    tolerance = float(atol) + float(rtol) * scale
    return {
        "passed": bool(max_abs <= tolerance),
        "rank_terms": int(forms.shape[0]),
        "max_abs_error": max_abs,
        "relative_l2_error": relative_error,
        "target_l2_norm": target_norm,
        "reconstruction_l2_error": residual_norm,
        "tolerance": tolerance,
        "target_coefficients": target,
        "reconstructed_coefficients": rebuilt,
        "residual_coefficients": residual,
    }


def verify_exact_rational_ternary_quartic(
    target_coefficients: Sequence[object],
    linear_forms: Sequence[Sequence[object]],
    weights: Sequence[object],
) -> Dict[str, object]:
    """Verify a rational Waring decomposition using exact Fraction arithmetic.

    Only integers, Fraction instances and rational strings such as "3/7" are
    accepted. Binary floats are deliberately rejected: converting an
    approximation to a Fraction is not an exact certificate of the intended
    mathematical coefficient.
    """
    def as_fraction(value, label: str) -> Fraction:
        if isinstance(value, bool) or isinstance(value, float) or isinstance(value, complex):
            raise TypeError(f"{label} must use int, Fraction or rational-string entries; floats are not exact.")
        if isinstance(value, Fraction):
            return value
        if isinstance(value, (int, str)):
            try:
                return Fraction(value)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"Invalid rational value in {label}: {value!r}") from exc
        raise TypeError(f"Unsupported exact rational type in {label}: {type(value).__name__}")

    target = [as_fraction(value, "target_coefficients") for value in target_coefficients]
    if len(target) != len(TERNARY_QUARTIC_EXPONENTS):
        raise ValueError("target_coefficients must contain exactly 15 entries.")

    forms = []
    for row in linear_forms:
        converted = [as_fraction(value, "linear_forms") for value in row]
        if len(converted) != 3:
            raise ValueError("Every linear form must contain exactly three entries.")
        forms.append(converted)
    scalars = [as_fraction(value, "weights") for value in weights]
    if not forms or len(forms) != len(scalars):
        raise ValueError("Provide at least one linear form and exactly one weight per form.")

    rebuilt = []
    for a, b, c in TERNARY_QUARTIC_EXPONENTS:
        accumulated = Fraction(0, 1)
        multinomial = _multinomial((a, b, c))
        for form, scalar in zip(forms, scalars):
            x, y, z = form
            accumulated += scalar * (x ** a) * (y ** b) * (z ** c)
        rebuilt.append(Fraction(multinomial, 1) * accumulated)

    residual = [actual - expected for actual, expected in zip(rebuilt, target)]
    exact_match = all(value == 0 for value in residual)
    max_abs_residual = max((abs(value) for value in residual), default=Fraction(0, 1))
    return {
        "exact_match": bool(exact_match),
        "rank_terms": len(forms),
        "target_coefficients": target,
        "reconstructed_coefficients": rebuilt,
        "residual_coefficients": residual,
        "max_abs_residual": max_abs_residual,
        "arithmetic": "exact rational Fraction",
    }


def middle_catalecticant(target_coefficients: torch.Tensor) -> torch.Tensor:
    """Build the 6x6 middle catalecticant using derivative-pairing entries."""
    coefficients = torch.as_tensor(target_coefficients)
    if coefficients.is_complex():
        raise TypeError("The real middle catalecticant requires real coefficients.")
    coefficients = coefficients.to(dtype=torch.float64).reshape(-1)
    if coefficients.numel() != 15:
        raise ValueError("target_coefficients must contain 15 values.")
    coefficient_map = dict(zip(TERNARY_QUARTIC_EXPONENTS, coefficients.tolist()))
    matrix_rows = []
    for alpha in TERNARY_QUADRATIC_EXPONENTS:
        row = []
        for beta in TERNARY_QUADRATIC_EXPONENTS:
            gamma = tuple(alpha[k] + beta[k] for k in range(3))
            factorial = math.prod(math.factorial(value) for value in gamma)
            row.append(float(factorial) * coefficient_map[gamma])
        matrix_rows.append(row)
    return torch.tensor(matrix_rows, dtype=torch.float64)


def numerical_catalecticant_signature(
    target_coefficients: torch.Tensor,
    *,
    relative_tolerance: float = 1e-10,
) -> Dict[str, object]:
    """Numerical signature diagnostic only; it is not an exact sign certificate."""
    matrix = middle_catalecticant(target_coefficients)
    eigenvalues = torch.linalg.eigvalsh(matrix)
    scale = max(1.0, float(torch.max(torch.abs(eigenvalues)).item()))
    tolerance = float(relative_tolerance) * scale
    positive = int((eigenvalues > tolerance).sum().item())
    negative = int((eigenvalues < -tolerance).sum().item())
    zero = int(eigenvalues.numel() - positive - negative)
    return {
        "signature": (positive, negative, zero),
        "eigenvalues": eigenvalues,
        "tolerance": tolerance,
        "is_numerical_diagnostic_only": True,
    }


def initialize_waring_parameters(
    target_coefficients: torch.Tensor,
    rank: int,
    seed: int = 42,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Deterministically initialize 3 coordinates per linear form plus R real weights."""
    target = torch.as_tensor(target_coefficients)
    if target.is_complex():
        raise TypeError("Real ternary quartic search requires real coefficients.")
    target = target.to(dtype=torch.float64).reshape(-1)
    if target.numel() != 15 or int(rank) < 1:
        raise ValueError("Expected 15 target coefficients and a positive rank.")
    if not torch.isfinite(target).all():
        raise ValueError("target_coefficients must be finite.")
    if generator is None:
        generator = torch.Generator(device=target.device)
    generator.manual_seed(int(seed))
    forms = torch.randn(
        (int(rank), 3), dtype=torch.float64, device=target.device, generator=generator
    )
    scale = max(float(torch.linalg.vector_norm(target).item()) / int(rank), 1e-3)
    weights = scale * torch.randn(
        int(rank), dtype=torch.float64, device=target.device, generator=generator
    )
    return torch.cat((forms.reshape(-1), weights))


def solve_real_ternary_quartic(
    target_coefficients: torch.Tensor,
    rank: int,
    *,
    trials: int = 8,
    steps: int = 120,
    seed: int = 42,
    initial_parameters: torch.Tensor | None = None,
    damping: float = 1e-3,
    lm_method: str = "svd",
    tolerance: float = 1e-12,
) -> Tuple[float, torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Search for a real symmetric Waring decomposition of a ternary quartic.

    The optimization parameterization has 3R raw linear-form coordinates and R
    unrestricted real weights. Each linear form is normalized to the unit sphere
    inside the residual map, fixing the scale gauge while retaining signed weights.
    The returned factors are independently checked by verify_ternary_quartic_decomposition.

    This is a numerical candidate search, not a lower-bound or minimality proof.
    """
    target = torch.as_tensor(target_coefficients)
    if target.is_complex():
        raise TypeError("Real ternary quartic search requires real coefficients.")
    target = target.to(dtype=torch.float64).reshape(-1)
    if target.numel() != 15:
        raise ValueError("target_coefficients must contain exactly 15 monomial coefficients.")
    if not torch.isfinite(target).all():
        raise ValueError("target_coefficients must be finite.")
    if int(rank) < 1 or int(trials) < 1 or int(steps) < 1:
        raise ValueError("rank, trials and steps must be positive.")
    if float(damping) <= 0 or float(tolerance) <= 0:
        raise ValueError("damping and tolerance must be positive.")
    if lm_method.lower() not in {"svd", "qr", "normal"}:
        raise ValueError("lm_method must be svd, qr or normal.")

    rank = int(rank)
    expected = 4 * rank
    generator = torch.Generator(device=target.device)
    residual_evaluations = 0
    jacobian_evaluations = 0
    accepted_steps = 0
    rejected_steps = 0
    trial_errors = []
    best_error = float("inf")
    best_parameters = None
    stop_reason = "maximum_trials"

    def unpack(parameters):
        raw_forms = parameters[: 3 * rank].reshape(rank, 3)
        norms = torch.linalg.vector_norm(raw_forms, dim=1, keepdim=True).clamp_min(1e-12)
        forms = raw_forms / norms
        weights = parameters[3 * rank :]
        return forms, weights

    def residual_fn(parameters):
        nonlocal residual_evaluations
        residual_evaluations += 1
        forms, weights = unpack(parameters)
        return _quartic_coefficients_unchecked(forms, weights) - target

    jacobian_fn = jacrev(residual_fn)

    for trial in range(int(trials)):
        if trial == 0 and initial_parameters is not None:
            if not torch.is_tensor(initial_parameters) or initial_parameters.numel() != expected:
                raise ValueError(f"initial_parameters must contain exactly {expected} values.")
            if initial_parameters.is_complex():
                raise TypeError("initial_parameters must be real.")
            parameters = initial_parameters.to(
                dtype=torch.float64, device=target.device
            ).reshape(-1).detach().clone()
            if not torch.isfinite(parameters).all():
                raise ValueError("initial_parameters must be finite.")
        else:
            parameters = initialize_waring_parameters(
                target, rank, seed=seed + 104729 * trial, generator=generator
            )

        local_damping = float(damping)
        local_best = float("inf")
        local_best_parameters = parameters.detach().clone()
        for _ in range(int(steps)):
            residual = residual_fn(parameters)
            error = float(torch.linalg.vector_norm(residual).item())
            if not math.isfinite(error):
                rejected_steps += 1
                break
            if error < local_best:
                local_best = error
                local_best_parameters = parameters.detach().clone()
            if error < float(tolerance):
                stop_reason = "tolerance_reached"
                break

            J = jacobian_fn(parameters)
            jacobian_evaluations += 1
            direction = damped_least_squares(
                J, residual, local_damping, method=lm_method
            )

            accepted = False
            scale = 1.0
            for _ in range(12):
                candidate = parameters + scale * direction
                if torch.isfinite(candidate).all():
                    candidate_residual = residual_fn(candidate)
                    candidate_error = float(torch.linalg.vector_norm(candidate_residual).item())
                    if math.isfinite(candidate_error) and candidate_error < error:
                        parameters = candidate
                        accepted = True
                        accepted_steps += 1
                        if candidate_error < local_best:
                            local_best = candidate_error
                            local_best_parameters = candidate.detach().clone()
                        break
                scale *= 0.5

            if accepted:
                local_damping = max(1e-14, local_damping * 0.5)
            else:
                rejected_steps += 1
                local_damping = min(1e8, local_damping * 10.0)
                if local_damping >= 1e8:
                    break

        # Damped least-squares polish on the best iterate from this trial.
        parameters = local_best_parameters.clone()
        for _ in range(20):
            residual = residual_fn(parameters)
            error = float(torch.linalg.vector_norm(residual).item())
            if error < float(tolerance):
                break
            J = jacobian_fn(parameters)
            jacobian_evaluations += 1
            direction = damped_least_squares(J, residual, 1e-13, method=lm_method)
            accepted = False
            scale = 1.0
            for _ in range(12):
                candidate = parameters + scale * direction
                if torch.isfinite(candidate).all():
                    candidate_residual = residual_fn(candidate)
                    candidate_error = float(torch.linalg.vector_norm(candidate_residual).item())
                    if math.isfinite(candidate_error) and candidate_error < error:
                        parameters = candidate
                        accepted = True
                        accepted_steps += 1
                        if candidate_error < local_best:
                            local_best = candidate_error
                            local_best_parameters = candidate.detach().clone()
                        break
                scale *= 0.5
            if not accepted:
                rejected_steps += 1
                break

        trial_errors.append(float(local_best))
        if local_best < best_error:
            best_error = float(local_best)
            best_parameters = local_best_parameters.clone()
        if best_error < float(tolerance):
            stop_reason = "tolerance_reached"
            break

    if best_parameters is None:
        raise RuntimeError("Waring solver did not produce a finite candidate.")
    forms, weights = unpack(best_parameters)
    independent_report = verify_ternary_quartic_decomposition(
        target, forms, weights, atol=float(tolerance), rtol=float(tolerance)
    )
    diagnostics: Dict[str, object] = {
        "solver": "real-ternary-quartic-waring",
        "rank_terms": rank,
        "trials_requested": int(trials),
        "trials_completed": len(trial_errors),
        "trial_errors": trial_errors,
        "residual_evaluations": residual_evaluations,
        "jacobian_evaluations": jacobian_evaluations,
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "best_error": float(best_error),
        "stop_reason": stop_reason,
        "independent_verifier_passed": bool(independent_report["passed"]),
        "independent_max_abs_error": float(independent_report["max_abs_error"]),
        "field": "real",
        "minimality_proved": False,
    }
    return float(best_error), forms, weights, diagnostics


def fermat_ternary_quartic() -> torch.Tensor:
    """Coefficient vector of x^4 + y^4 + z^4 (a known rank-3 example)."""
    return pack_ternary_quartic({
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
    })

def bbo_hyperbolic_rank7_lower_bound_example() -> torch.Tensor:
    """Hyperbolic BBO quartic whose literature lower bound is real Waring rank >= 7.

    The polynomial is x^4+y^4+z^4-3x^2y^2-3x^2z^2+y^2z^2.
    Bernardi, Blekherman and Ottaviani prove hyperbolicity and middle-
    catalecticant signature (4,2), which imply real rank at least 7.
    Our numerical seven-term reconstruction is an upper-bound candidate,
    not an exact certificate by itself.
    """
    return pack_ternary_quartic({
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
        (2, 2, 0): -3.0,
        (2, 0, 2): -3.0,
        (0, 2, 2): 1.0,
    })


def bbo_rank7_typical_example() -> torch.Tensor:
    """Backward-compatible alias; only the literature rank >= 7 bound is established."""
    return bbo_hyperbolic_rank7_lower_bound_example()


def xyz_line_product_ternary_quartic() -> torch.Tensor:
    """Return f=xyz(x+y+z), a literature rank-7 real ternary quartic."""
    return pack_ternary_quartic({
        (2, 1, 1): 1.0,
        (1, 2, 1): 1.0,
        (1, 1, 2): 1.0,
    })


def exact_xyz_line_product_rank7_decomposition():
    """Return the exact rational 7-term identity for xyz(x+y+z).

    12 xyz(x+y+z) = x^4+y^4+z^4
        -(x+y)^4-(x+z)^4-(y+z)^4+(x+y+z)^4.

    The real-rank-7 example and identity are recorded in
    Michałek, Moon, Sturmfels and Ventura, Real rank geometry of ternary forms,
    Example 4.4 (2017). This is an exact upper-bound witness; the cited
    literature supplies the rank-7 classification.
    """
    from fractions import Fraction

    target = [
        Fraction(1, 1) if exponent in {(2, 1, 1), (1, 2, 1), (1, 1, 2)}
        else Fraction(0, 1)
        for exponent in TERNARY_QUARTIC_EXPONENTS
    ]
    forms = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ]
    weights = [
        Fraction(1, 12),
        Fraction(1, 12),
        Fraction(1, 12),
        Fraction(-1, 12),
        Fraction(-1, 12),
        Fraction(-1, 12),
        Fraction(1, 12),
    ]
    return target, forms, weights


def verify_exact_xyz_line_product_rank7_control() -> Dict[str, object]:
    """Run the independent exact-rational verifier on the literature identity."""
    target, forms, weights = exact_xyz_line_product_rank7_decomposition()
    return verify_exact_rational_ternary_quartic(target, forms, weights)



__all__ = [
    "TERNARY_QUADRATIC_EXPONENTS",
    "TERNARY_QUARTIC_EXPONENTS",
    "bbo_hyperbolic_rank7_lower_bound_example",
    "bbo_rank7_typical_example",
    "canonicalize_waring_terms",
    "exact_xyz_line_product_rank7_decomposition",
    "fermat_ternary_quartic",
    "initialize_waring_parameters",
    "middle_catalecticant",
    "numerical_catalecticant_signature",
    "pack_ternary_quartic",
    "quartic_coefficients_from_decomposition",
    "solve_real_ternary_quartic",
    "unpack_ternary_quartic",
    "verify_exact_rational_ternary_quartic",
    "verify_exact_xyz_line_product_rank7_control",
    "xyz_line_product_ternary_quartic",
    "verify_ternary_quartic_decomposition",
]
