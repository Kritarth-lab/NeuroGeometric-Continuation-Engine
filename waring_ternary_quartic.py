"""Structured tools for real ternary quartic Waring decompositions.

A decomposition is represented as
    f(x,y,z) = sum_r weights[r] * (a[r]*x + b[r]*y + c[r]*z)**4.

The scalar weights remain separate from real linear forms; for even degree,
negative coefficients cannot be absorbed into a real fourth power.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import torch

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
    vector = torch.as_tensor(coefficients, dtype=torch.float64).reshape(-1)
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
    scalars = torch.as_tensor(weights, dtype=torch.float64, device=forms.device).reshape(-1)
    if forms.ndim != 2 or forms.shape[1] != 3:
        raise ValueError("linear_forms must have shape (rank, 3).")
    if forms.shape[0] != scalars.numel() or forms.shape[0] < 1:
        raise ValueError("weights must have one scalar per linear form.")
    if scalars.is_complex():
        raise TypeError("Real Waring decompositions require real factors and weights.")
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
    scalars = torch.as_tensor(weights, dtype=torch.float64, device=forms.device).reshape(-1)
    if forms.ndim != 2 or forms.shape[1] != 3 or forms.shape[0] != scalars.numel():
        raise ValueError("Expected linear_forms=(rank,3) and weights=(rank,).")
    if scalars.is_complex():
        raise TypeError("Real Waring decompositions require real parameters.")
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
    target = torch.as_tensor(target_coefficients, dtype=torch.float64).reshape(-1).detach().cpu()
    forms = torch.as_tensor(linear_forms, dtype=torch.float64).detach().cpu()
    scalars = torch.as_tensor(weights, dtype=torch.float64).reshape(-1).detach().cpu()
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


def middle_catalecticant(target_coefficients: torch.Tensor) -> torch.Tensor:
    """Build the 6x6 middle catalecticant using derivative-pairing entries."""
    coefficients = torch.as_tensor(target_coefficients, dtype=torch.float64).reshape(-1)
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


def fermat_ternary_quartic() -> torch.Tensor:
    """Coefficient vector of x^4 + y^4 + z^4 (a known rank-3 example)."""
    return pack_ternary_quartic({
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
    })

def bbo_rank7_typical_example() -> torch.Tensor:
    """Literature real ternary quartic with typical rank 7.

    The polynomial is x^4+y^4+z^4-3x^2y^2-3x^2z^2+y^2z^2.
    The source argument combines real-curve geometry with middle-catalecticant
    signature (4,2); the signature alone is not a full rank certificate.
    """
    return pack_ternary_quartic({
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
        (2, 2, 0): -3.0,
        (2, 0, 2): -3.0,
        (0, 2, 2): 1.0,
    })



__all__ = [
    "TERNARY_QUADRATIC_EXPONENTS",
    "TERNARY_QUARTIC_EXPONENTS",
    "bbo_rank7_typical_example",
    "canonicalize_waring_terms",
    "fermat_ternary_quartic",
    "middle_catalecticant",
    "numerical_catalecticant_signature",
    "pack_ternary_quartic",
    "quartic_coefficients_from_decomposition",
    "unpack_ternary_quartic",
    "verify_ternary_quartic_decomposition",
]
