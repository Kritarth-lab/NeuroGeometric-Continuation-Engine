"""Dimension-safe completion geometry for real ER-22 tensor searches.

For fixed U,V, the exact third-factor completion equations are

    Z Q = 0,    P Q = I_out,    where Q = W.T.

A completion exists iff P restricted to the entire ker(Z) is onto.
This module uses the complete right nullspace (not an arbitrary fixed-size
slice) and also provides a smooth, scale-normalized training surrogate.

Numerical rank decisions are diagnostics, not exact proofs. Exact candidate
verification remains the job of rank22_exact_benchmark.verify_exact and
verify_ZP_completion.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def _matrix(value: Any, name: str, *, device=None, dtype=None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        result = value
        if device is not None or dtype is not None:
            result = result.to(device=device or result.device, dtype=dtype or result.dtype)
    else:
        result = torch.as_tensor(value, device=device, dtype=dtype or torch.float64)
    if result.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if result.is_complex():
        raise TypeError(f"{name} must be real-valued")
    if not result.is_floating_point():
        result = result.to(dtype=torch.float64)
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return result


def _validate_pair(Z: Any, P: Any):
    z = _matrix(Z, "Z")
    p = _matrix(P, "P", device=z.device, dtype=z.dtype)
    if z.shape[1] == 0:
        raise ValueError("Z must have at least one column")
    if p.shape[1] != z.shape[1]:
        raise ValueError("P and Z must have the same number of columns")
    if p.shape[0] == 0:
        raise ValueError("P must have at least one output row")
    return z, p


def _rank_tolerance(singular_values: torch.Tensor, shape, rtol, atol):
    largest = float(singular_values[0].detach().cpu()) if singular_values.numel() else 0.0
    if rtol is None:
        rtol = max(shape) * torch.finfo(singular_values.dtype).eps
    if rtol < 0 or atol < 0:
        raise ValueError("rtol and atol must be nonnegative")
    return max(float(atol), float(rtol) * largest)


def full_nullspace_geometry(
    Z: Any,
    P: Any,
    *,
    rtol: Optional[float] = None,
    atol: float = 0.0,
    completion_rtol: Optional[float] = None,
    completion_atol: float = 0.0,
) -> Dict[str, Any]:
    """Analyze completion using every numerically detected null direction.

    Returns an orthonormal basis N for ker(Z), A=P@N, the basis-independent
    Gram matrix A@A.T, and (when surjective) the minimum-norm completion
    Q=N A^+.

    Shapes: Z=(m,r), P=(out,r), N=(r,nullity), Q=(r,out).
    """
    z, p = _validate_pair(Z, P)
    # full_matrices=True guarantees all right-singular directions are returned.
    _, s, vh = torch.linalg.svd(z, full_matrices=True)
    z_tol = _rank_tolerance(s, z.shape, rtol, atol)
    z_rank = int((s > z_tol).sum().item())
    n_basis = vh[z_rank:, :].transpose(0, 1).contiguous()
    nullity = n_basis.shape[1]
    a = p @ n_basis
    gram = a @ a.transpose(0, 1)
    gram = (gram + gram.transpose(0, 1)) * 0.5
    eigvals = torch.linalg.eigvalsh(gram)
    a_s = torch.linalg.svdvals(a)

    if completion_rtol is None:
        completion_rtol = max(a.shape) * torch.finfo(a.dtype).eps
    a_largest = float(a_s[0].detach().cpu()) if a_s.numel() else 0.0
    a_tol = max(float(completion_atol), float(completion_rtol) * a_largest)
    output_rank = int((a_s > a_tol).sum().item())
    surjective = nullity >= p.shape[0] and output_rank == p.shape[0]

    report: Dict[str, Any] = {
        "estimated_rank_Z": z_rank,
        "estimated_nullity_Z": nullity,
        "required_nullity": p.shape[0],
        "Z_singular_values": s.detach(),
        "Z_rank_tolerance": z_tol,
        "restricted_map_singular_values": a_s.detach(),
        "restricted_map_rank": output_rank,
        "restricted_map_tolerance": a_tol,
        "restricted_map_sigma_min": (a_s[-1].detach() if a_s.numel() else torch.tensor(0.0, device=z.device, dtype=z.dtype)),
        "restricted_map_sigma_max": (a_s[0].detach() if a_s.numel() else torch.tensor(0.0, device=z.device, dtype=z.dtype)),
        "gram_eigenvalues": eigvals.detach(),
        "surjective": surjective,
        "nullspace_basis": n_basis.detach(),
        "nullspace_projector": (n_basis @ n_basis.transpose(0, 1)).detach(),
        "completion_Q": None,
        "completion_W": None,
        "ZQ_residual": None,
        "PQ_minus_I_residual": None,
    }

    if surjective:
        identity = torch.eye(p.shape[0], dtype=p.dtype, device=p.device)
        # An SVD-based pseudoinverse avoids squaring the condition number.
        a_pinv = torch.linalg.pinv(a, rtol=completion_rtol, atol=completion_atol)
        q = n_basis @ a_pinv
        zq = z @ q
        pq_minus_i = p @ q - identity
        report.update({
            "completion_Q": q.detach(),
            "completion_W": q.transpose(0, 1).detach(),
            "ZQ_residual": torch.linalg.matrix_norm(zq).detach(),
            "PQ_minus_I_residual": torch.linalg.matrix_norm(pq_minus_i).detach(),
        })
    return report


def complete_third_factor(
    Z: Any,
    P: Any,
    *,
    rtol: Optional[float] = None,
    atol: float = 0.0,
    completion_rtol: Optional[float] = None,
    completion_atol: float = 0.0,
) -> Dict[str, Any]:
    """Return Q=W.T and W when the full-nullspace test succeeds."""
    return full_nullspace_geometry(
        Z, P, rtol=rtol, atol=atol,
        completion_rtol=completion_rtol,
        completion_atol=completion_atol,
    )


def smooth_completion_objective(
    Z: Any,
    P: Any,
    *,
    target_rank: int = 13,
    relative_ridge: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Differentiable, dimension-safe surrogate for optimizing U,V.

    The smooth projector K_eps = eps * (Z.T @ Z + eps I)^(-1) converges
    to the orthogonal projector onto ker(Z) as eps -> 0. It has no fixed-nine-
    vector assumption. A separate normalized singular-value tail penalty
    drives rank(Z) <= target_rank.

    This is a training surrogate, not an exact rank or surjectivity certificate.
    The relative ridge makes K_eps invariant under common nonzero scaling of Z.
    """
    z, p = _validate_pair(Z, P)
    if target_rank < 0 or target_rank >= z.shape[1]:
        raise ValueError("target_rank must be in [0, number_of_columns-1]")
    if relative_ridge <= 0:
        raise ValueError("relative_ridge must be positive")

    singular_values = torch.linalg.svdvals(z)
    tiny = torch.finfo(z.dtype).tiny
    scale = singular_values[0].square() if singular_values.numel() else torch.ones((), dtype=z.dtype, device=z.device)
    scale = torch.where(scale > tiny, scale, torch.ones_like(scale))
    ridge = relative_ridge * scale
    identity_r = torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    gram_z = z.transpose(0, 1) @ z
    soft_projector = ridge * torch.linalg.solve(gram_z + ridge * identity_r, identity_r)
    soft_projector = (soft_projector + soft_projector.transpose(0, 1)) * 0.5

    output_gram = p @ soft_projector @ p.transpose(0, 1)
    output_gram = (output_gram + output_gram.transpose(0, 1)) * 0.5
    output_eigs = torch.linalg.eigvalsh(output_gram)
    avg_eig = torch.trace(output_gram) / p.shape[0]
    surjectivity_ratio = (output_eigs[0] / avg_eig.clamp_min(tiny)).clamp(min=0.0, max=1.0)

    tail = singular_values[target_rank:]
    tail_energy = tail.square().sum() / singular_values.square().sum().clamp_min(tiny)
    surjectivity_loss = 1.0 - surjectivity_ratio

    return {
        "rank_tail_energy": tail_energy,
        "surjectivity_ratio": surjectivity_ratio,
        "surjectivity_loss": surjectivity_loss,
        "combined_equal_weight_loss": tail_energy + surjectivity_loss,
        "singular_values": singular_values,
        "soft_nullspace_projector": soft_projector,
        "output_gram": output_gram,
        "output_gram_eigenvalues": output_eigs,
        "ridge": ridge,
    }
