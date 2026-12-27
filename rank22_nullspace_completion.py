"""Dimension-safe completion geometry and differentiable ER-22 factor bridge."""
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


def _balance_columns(z: torch.Tensor, p: torch.Tensor):
    """Remove redundant shared per-term column scalings from (Z,P)."""
    norms = torch.linalg.vector_norm(torch.cat((z, p), dim=0), dim=0)
    safe = torch.where(norms > torch.finfo(z.dtype).tiny, norms, torch.ones_like(norms))
    return z / safe, p / safe, safe


def _rank_tolerance(s, shape, rtol, atol):
    largest = float(s[0].detach().cpu()) if s.numel() else 0.0
    if rtol is None:
        rtol = max(shape) * torch.finfo(s.dtype).eps
    if rtol < 0 or atol < 0:
        raise ValueError("rtol and atol must be nonnegative")
    return max(float(atol), float(rtol) * largest)


def full_nullspace_geometry(
    Z: Any, P: Any, *, rtol: Optional[float] = None, atol: float = 0.0,
    completion_rtol: Optional[float] = None, completion_atol: float = 0.0,
) -> Dict[str, Any]:
    """Analyze the entire numerical ker(Z), not an arbitrary fixed-size slice.

    In balanced coordinates let N span ker(Z_b), A=P_b N. Completion exists
    iff rank(A)=number of output rows. A minimum-norm completion in balanced
    coordinates is mapped back to original coordinates before being returned.
    """
    z, p = _validate_pair(Z, P)
    zb, pb, norms = _balance_columns(z, p)
    _, s, vh = torch.linalg.svd(zb, full_matrices=True)
    ztol = _rank_tolerance(s, zb.shape, rtol, atol)
    zrank = int((s > ztol).sum().item())
    n = vh[zrank:, :].transpose(0, 1).contiguous()
    nullity = n.shape[1]
    a = pb @ n
    gram = a @ a.T
    gram = (gram + gram.T) * 0.5
    eig = torch.linalg.eigvalsh(gram)
    ass = torch.linalg.svdvals(a)
    if completion_rtol is None:
        completion_rtol = max(a.shape) * torch.finfo(a.dtype).eps
    amax = float(ass[0].detach().cpu()) if ass.numel() else 0.0
    atol_a = max(float(completion_atol), float(completion_rtol) * amax)
    arank = int((ass > atol_a).sum().item())
    surjective = nullity >= p.shape[0] and arank == p.shape[0]
    result: Dict[str, Any] = {
        "estimated_rank_Z": zrank,
        "estimated_nullity_Z": nullity,
        "required_nullity": p.shape[0],
        "Z_singular_values": s.detach(),
        "joint_column_norms": norms.detach(),
        "Z_rank_tolerance": ztol,
        "restricted_map_singular_values": ass.detach(),
        "restricted_map_rank": arank,
        "restricted_map_tolerance": atol_a,
        "restricted_map_sigma_min": ass[-1].detach() if ass.numel() else torch.tensor(0., device=z.device, dtype=z.dtype),
        "restricted_map_sigma_max": ass[0].detach() if ass.numel() else torch.tensor(0., device=z.device, dtype=z.dtype),
        "gram_eigenvalues": eig.detach(),
        "surjective": surjective,
        "nullspace_basis_balanced_coordinates": n.detach(),
        "nullspace_projector_balanced_coordinates": (n @ n.T).detach(),
        "completion_Q": None,
        "completion_Q_balanced_coordinates": None,
        "completion_W": None,
        "ZQ_residual": None,
        "PQ_minus_I_residual": None,
    }
    if surjective:
        eye = torch.eye(p.shape[0], dtype=p.dtype, device=p.device)
        apinv = torch.linalg.pinv(a, rtol=completion_rtol, atol=completion_atol)
        qb = n @ apinv
        # Zb=ZD and Pb=PD, so Q_original = D Q_balanced.
        q = norms.reciprocal()[:, None] * qb
        result.update({
            "completion_Q": q.detach(),
            "completion_Q_balanced_coordinates": qb.detach(),
            "completion_W": q.T.detach(),
            "ZQ_residual": torch.linalg.matrix_norm(z @ q).detach(),
            "PQ_minus_I_residual": torch.linalg.matrix_norm(p @ q - eye).detach(),
        })
    return result


def complete_third_factor(
    Z: Any, P: Any, *, rtol: Optional[float] = None, atol: float = 0.0,
    completion_rtol: Optional[float] = None, completion_atol: float = 0.0,
) -> Dict[str, Any]:
    """Return a numerical Q=W.T completion when full-kernel surjectivity holds."""
    return full_nullspace_geometry(
        Z, P, rtol=rtol, atol=atol,
        completion_rtol=completion_rtol, completion_atol=completion_atol,
    )


def build_ZP_torch(U: Any, V: Any):
    """Differentiably construct the 72-by-r Z and 9-by-r P from 9-by-r U,V.

    Row-major entry order and path-contrast ordering match
    rank22_exact_benchmark.build_ZP_exact.
    """
    u = _matrix(U, "U")
    v = _matrix(V, "V", device=u.device, dtype=u.dtype)
    if u.shape[0] != 9 or v.shape[0] != 9:
        raise ValueError("U and V must each have exactly 9 rows")
    if u.shape[1] == 0 or u.shape[1] != v.shape[1]:
        raise ValueError("U and V must have the same positive number of columns")
    z_rows, p_rows = [], []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if j != k:
                    for ell in range(3):
                        z_rows.append(u[3*i+j] * v[3*k+ell])
    for i in range(3):
        for ell in range(3):
            p0 = u[3*i] * v[ell]
            p1 = u[3*i+1] * v[3+ell]
            p2 = u[3*i+2] * v[6+ell]
            z_rows.extend((p0-p1, p0-p2))
            p_rows.append(p0)
    Z, P = torch.stack(z_rows), torch.stack(p_rows)
    if Z.shape[0] != 72 or P.shape[0] != 9:
        raise RuntimeError("Internal ER-22 Z/P construction produced an invalid shape")
    return Z, P


def smooth_completion_objective(
    Z: Any, P: Any, *, target_rank: int = 13, relative_ridge: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Differentiable tail-rank and full-kernel surjectivity surrogate.

    K_eps=eps*(Z_b.T Z_b+eps I)^(-1) approaches the kernel projector as
    eps->0. Joint column balancing makes metrics invariant under arbitrary
    nonzero shared per-term scalings of (Z,P). This is not an exact certificate.
    """
    z, p = _validate_pair(Z, P)
    z, p, norms = _balance_columns(z, p)
    if target_rank < 0 or target_rank >= z.shape[1]:
        raise ValueError("target_rank must be in [0, number_of_columns-1]")
    if relative_ridge <= 0:
        raise ValueError("relative_ridge must be positive")
    s = torch.linalg.svdvals(z)
    tiny = torch.finfo(z.dtype).tiny
    scale = s[0].square() if s.numel() else torch.ones((), dtype=z.dtype, device=z.device)
    scale = torch.where(scale > tiny, scale, torch.ones_like(scale))
    ridge = relative_ridge * scale
    eye = torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    kz = z.T @ z
    k = ridge * torch.linalg.solve(kz + ridge * eye, eye)
    k = (k + k.T) * 0.5
    g = p @ k @ p.T
    g = (g + g.T) * 0.5
    eig = torch.linalg.eigvalsh(g)
    avg = torch.trace(g) / p.shape[0]
    ratio = (eig[0] / avg.clamp_min(tiny)).clamp(0.0, 1.0)
    tail = s[target_rank:]
    tail_energy = tail.square().sum() / s.square().sum().clamp_min(tiny)
    return {
        "rank_tail_energy": tail_energy,
        "surjectivity_ratio": ratio,
        "surjectivity_loss": 1.0 - ratio,
        "combined_equal_weight_loss": tail_energy + 1.0 - ratio,
        "singular_values": s,
        "soft_nullspace_projector": k,
        "output_gram": g,
        "output_gram_eigenvalues": eig,
        "ridge": ridge,
        "joint_column_norms": norms,
    }


def factor_completion_objective(
    U: Any, V: Any, *, target_rank: int = 13, relative_ridge: float = 1e-6,
) -> Dict[str, Any]:
    """Connect trainable U,V factors directly to the differentiable ER-22 loss."""
    Z, P = build_ZP_torch(U, V)
    metrics = smooth_completion_objective(
        Z, P, target_rank=target_rank, relative_ridge=relative_ridge
    )
    return {"Z": Z, "P": P, **metrics}
