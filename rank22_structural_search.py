"""Structure-first real Rank-22 scout using NGMD's damped-LS backend.

This is an experimental search driver, not a proof system. It optimizes the
necessary-and-sufficient (for fixed U,V) third-factor completion geometry:
rank(Z)<=13 and P|ker(Z) surjective. Every returned completion is checked
against the complete 729-entry matrix-multiplication tensor numerically;
exact candidate verification must still use rank22_exact_benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch.func import jacrev
import torch.nn.functional as F

from neuro_geometric_engine import damped_least_squares
from rank22_exact_benchmark import laderman_23_factors, target_tensor
from rank22_nullspace_completion import (
    build_ZP_torch,
    full_nullspace_geometry,
    smooth_completion_objective,
)


def unpack_uv(parameters: torch.Tensor, rank: int = 22) -> Tuple[torch.Tensor, torch.Tensor]:
    expected = 18 * rank
    if parameters.numel() != expected:
        raise ValueError(f"Expected {expected} U/V parameters, got {parameters.numel()}")
    raw_u = parameters[:9 * rank].reshape(9, rank)
    raw_v = parameters[9 * rank:].reshape(9, rank)
    # Every nonzero CP term can be rescaled so ||u_s||=||v_s||=1; the remaining
    # scale is absorbed into w_s. This fixes two continuous gauges per term.
    u = F.normalize(raw_u, p=2, dim=0, eps=1e-12)
    v = F.normalize(raw_v, p=2, dim=0, eps=1e-12)
    return u, v


def pack_uv(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    if U.shape != (9, 22) or V.shape != (9, 22):
        raise ValueError("U and V must both have shape (9,22)")
    return torch.cat((U.reshape(-1), V.reshape(-1))).detach().clone()


def structural_residual(
    parameters: torch.Tensor,
    *,
    rank: int = 22,
    target_rank: int = 13,
    relative_ridge: float = 1e-4,
    min_surjectivity_ratio: float = 1e-3,
) -> torch.Tensor:
    """Residual vector for LM: normalized tail singular values + surjectivity barrier."""
    if rank != 22 or target_rank != 13:
        raise ValueError("This scout currently implements the 3x3 Rank-22 target (22,13)")
    if not (0.0 < min_surjectivity_ratio < 1.0):
        raise ValueError("min_surjectivity_ratio must lie strictly between 0 and 1")
    u, v = unpack_uv(parameters, rank=rank)
    z, p = build_ZP_torch(u, v)
    metrics = smooth_completion_objective(
        z, p, target_rank=target_rank, relative_ridge=relative_ridge
    )
    singular = metrics["singular_values"]
    tail = singular[target_rank:] / torch.linalg.vector_norm(singular).clamp_min(1e-30)
    mu = metrics["surjectivity_ratio"]
    # A one-sided barrier: do not reward worsening an already-surjective map.
    barrier = torch.sqrt(
        torch.relu(torch.as_tensor(min_surjectivity_ratio, dtype=mu.dtype, device=mu.device) - mu)
        / min_surjectivity_ratio + 1e-12
    )
    return torch.cat((tail, barrier.reshape(1)))


def make_initializations(
    *,
    random_seeds: Sequence[int],
    laderman_deletions: Sequence[int] = (),
    device: torch.device | str = "cpu",
) -> List[Tuple[str, torch.Tensor]]:
    """Create random starts and 22-term starts by deleting one Laderman term."""
    starts: List[Tuple[str, torch.Tensor]] = []
    for seed in random_seeds:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        u = torch.randn((9, 22), generator=generator, device=device, dtype=torch.float64)
        v = torch.randn((9, 22), generator=generator, device=device, dtype=torch.float64)
        starts.append((f"random_seed_{seed}", pack_uv(u, v)))

    if laderman_deletions:
        U23, V23, _ = laderman_23_factors()
        U23 = torch.tensor(U23, dtype=torch.float64, device=device)
        V23 = torch.tensor(V23, dtype=torch.float64, device=device)
        for deletion in laderman_deletions:
            if not 0 <= int(deletion) < 23:
                raise ValueError("Laderman deletion indices must be in 0..22")
            keep = [i for i in range(23) if i != int(deletion)]
            starts.append((f"laderman_drop_{deletion + 1}", pack_uv(U23[:, keep], V23[:, keep])))
    return starts


def _tensor_residual(U: torch.Tensor, V: torch.Tensor, W: torch.Tensor) -> Tuple[float, float]:
    target = torch.tensor(target_tensor(), dtype=U.dtype, device=U.device)
    reconstructed = torch.einsum("ar,br,cr->abc", U, V, W)
    difference = reconstructed - target
    return float(torch.linalg.vector_norm(difference).detach().cpu()), float(difference.abs().max().detach().cpu())


def complete_and_score(parameters: torch.Tensor, *, rtol: float = 1e-9) -> Dict[str, object]:
    """Try numerical full-kernel completion and score all 729 tensor entries."""
    u, v = unpack_uv(parameters)
    z, p = build_ZP_torch(u, v)
    geometry = full_nullspace_geometry(z, p, rtol=rtol, completion_rtol=rtol)
    report: Dict[str, object] = {
        "estimated_rank_Z": geometry["estimated_rank_Z"],
        "estimated_nullity_Z": geometry["estimated_nullity_Z"],
        "restricted_map_rank": geometry["restricted_map_rank"],
        "surjective": geometry["surjective"],
        "ZQ_residual": None,
        "PQ_minus_I_residual": None,
        "tensor_frobenius_residual": None,
        "tensor_max_abs_residual": None,
        "rank22_candidate_found": False,
    }
    if geometry["surjective"]:
        w = geometry["completion_W"].to(dtype=u.dtype, device=u.device)
        fro, maxerr = _tensor_residual(u, v, w)
        report.update({
            "ZQ_residual": float(geometry["ZQ_residual"].cpu()),
            "PQ_minus_I_residual": float(geometry["PQ_minus_I_residual"].cpu()),
            "tensor_frobenius_residual": fro,
            "tensor_max_abs_residual": maxerr,
            "numerical_completion_available": True,
        })
    else:
        report["numerical_completion_available"] = False
    # Floating-point search never certifies an exact real decomposition.
    return report


def optimize_start(
    label: str,
    initial: torch.Tensor,
    *,
    steps_per_stage: int = 5,
    damping: float = 1e-3,
    ridge_schedule: Sequence[float] = (1e-2, 1e-3, 1e-4),
    min_surjectivity_ratio: float = 1e-3,
) -> Dict[str, object]:
    """Run ridge continuation with NGMD's damped-LS step and backtracking."""
    if steps_per_stage < 0:
        raise ValueError("steps_per_stage must be nonnegative")
    if not ridge_schedule or any(float(r) <= 0 for r in ridge_schedule):
        raise ValueError("ridge_schedule must contain positive ridge values")
    x = initial.detach().clone()
    initial_residual = structural_residual(
        x, relative_ridge=float(ridge_schedule[0]),
        min_surjectivity_ratio=min_surjectivity_ratio,
    )
    initial_error = float(torch.linalg.vector_norm(initial_residual).detach().cpu())
    accepted = rejected = jacobian_calls = residual_calls = 0
    current_damping = float(damping)
    history = []

    for ridge in ridge_schedule:
        def residual_fn(q):
            return structural_residual(
                q, relative_ridge=float(ridge),
                min_surjectivity_ratio=min_surjectivity_ratio,
            )

        for _ in range(int(steps_per_stage)):
            r = residual_fn(x)
            residual_calls += 1
            err = float(torch.linalg.vector_norm(r).detach().cpu())
            if not math.isfinite(err):
                rejected += 1
                break
            J = jacrev(residual_fn)(x)
            jacobian_calls += 1
            direction = damped_least_squares(J, r, current_damping, method="svd")
            scale = 1.0
            took_step = False
            for _backtrack in range(9):
                proposal = x + scale * direction
                if torch.isfinite(proposal).all():
                    rp = residual_fn(proposal)
                    residual_calls += 1
                    new_err = float(torch.linalg.vector_norm(rp).detach().cpu())
                    if math.isfinite(new_err) and new_err < err:
                        x = proposal.detach()
                        accepted += 1
                        current_damping = max(1e-12, current_damping * 0.5)
                        took_step = True
                        history.append({"ridge": float(ridge), "error": new_err, "accepted": True})
                        break
                scale *= 0.5
            if not took_step:
                rejected += 1
                current_damping = min(1e4, current_damping * 10.0)
                history.append({"ridge": float(ridge), "error": err, "accepted": False})
                if current_damping >= 1e4:
                    break

    final_residual = structural_residual(
        x, relative_ridge=float(ridge_schedule[-1]),
        min_surjectivity_ratio=min_surjectivity_ratio,
    )
    structural_norm = float(torch.linalg.vector_norm(final_residual).detach().cpu())
    u, v = unpack_uv(x)
    z, p = build_ZP_torch(u, v)
    smooth = smooth_completion_objective(z, p, relative_ridge=float(ridge_schedule[-1]))
    completion = complete_and_score(x)
    return {
        "label": label,
        "initial_structural_residual_norm": initial_error,
        "structural_residual_norm": structural_norm,
        "structural_improvement_ratio": structural_norm / max(initial_error, 1e-30),
        "relative_tail_energy": float(smooth["rank_tail_energy"].detach().cpu()),
        "surjectivity_ratio": float(smooth["surjectivity_ratio"].detach().cpu()),
        "accepted_steps": accepted,
        "rejected_steps": rejected,
        "jacobian_evaluations": jacobian_calls,
        "residual_evaluations": residual_calls,
        "final_damping": current_damping,
        "history": history,
        "completion": completion,
        "U": u.detach().cpu().tolist(),
        "V": v.detach().cpu().tolist(),
    }


def run_search(
    *,
    random_seeds:šYÙWÜØÚY[VÌJKˆZ[—ÜÝ\š™XÝ]š]WÜ˜][Ï[Z[—ÜÝ\š™XÝ]™G66÷W