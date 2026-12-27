"""
neuro_geometric_engine.py (NGMD v4.0.1 foundation branch)

Backward-compatible real and complex CP tensor solvers.

The v4 foundation changes focus on:
- stable damped least-squares steps (SVD/QR, avoiding normal equations by default);
- explicit legacy/current navigator checkpoint compatibility;
- line-search acceptance and best-iterate preservation;
- safe, configurable coefficient bounds;
- a module-level NeuroGeometricEngine wrapper;
- optional diagnostics without changing legacy return values.

Numerical reconstruction is not a proof of minimum tensor rank. Use the
independent verification and problem-specific proof modules for certification.
"""
from __future__ import annotations

import math
import os
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.func import jacrev

# Numerical variables are explicitly float64/complex128. Do not mutate
# PyTorch's process-wide default dtype when importing this library.


class ContinuationNavigator(nn.Module):
    """Current NGMD policy: 8-feature state, two control outputs and a critic."""

    def __init__(self, state_dim: int = 8):
        super().__init__()
        self.state_dim = int(state_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.actor_mean = nn.Linear(64, 2)
        self.actor_logstd = nn.Parameter(torch.zeros(1, 2) - 0.5)
        self.critic = nn.Linear(64, 1)
        self.to(dtype=torch.float64)

    def forward(self, state: torch.Tensor):
        h = self.net(state)
        mean = self.actor_mean(h)
        return mean, self.actor_logstd.expand_as(mean), self.critic(h)


class _LegacyNotebookNavigator(nn.Module):
    """
    Adapter for the 34-input SmartContinuationNavigator trained in the
    original experiments_and_benchmarks.ipynb (30 padded coefficients + 4
    metadata features). This preserves compatibility with navigator_v1.pt.
    """

    def __init__(self, max_r: int = 30):
        super().__init__()
        self.max_r = int(max_r)
        self.net = nn.Sequential(
            nn.Linear(self.max_r + 4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )
        self.to(dtype=torch.float64)

    def forward(
        self,
        sigmas: torch.Tensor,
        log_err_val: float,
        step_frac: float,
        ghost_count: int,
        bound: float,
    ) -> torch.Tensor:
        padded = torch.zeros(self.max_r, dtype=sigmas.dtype, device=sigmas.device)
        count = min(self.max_r, int(sigmas.numel()))
        if count:
            padded[:count] = torch.abs(sigmas[:count].detach()) / max(abs(bound), 1e-12)
        min_value = float(torch.min(padded[:count]).item()) if count else 0.0
        meta = torch.tensor(
            [
                max(-1.0, min(1.0, float(log_err_val) / 15.0)),
                float(step_frac),
                min(1.0, float(ghost_count) / 10.0),
                min_value,
            ],
            dtype=sigmas.dtype,
            device=sigmas.device,
        )
        return torch.tanh(self.net(torch.cat((padded, meta))))


class _NeutralNavigator:
    """Deterministic fallback when no compatible learned checkpoint is present."""

    kind = "neutral"

    def action(
        self,
        sigmas: torch.Tensor,
        error: float,
        step: int,
        steps: int,
        ghost_count: int,
        bound: Optional[float],
    ) -> torch.Tensor:
        return torch.zeros(2, dtype=sigmas.dtype, device=sigmas.device)


def _extract_state_dict(payload: Any) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "state_dict" in payload and isinstance(payload["state_dict"], dict):
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError("Navigator checkpoint must be a state-dict or contain a 'state_dict'.")
    state = dict(payload)
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    if not all(torch.is_tensor(value) for value in state.values()):
        raise TypeError("Navigator state-dict contains non-tensor entries.")
    return state


def load_navigator(
    nav_path: Optional[str],
    device: torch.device,
    *,
    strict: bool = False,
):
    """
    Load either the original 34-feature notebook navigator or the current
    ContinuationNavigator. Incompatible/missing weights never silently load
    into a randomly initialised network.
    """
    if not nav_path:
        return _NeutralNavigator(), "neutral:no-path"
    if not os.path.isfile(nav_path):
        message = f"Navigator checkpoint not found at {nav_path!r}; using deterministic neutral controls."
        if strict:
            raise FileNotFoundError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return _NeutralNavigator(), "neutral:missing-checkpoint"

    try:
        payload = torch.load(nav_path, map_location=device, weights_only=True)
        state = _extract_state_dict(payload)
        first = state.get("net.0.weight")
        last = state.get("net.4.weight")

        if first is not None and tuple(first.shape) == (64, 34) and last is not None and tuple(last.shape) == (2, 64):
            model = _LegacyNotebookNavigator(max_r=30).to(device=device, dtype=torch.float64)
            model.load_state_dict(state, strict=True)
            model.eval()
            return model, "legacy-notebook-34"
        
        if first is not None and first.ndim == 2 and "actor_mean.weight" in state:
            state_dim = int(first.shape[1])
            model = ContinuationNavigator(state_dim=state_dim).to(device=device, dtype=torch.float64)
            model.load_state_dict(state, strict=True)
            model.eval()
            return model, f"continuation-policy-{state_dim}"

        raise ValueError(
            "Unrecognised navigator architecture. Expected the 34-input notebook "
            "policy or a compatible ContinuationNavigator state-dict."
        )
    except Exception as exc:
        message = f"Could not load navigator checkpoint {nav_path!r}: {exc}"
        if strict:
            raise RuntimeError(message) from exc
        warnings.warn(message + " Using deterministic neutral controls.", RuntimeWarning, stacklevel=2)
        return _NeutralNavigator(), "neutral:incompatible-checkpoint"


def _navigator_action(
    navigator,
    sigmas: torch.Tensor,
    error: float,
    step: int,
    steps: int,
    ghosts: Sequence[torch.Tensor],
    bound: Optional[float],
) -> torch.Tensor:
    """Return two bounded policy actions through one compatibility interface."""
    if isinstance(navigator, _NeutralNavigator):
        return navigator.action(sigmas, error, step, steps, len(ghosts), bound)

    safe_bound = float(bound) if bound is not None else 40.0
    if isinstance(navigator, _LegacyNotebookNavigator):
        with torch.no_grad():
            action = navigator(
                sigmas,
                math.log10(max(error, 1e-300)),
                step / max(steps, 1),
                len(ghosts),
                safe_bound,
            )
        return action.reshape(-1)[:2]

    if isinstance(navigator, ContinuationNavigator):
        abs_sigma = torch.abs(sigmas.detach())
        sigma_max = torch.max(abs_sigma).clamp_min(1e-12)
        normalized = abs_sigma / sigma_max
        features = torch.tensor(
            [
                math.log10(max(error, 1e-300)) / 16.0,
                step / max(steps, 1),
                float(torch.mean(normalized).item()),
                float(torch.min(normalized).item()),
                float(sigma_max.item()) / max(abs(safe_bound), 1e-12),
                len(ghosts) / 5.0,
                1.0 if error < 1e-2 else 0.0,
                1.0 if error < 1e-6 else 0.0,
            ],
            dtype=sigmas.dtype,
            device=sigmas.device,
        )
        if features.numel() != navigator.state_dim:
            if features.numel() > navigator.state_dim:
                features = features[: navigator.state_dim]
            else:
                features = torch.nn.functional.pad(features, (0, navigator.state_dim - features.numel()))
        with torch.no_grad():
            mean, _, _ = navigator(features.unsqueeze(0))
        return mean.reshape(-1)[:2]

    raise TypeError(f"Unsupported navigator type: {type(navigator).__name__}")


def _unit_normalize(X: torch.Tensor) -> torch.Tensor:
    """Unit-normalize rows; finite inputs are validated outside autodiff transforms."""
    nrm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-300)
    return X / nrm


def _damped_least_squares_from_svd(
    U: torch.Tensor,
    singular_values: torch.Tensor,
    Vh: torch.Tensor,
    residual: torch.Tensor,
    damping: float,
) -> torch.Tensor:
    """Apply a damped least-squares filter using an already-computed SVD."""
    filt = singular_values / (singular_values.square() + max(float(damping), 0.0)).clamp_min(1e-300)
    return -(Vh.mT @ (filt * (U.mT @ residual)))


def damped_least_squares(
    J: torch.Tensor,
    residual: torch.Tensor,
    damping: float,
    *,
    method: str = "svd",
) -> torch.Tensor:
    """
    Solve min_delta ||J delta + residual||^2 + damping ||delta||^2.

    SVD is the robust default. QR solves an augmented least-squares system and
    avoids explicitly forming J.T @ J. 'normal' remains available only as a
    comparison/compatibility option.
    """
    if J.ndim != 2 or residual.ndim != 1 or J.shape[0] != residual.numel():
        raise ValueError("Expected J with shape (m,n) and residual with shape (m,).")
    if not torch.isfinite(J).all() or not torch.isfinite(residual).all():
        raise FloatingPointError("Non-finite Jacobian or residual.")
    damping = max(float(damping), 0.0)
    method = method.lower()

    if method == "svd":
        U, singular_values, Vh = torch.linalg.svd(J, full_matrices=False)
        return _damped_least_squares_from_svd(U, singular_values, Vh, residual, damping)

    if method == "qr":
        n_vars = J.shape[1]
        eye = torch.eye(n_vars, dtype=J.dtype, device=J.device)
        augmented = torch.cat((J, math.sqrt(damping) * eye), dim=0)
        rhs = torch.cat((-residual, torch.zeros(n_vars, dtype=residual.dtype, device=residual.device)))
        return torch.linalg.lstsq(augmented, rhs).solution

    if method == "normal":
        n_vars = J.shape[1]
        eye = torch.eye(n_vars, dtype=J.dtype, device=J.device)
        return torch.linalg.solve(J.mT @ J + damping * eye, -(J.mT @ residual))

    raise ValueError("method must be one of: 'svd', 'qr', 'normal'.")


def _deflation_multiplier_and_grad(
    p: torch.Tensor,
    ghosts: Sequence[torch.Tensor],
    alpha: float = 0.5,
    eps: float = 1e-4,
) -> Tuple[float, torch.Tensor]:
    """
    Compute the legacy multiplicative repulsion and grad(log multiplier).

    This is the project's directional deflation heuristic; it is not claimed
    to be the exact Gauss-Newton step for a globally deflated residual map.
    """
    if not ghosts:
        return 1.0, torch.zeros_like(p)
    log_multiplier = torch.zeros((), dtype=p.dtype, device=p.device)
    grad_log = torch.zeros_like(p)
    for ghost in ghosts:
        diff = p - ghost
        dist2 = torch.sum(diff.square()) + eps
        factor = 1.0 + alpha / dist2
        log_multiplier = log_multiplier + torch.log(factor)
        grad_log = grad_log + (-2.0 * alpha * diff) / (dist2 * (dist2 + alpha))
    multiplier = float(torch.exp(log_multiplier.clamp(max=60.0)).item())
    return multiplier, grad_log


def _apply_ghost_repulsion(
    p: torch.Tensor,
    delta: torch.Tensor,
    ghosts: Sequence[torch.Tensor],
    *,
    alpha: float = 0.5,
    learning_rate: float = 0.85,
) -> torch.Tensor:
    """Apply the legacy directional repulsion to a precomputed GN direction."""
    if not ghosts:
        return learning_rate * delta

    _, grad_log = _deflation_multiplier_and_grad(p, ghosts, alpha=alpha)
    denom = 1.0 - float(torch.dot(grad_log, delta).item())
    if abs(denom) < 1e-3:
        denom = 1e-3 if denom >= 0 else -1e-3
    tau = max(-3.0, min(3.0, 1.0 / denom))
    return learning_rate * tau * delta


def deflated_gauss_newton_step(
    p: torch.Tensor,
    residual: torch.Tensor,
    J: torch.Tensor,
    damping: float,
    ghosts: Sequence[torch.Tensor],
    *,
    alpha: float = 0.5,
    learning_rate: float = 0.85,
    method: str = "svd",
) -> torch.Tensor:
    """Stable damped GN proposal with the legacy directional repulsion scaling."""
    delta = damped_least_squares(J, residual, damping, method=method)
    return _apply_ghost_repulsion(
        p, delta, ghosts, alpha=alpha, learning_rate=learning_rate
    )


# Backward-compatible private name used by earlier experiment notebooks.
def _true_deflated_step(p, d, J, damp, ghosts, alpha=0.5, lr=0.85):
    return deflated_gauss_newton_step(
        p, d, J, damp, ghosts, alpha=alpha, learning_rate=lr, method="svd"
    )


def unpack_real(
    p: torch.Tensor,
    rank: int,
    du: int,
    dv: int,
    dw: int,
    bound: Optional[float] = 40.0,
):
    nu, nv, nw = rank * du, rank * dv, rank * dw
    expected = nu + nv + nw + rank
    if p.numel() != expected:
        raise ValueError(f"Parameter vector has {p.numel()} entries; expected {expected}.")
    Ur = p[0:nu].reshape(rank, du)
    Vr = p[nu:nu + nv].reshape(rank, dv)
    Wr = p[nu + nv:nu + nv + nw].reshape(rank, dw)
    sr = p[nu + nv + nw:]
    weights = sr if bound is None else float(bound) * torch.tanh(sr)
    return _unit_normalize(Ur), _unit_normalize(Vr), _unit_normalize(Wr), weights


def _line_search(
    p: torch.Tensor,
    direction: torch.Tensor,
    residual_fn,
    current_error: float,
    *,
    max_backtracks: int = 8,
):
    """Backtrack until a finite, strictly improving point is found."""
    scale = 1.0
    for _ in range(max_backtracks + 1):
        candidate = p + scale * direction
        if torch.isfinite(candidate).all():
            candidate_residual = residual_fn(candidate)
            candidate_error = float(torch.linalg.vector_norm(candidate_residual).item())
            if math.isfinite(candidate_error) and candidate_error < current_error:
                return candidate, candidate_error, True
        scale *= 0.5
    return p, current_error, False


def initialize_real_parameters(
    T: torch.Tensor,
    rank: int,
    seed: int = 42,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Create a reproducible real-CP initial vector without changing global RNG state."""
    if not torch.is_tensor(T) or T.ndim != 3:
        raise ValueError("T must be a rank-3 tensor.")
    if int(rank) < 1:
        raise ValueError("rank must be positive.")
    if generator is None:
        generator = torch.Generator(device=T.device)
        generator.manual_seed(int(seed))
    du, dv, dw = T.shape
    p = torch.randn(
        int(rank) * (du + dv + dw + 1),
        dtype=torch.float64,
        device=T.device,
        generator=generator,
    ) * 0.7
    p[-int(rank):] = 0.0
    return p


def _should_restart_real_tensor(current_error: float, stall_count: int, restart_every: int) -> bool:
    """Restart only for a persistently large residual after repeated rejected steps."""
    patience = max(5, int(restart_every) // 2)
    return float(current_error) > 1e-3 and int(stall_count) >= patience


def solve_real_tensor(
    T: torch.Tensor,
    rank: int,
    bound: Optional[float] = 40.0,
    seed: int = 42,
    steps: int = 150,
    restart_every: int = 50,
    nav_path: Optional[str] = None,
    *,
    lm_method: str = "svd",
    strict_navigator: bool = False,
    return_diagnostics: bool = False,
    initial_parameters: Optional[torch.Tensor] = None,
    use_deflation: bool = True,
    use_restarts: bool = True,
):
    """
    Numerical CP decomposition of a real order-3 tensor.

    The default is deterministic neutral policy control. Pass nav_path to opt in
    to a learned checkpoint; its value should be established by matched-seed
    validation before use as a default.

    Backward-compatible default return: (final_error, (U, V, W, weights)).
    Set return_diagnostics=True to append a diagnostics dictionary.
    Set bound=None to use unconstrained real weights.
    """
    if not torch.is_tensor(T) or T.ndim != 3:
        raise ValueError("solve_real_tensor expects a rank-3 torch.Tensor.")
    if int(rank) < 1 or int(steps) < 1 or int(restart_every) < 1:
        raise ValueError("rank, steps and restart_every must be positive.")
    if bound is not None and float(bound) <= 0:
        raise ValueError("bound must be positive or None.")
    if T.is_complex():
        raise TypeError("solve_real_tensor requires a real-valued target tensor.")
    if not torch.isfinite(T).all():
        raise ValueError("T must contain only finite values.")

    T = T.to(dtype=torch.float64)
    device = T.device
    du, dv, dw = T.shape
    rank = int(rank)
    n_vars = rank * (du + dv + dw + 1)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    navigator, navigator_kind = load_navigator(nav_path, device, strict=strict_navigator)
    diagnostics = {
        "solver": "real-cp",
        "lm_method": lm_method,
        "navigator": navigator_kind,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "restarts": 0,
        "best_error": float("inf"),
        "coefficient_bound": bound,
        "coefficient_saturation_fraction": 0.0,
        "residual_evaluations": 0,
        "jacobian_evaluations": 0,
        "use_deflation": bool(use_deflation),
        "use_restarts": bool(use_restarts),
        "deflation_active_steps": 0,
        "ghost_count_peak": 0,
        "policy_trace": [],
        "restart_events": [],
    }

    effective_bound = float(bound) if bound is not None else None
    residual_evaluations = 0
    jacobian_evaluations = 0

    def res_fn(q):
        nonlocal residual_evaluations
        residual_evaluations += 1
        U, V, W, weights = unpack_real(q, rank, du, dv, dw, effective_bound)
        return (torch.einsum("r,ri,rj,rk->ijk", weights, U, V, W) - T).reshape(-1)

    jac_fn = jacrev(res_fn)
    if initial_parameters is None:
        p = initialize_real_parameters(T, rank, seed, generator=generator)
    else:
        if not torch.is_tensor(initial_parameters) or initial_parameters.numel() != n_vars:
            raise ValueError(f"initial_parameters must contain exactly {n_vars} values.")
        p = initial_parameters.to(dtype=T.dtype, device=device).reshape(-1).detach().clone()
        if not torch.isfinite(p).all():
            raise ValueError("initial_parameters must contain only finite values.")
    ghosts = []
    best_error = float("inf")
    best_p = p.detach().clone()
    stall_count = 0

    for step in range(1, int(steps) + 1):
        residual = res_fn(p)
        error = float(torch.linalg.vector_norm(residual).item())
        if not math.isfinite(error):
            diagnostics["rejected_steps"] += 1
            break
        if error < best_error:
            best_error, best_p = error, p.detach().clone()
        if error < 1e-14:
            break

        diagnostics["ghost_count_peak"] = max(
            int(diagnostics["ghost_count_peak"]), len(ghosts)
        )
        if use_deflation and ghosts:
            diagnostics["deflation_active_steps"] += 1

        # The policy state is built from the actual Jacobian spectrum, not the
        # CP component weights. Reuse the SVD factors for the LM step when SVD
        # is the selected backend so the spectral features do not require a
        # second decomposition.
        J = jac_fn(p)
        jacobian_evaluations += 1
        if str(lm_method).lower() == "svd":
            svd_u, singular_values, svd_vh = torch.linalg.svd(J, full_matrices=False)
        else:
            svd_u = svd_vh = None
            singular_values = torch.linalg.svdvals(J)

        action = _navigator_action(
            navigator, singular_values, error, step, steps, ghosts, effective_bound
        )
        d_shift = float(torch.tanh(action[0]).item())
        a_shift = float(torch.tanh(action[1]).item())

        base_damp = 1e-8 if error < 1e-2 else 1e-3
        damping = max(1e-12, min(1e-1, base_damp * (10.0 ** (0.5 * d_shift))))
        alpha = max(0.05, min(2.0, 0.5 * (1.0 + 0.5 * a_shift)))
        diagnostics["policy_trace"].append({
            "step": int(step),
            "error": float(error),
            "jacobian_sigma_min": float(torch.min(singular_values).item()),
            "jacobian_sigma_max": float(torch.max(singular_values).item()),
            "damping_action": float(action[0].item()),
            "deflation_action": float(action[1].item()),
            "damping": float(damping),
            "alpha": float(alpha),
            "ghost_count": int(len(ghosts)),
        })

        if svd_u is not None:
            base_direction = _damped_least_squares_from_svd(
                svd_u, singular_values, svd_vh, residual, damping
            )
            if use_deflation:
                direction = _apply_ghost_repulsion(
                    p, base_direction, ghosts, alpha=alpha, learning_rate=0.85
                )
            else:
                direction = 0.85 * base_direction
        elif use_deflation:
            direction = deflated_gauss_newton_step(
                p, residual, J, damping, ghosts, alpha=alpha,
                learning_rate=0.85, method=lm_method
            )
        else:
            direction = 0.85 * damped_least_squares(J, residual, damping, method=lm_method)
        candidate, candidate_error, accepted = _line_search(p, direction, res_fn, error)
        if accepted:
            p = candidate
            diagnostics["accepted_steps"] += 1
            stall_count = 0
            if candidate_error < best_error:
                best_error, best_p = candidate_error, p.detach().clone()
        else:
            diagnostics["rejected_steps"] += 1
            stall_count += 1

        if use_restarts and step % int(restart_every) == 0 and step < int(steps):
            current_error = float(torch.linalg.vector_norm(res_fn(p)).item())
            # A large residual alone is not evidence of stagnation: a solver
            # may still be making healthy progress. Restart only after repeated
            # rejected line-search steps while the residual remains material.
            if _should_restart_real_tensor(current_error, stall_count, restart_every):
                if use_deflation:
                    ghosts.append(p.detach().clone())
                diagnostics["restart_events"].append({
                    "step": int(step),
                    "error": float(current_error),
                    "stall_count": int(stall_count),
                    "ghost_added": bool(use_deflation),
                })
                p = initialize_real_parameters(T, rank, generator=generator)
                diagnostics["restarts"] += 1
                stall_count = 0

    # Polish the best iterate with damped least squares and backtracking.
    p = best_p.clone()
    polish_damping = 1e-13
    for _ in range(30):
        residual = res_fn(p)
        error = float(torch.linalg.vector_norm(residual).item())
        if error < 1e-15:
            break
        J = jac_fn(p)
        jacobian_evaluations += 1
        direction = damped_least_squares(J, residual, polish_damping, method=lm_method)
        candidate, candidate_error, accepted = _line_search(p, direction, res_fn, error, max_backtracks=10)
        if not accepted:
            polish_damping = min(1e-4, max(1e-12, polish_damping * 10.0))
            if polish_damping >= 1e-4:
                break
            continue
        p = candidate
        if candidate_error < best_error:
            best_error, best_p = candidate_error, p.detach().clone()
        polish_damping = max(1e-15, polish_damping * 0.3)

    p = best_p
    final_residual = res_fn(p)
    final_error = float(torch.linalg.vector_norm(final_residual).item())
    U, V, W, weights = unpack_real(p, rank, du, dv, dw, effective_bound)
    if bound is not None:
        raw_weights = p[-rank:]
        diagnostics["coefficient_saturation_fraction"] = float(
            (torch.abs(raw_weights) > 3.0).to(torch.float64).mean().item()
        )
    diagnostics["best_error"] = final_error
    diagnostics["residual_evaluations"] = residual_evaluations
    diagnostics["jacobian_evaluations"] = jacobian_evaluations
    diagnostics["residual_rms"] = float(torch.sqrt(torch.mean(final_residual.square())).item())
    diagnostics["finite"] = bool(torch.isfinite(final_residual).all().item())

    result = (final_error, (U, V, W, weights))
    return result + (diagnostics,) if return_diagnostics else result


def solve_complex_tensor(
    T_c: torch.Tensor,
    rank: int,
    bound: Optional[float] = 15.0,
    trials: int = 12,
    steps: int = 75,
    *,
    lm_method: str = "svd",
    return_diagnostics: bool = False,
):
    """
    Numerical complex CP decomposition for tensors of order 1..26.

    Uses real-valued optimisation variables for complex factors and weights.
    Backward-compatible default return: (error, (factors, weights)).
    Set bound=None for unconstrained complex weights.
    """
    if not torch.is_tensor(T_c) or T_c.ndim < 1 or T_c.ndim > 26:
        raise ValueError("T_c must be a torch.Tensor of order between 1 and 26.")
    if not T_c.is_complex():
        raise TypeError("solve_complex_tensor requires a complex-valued target.")
    if not torch.isfinite(T_c).all():
        raise ValueError("T_c must contain only finite values.")
    if int(rank) < 1 or int(trials) < 1 or int(steps) < 1:
        raise ValueError("rank, trials and steps must be positive.")
    if bound is not None and float(bound) <= 0:
        raise ValueError("bound must be positive or None.")

    T_c = T_c.to(dtype=torch.complex128)
    device = T_c.device
    dims = tuple(int(d) for d in T_c.shape)
    order = len(dims)
    rank = int(rank)
    letters = "abcdefghijklmnopqrstuvwxyz"
    subscripts = [letters[k] for k in range(order)]
    einsum_in = ",".join(["R"] + ["R" + s for s in subscripts])
    einsum_out = "".join(subscripts)
    einsum_spec = f"{einsum_in}->{einsum_out}"

    offsets = []
    cursor = 0
    for dimension in dims:
        offsets.append((cursor, cursor + rank * dimension, cursor + 2 * rank * dimension))
        cursor += 2 * rank * dimension
    weight_offset = cursor
    n_vars = cursor + 2 * rank
    effective_bound = float(bound) if bound is not None else None

    def unpack_complex(parameters):
        factors = []
        for axis, dimension in enumerate(dims):
            start, real_end, imag_end = offsets[axis]
            factor = torch.complex(
                parameters[start:real_end].reshape(rank, dimension),
                parameters[real_end:imag_end].reshape(rank, dimension),
            )
            factors.append(_unit_normalize(factor))
        weights_complex = torch.complex(
            parameters[weight_offset:weight_offset + rank],
            parameters[weight_offset + rank:weight_offset + 2 * rank],
        )
        if effective_bound is None:
            weights = weights_complex
        else:
            magnitude = torch.abs(weights_complex)
            safe_magnitude = magnitude.clamp_min(1e-300)
            scale = effective_bound * torch.tanh(magnitude / effective_bound) / safe_magnitude
            scale = torch.where(magnitude > 0, scale, torch.ones_like(scale))
            weights = weights_complex * scale
        return factors, weights

    residual_evaluations = 0
    jacobian_evaluations = 0

    def residual_fn(parameters):
        nonlocal residual_evaluations
        residual_evaluations += 1
        factors, weights = unpack_complex(parameters)
        difference = (torch.einsum(einsum_spec, weights, *factors) - T_c).reshape(-1)
        return torch.cat((difference.real, difference.imag))

    jac_fn = jacrev(residual_fn)
    # Use a local generator so solving a tensor does not perturb caller RNG state.
    generator = torch.Generator(device=device)
    diagnostics = {
        "solver": "complex-cp",
        "lm_method": lm_method,
        "trials": int(trials),
        "accepted_steps": 0,
        "rejected_steps": 0,
        "best_error": float("inf"),
        "coefficient_bound": bound,
        "residual_evaluations": 0,
        "jacobian_evaluations": 0,
    }
    ghosts = []
    best_error = float("inf")
    best_parameters = None

    for trial in range(1, int(trials) + 1):
        generator.manual_seed(trial * 751 + rank * 37)
        parameters = torch.randn(
            n_vars, dtype=torch.float64, device=device, generator=generator
        ) * 0.75

        for _ in range(int(steps)):
            residual = residual_fn(parameters)
            error = float(torch.linalg.vector_norm(residual).item())
            if not math.isfinite(error):
                diagnostics["rejected_steps"] += 1
                break
            if error < best_error:
                best_error = error
                best_parameters = parameters.detach().clone()
            if error < 1e-14:
                break
            J = jac_fn(parameters)
            jacobian_evaluations += 1
            damping = max(1e-10, min(1e-1, error * 0.04))
            direction = deflated_gauss_newton_step(
                parameters, residual, J, damping, ghosts, alpha=0.5,
                learning_rate=0.85, method=lm_method
            )
            candidate, candidate_error, accepted = _line_search(
                parameters, direction, residual_fn, error
            )
            if accepted:
                parameters = candidate
                diagnostics["accepted_steps"] += 1
                if candidate_error < best_error:
                    best_error = candidate_error
                    best_parameters = parameters.detach().clone()
            else:
                diagnostics["rejected_steps"] += 1

        # Trial-level polishing, retaining the best point rather than the last point.
        if best_parameters is not None:
            parameters = best_parameters.clone()
            for _ in range(20):
                residual = residual_fn(parameters)
                error = float(torch.linalg.vector_norm(residual).item())
                if error < 1e-15:
                    break
                J = jac_fn(parameters)
                jacobian_evaluations += 1
                direction = damped_least_squares(J, residual, 1e-13, method=lm_method)
                candidate, candidate_error, accepted = _line_search(
                    parameters, direction, residual_fn, error, max_backtracks=10
                )
                if not accepted:
                    break
                parameters = candidate
                if candidate_error < best_error:
                    best_error = candidate_error
                    best_parameters = parameters.detach().clone()

        if best_parameters is not None:
            ghosts.append(best_parameters.detach().clone())
        if best_error < 1e-14:
            break

    if best_parameters is None:
        raise RuntimeError("Complex solver did not produce a finite candidate.")

    final_residual = residual_fn(best_parameters)
    final_error = float(torch.linalg.vector_norm(final_residual).item())
    factors, weights = unpack_complex(best_parameters)
    diagnostics["best_error"] = final_error
    diagnostics["residual_evaluations"] = residual_evaluations
    diagnostics["jacobian_evaluations"] = jacobian_evaluations
    diagnostics["residual_rms"] = float(torch.sqrt(torch.mean(final_residual.square())).item())
    diagnostics["finite"] = bool(torch.isfinite(final_residual).all().item())

    result = (final_error, (factors, weights))
    return result + (diagnostics,) if return_diagnostics else result


class NeuroGeometricEngine:
    """Public object-oriented wrapper. Defined at module scope and importable."""

    def __init__(
        self,
        navigator_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        *,
        lm_method: str = "svd",
        strict_navigator: bool = False,
    ):
        self.navigator_path = navigator_path
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.lm_method = lm_method
        self.strict_navigator = bool(strict_navigator)

    def solve_real_tensor(
        self, T, rank, bound=40.0, seed=42, steps=150, restart_every=50, tol=1e-12,
        *, return_diagnostics=False, initial_parameters=None,
        use_deflation=True, use_restarts=True,
    ):
        result = solve_real_tensor(
            T.to(self.device),
            rank=rank,
            bound=bound,
            seed=seed,
            steps=steps,
            restart_every=restart_every,
            nav_path=self.navigator_path,
            lm_method=self.lm_method,
            strict_navigator=self.strict_navigator,
            return_diagnostics=return_diagnostics,
            initial_parameters=initial_parameters,
            use_deflation=use_deflation,
            use_restarts=use_restarts,
        )
        if return_diagnostics:
            error, solution, diagnostics = result
            return error < tol, error, solution, diagnostics
        error, solution = result
        return error < tol, error, solution

    def solve_complex_tensor(
        self, T_c, rank, bound=15.0, trials=12, steps=75, tol=1e-12,
        *, return_diagnostics=False,
    ):
        result = solve_complex_tensor(
            T_c.to(self.device),
            rank=rank,
            bound=bound,
            trials=trials,
            steps=steps,
            lm_method=self.lm_method,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            error, solution, diagnostics = result
            return error < tol, error, solution, diagnostics
        error, solution = result
        return error < tol, error, solution


__all__ = [
    "ContinuationNavigator",
    "NeuroGeometricEngine",
    "damped_least_squares",
    "deflated_gauss_newton_step",
    "load_navigator",
    "initialize_real_parameters",
    "solve_complex_tensor",
    "solve_real_tensor",
    "unpack_real",
]
