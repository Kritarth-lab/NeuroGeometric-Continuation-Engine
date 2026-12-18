"""
neuro_geometric_engine.py (v3.0.0)
Singularity-Deflated Riemannian Continuation Solver for Exact Tensor Decomposition (R & C).
Author: Kritarth (DOI: 10.5281/zenodo.25133169)
"""
import os
import torch
import torch.nn as nn
from torch.func import jacrev

torch.set_default_dtype(torch.float64)


class ContinuationNavigator(nn.Module):
    """Policy-gradient controller modulating Levenberg-Marquardt damping and deflation repulsion."""
    def __init__(self, state_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.actor_mean = nn.Linear(64, 2)
        self.actor_logstd = nn.Parameter(torch.zeros(1, 2) - 0.5)
        self.critic = nn.Linear(64, 1)

    def forward(self, state):
        h = self.net(state)
        return self.actor_mean(h), self.actor_logstd.expand_as(self.actor_mean(h)), self.critic(h)


def _unit_normalize(X):
    """Exact unit-norm projection without +1e-12 offset drift."""
    nrm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-300)
    return X / nrm


def _deflation_multiplier_and_grad(p, ghosts, alpha=0.5, eps=1e-4):
    """Computes m(p) = prod_j (1 + alpha / (||p - g_j||^2 + eps)) and grad(ln m(p))."""
    if not ghosts:
        return 1.0, torch.zeros_like(p)
    m_val = torch.tensor(1.0, dtype=p.dtype, device=p.device)
    grad_ln_m = torch.zeros_like(p)
    for g in ghosts:
        diff = p - g
        dist2 = torch.sum(diff * diff) + eps
        factor = 1.0 + alpha / dist2
        m_val = m_val * factor
        grad_ln_m = grad_ln_m + (-2.0 * alpha * diff) / (dist2 * (dist2 + alpha))
    return float(m_val.item()), grad_ln_m


def _true_deflated_step(p, d, J, damp, ghosts, alpha=0.5, lr=0.85):
    """True deflated Gauss-Newton step with repulsive scaling near trapped points."""
    n_vars = p.shape[0]
    eye = torch.eye(n_vars, dtype=p.dtype, device=p.device)
    delta_N = -torch.linalg.solve(J.T @ J + damp * eye, J.T @ d)
    if not ghosts:
        return lr * delta_N
    _, grad_ln_m = _deflation_multiplier_and_grad(p, ghosts, alpha=alpha)
    denom = 1.0 - float(torch.dot(grad_ln_m, delta_N).item())
    if abs(denom) < 1e-3:
        denom = 1e-3 if denom >= 0 else -1e-3
    tau = max(-3.0, min(3.0, 1.0 / denom))
    return lr * tau * delta_N


def unpack_real(p, rank, du, dv, dw, bound=40.0):
    nu, nv, nw = rank * du, rank * dv, rank * dw
    Ur = p[0:nu].reshape(rank, du)
    Vr = p[nu:nu + nv].reshape(rank, dv)
    Wr = p[nu + nv:nu + nv + nw].reshape(rank, dw)
    sr = p[nu + nv + nw:]
    return _unit_normalize(Ur), _unit_normalize(Vr), _unit_normalize(Wr), bound * torch.tanh(sr)


def solve_real_tensor(T, rank, bound=40.0, seed=42, steps=150, restart_every=50, nav_path="navigator_v1.pt"):
    """Solves exact order-3 real tensor decomposition over S^{d-1} x (-bound, bound)."""
    device = T.device
    du, dv, dw = T.shape
    n_vars = rank * (du + dv + dw + 1)
    torch.manual_seed(seed)

    nav = ContinuationNavigator().to(device)
    if nav_path and os.path.exists(nav_path):
        nav.load_state_dict(torch.load(nav_path, map_location=device, weights_only=True))
    nav.eval()

    def res_fn(q):
        U, V, W, s = unpack_real(q, rank, du, dv, dw, bound)
        return (torch.einsum("r,ri,rj,rk->ijk", s, U, V, W) - T).reshape(-1)

    jac_fn = jacrev(res_fn)
    p = torch.randn(n_vars, device=device) * 0.7
    p[-rank:] = 0.0
    ghosts = []
    best_err, best_p = float("inf"), p.clone()

    for step in range(1, steps + 1):
        d = res_fn(p)
        err = float(torch.norm(d).item())
        if err < best_err:
            best_err, best_p = err, p.detach().clone()
        if err < 1e-14:
            break

        _, _, _, s_cur = unpack_real(p, rank, du, dv, dw, bound)
        s_abs = torch.abs(s_cur)
        s_max = torch.max(s_abs).clamp_min(1e-12)
        s_norm = s_abs / s_max
        state = torch.tensor([
            float(torch.log10(torch.tensor(err + 1e-16)).item()) / 16.0,
            step / float(steps),
            float(torch.mean(s_norm).item()),
            float(torch.min(s_norm).item()),
            float(s_max.item()) / bound,
            len(ghosts) / 5.0,
            1.0 if err < 1e-2 else 0.0,
            1.0 if err < 1e-6 else 0.0,
        ], device=device)

        with torch.no_grad():
            act, _, _ = nav(state.unsqueeze(0))
            d_shift, a_shift = float(act[0, 0].item()), float(act[0, 1].item())

        base_damp = 1e-8 if err < 1e-2 else 1e-3
        damp = max(1e-11, min(1e-1, base_damp * (10.0 ** (0.5 * torch.tanh(torch.tensor(d_shift)).item()))))
        alpha = max(0.05, min(2.0, 0.5 * (1.0 + 0.5 * torch.tanh(torch.tensor(a_shift)).item())))

        J = jac_fn(p)
        p = p + _true_deflated_step(p, d, J, damp, ghosts, alpha=alpha, lr=0.85)

        if step % restart_every == 0 and step < steps and float(torch.norm(res_fn(p)).item()) > 1e-3:
            ghosts.append(p.detach().clone())
            p = torch.randn(n_vars, device=device) * 0.7
            p[-rank:] = 0.0

    e_end = float(torch.norm(res_fn(p)).item())
    if e_end < best_err:
        best_err, best_p = e_end, p.detach().clone()
    p = best_p.clone()

    eye = torch.eye(n_vars, device=device)
    for _ in range(25):
        d = res_fn(p)
        if float(torch.norm(d).item()) < 1e-15:
            break
        J = jac_fn(p)
        p = p - torch.linalg.solve(J.T @ J + 1e-13 * eye, J.T @ d)

    final_err = float(torch.norm(res_fn(p)).item())
    return final_err, unpack_real(p, rank, du, dv, dw, bound)


def solve_complex_tensor(T_c, rank, bound=15.0, trials=12, steps=75):
    """Complex-projective Riemannian solver (complex128) for arbitrary order-K complex tensors."""
    device = T_c.device
    dims = T_c.shape
    order = len(dims)
    sub_in = ",".join([f"r{chr(97 + k)}" for k in range(order)])
    sub_out = "".join([chr(97 + k) for k in range(order)])
    ein_str = f"r,{sub_in}->{sub_out}"

    offsets = []
    cur = 0
    for d_k in dims:
        offsets.append((cur, cur + rank * d_k, cur + 2 * rank * d_k))
        cur += 2 * rank * d_k
    s_off = cur
    n_vars = cur + 2 * rank

    def unpack_c(p_r):
        facs = []
        for k, d_k in enumerate(dims):
            o0, o1, o2 = offsets[k]
            fk = torch.complex(p_r[o0:o1].reshape(rank, d_k), p_r[o1:o2].reshape(rank, d_k))
            facs.append(_unit_normalize(fk))
        sr = torch.complex(p_r[s_off:s_off + rank], p_r[s_off + rank:])
        mag = torch.abs(sr).clamp_min(1e-300)
        s = sr * (bound * torch.tanh(mag / bound) / mag)
        return facs, s

    def res_c(p_r):
        facs, s = unpack_c(p_r)
        diff = (torch.einsum(ein_str, s, *facs) - T_c).reshape(-1)
        return torch.cat((diff.real, diff.imag))

    jac_c = jacrev(res_c)
    eye = torch.eye(n_vars, device=device)
    ghosts = []
    best_err, best_sol = float("inf"), None

    for tr in range(1, trials + 1):
        torch.manual_seed(tr * 751 + rank * 37)
        p = torch.randn(n_vars, device=device) * 0.75
        for _ in range(steps):
            d = res_c(p)
            err = float(torch.norm(d).item())
            if err < 1e-14:
                break
            J = jac_c(p)
            damp = max(1e-9, min(1e-1, err * 0.04))
            p = p + _true_deflated_step(p, d, J, damp, ghosts, alpha=0.5, lr=0.85)

        for _ in range(25):
            d = res_c(p)
            if float(torch.norm(d).item()) < 1e-15:
                break
            J = jac_c(p)
            p = p - torch.linalg.solve(J.T @ J + 1e-13 * eye, J.T @ d)

        err = float(torch.norm(res_c(p)).item())
        if err < best_err:
            best_err, best_sol = err, unpack_c(p)
        ghosts.append(p.detach().clone())
        if best_err < 1e-14:
            break

    return best_err, best_sol
    class NeuroGeometricEngine:
    """Object-oriented wrapper matching run_benchmarks.py API."""
    def __init__(self, navigator_path="navigator_v1.pt", device=None):
        self.navigator_path = navigator_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def solve_real_tensor(self, T, rank, bound=40.0, seed=42, steps=150, restart_every=50, tol=1e-12):
        err, sol = solve_real_tensor(
            T.to(self.device),
            rank=rank,
            bound=bound,
            seed=seed,
            steps=steps,
            restart_every=restart_every,
            nav_path=self.navigator_path,
        )
        return (err < tol), err, sol

    def solve_complex_tensor(self, T_c, rank, bound=15.0, trials=12, steps=75, tol=1e-12):
        err, sol = solve_complex_tensor(
            T_c.to(self.device),
            rank=rank,
            bound=bound,
            trials=trials,
            steps=steps,
        )
        return (err < tol), err, sol
class NeuroGeometricEngine:
    """Wrapper class required by run_benchmarks.py."""
    def __init__(self, navigator_path="navigator_v1.pt", device=None):
        self.navigator_path = navigator_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def solve_real_tensor(self, T, rank, bound=40.0, seed=42, steps=150, restart_every=50):
        err, sol = solve_real_tensor(
            T.to(self.device), rank=rank, bound=bound, seed=seed,
            steps=steps, restart_every=restart_every, nav_path=self.navigator_path
        )
        return (err < 1e-12), err, sol

    def solve_complex_tensor(self, T_c, rank, bound=15.0, trials=12, steps=75):
        err, sol = solve_complex_tensor(
            T_c.to(self.device), rank=rank, bound=bound, trials=trials, steps=steps
        )
        return (err < 1e-12), err, sol
        
