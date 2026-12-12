import numpy as np
import torch
import torch.nn as nn
from torch.func import jacrev

torch.set_default_dtype(torch.float64)

class SmartContinuationNavigator(nn.Module):
    def __init__(self, max_r=30):
        super().__init__()
        self.max_r = max_r
        self.net = nn.Sequential(
            nn.Linear(max_r + 4, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sigmas, log_err_val, step_frac, ghost_count, bound):
        device = sigmas.device
        s_pad = torch.zeros(self.max_r, device=device)
        n = min(self.max_r, sigmas.shape[0])
        s_pad[:n] = torch.abs(sigmas[:n].detach()) / bound
        meta = torch.tensor([
            max(-1.0, min(1.0, log_err_val / 15.0)), step_frac,
            min(1.0, ghost_count / 10.0), torch.min(s_pad[:n]).item(),
        ], device=device)
        return torch.tanh(self.net(torch.cat([s_pad, meta])))

class NeuroGeometricEngine:
    def __init__(self, navigator_path=None, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.navigator = SmartContinuationNavigator().to(self.device)
        if navigator_path is not None:
            self.navigator.load_state_dict(torch.load(navigator_path, map_location=self.device))
        self.navigator.eval()

    @staticmethod
    def unpack_real(p, rank, dim_u, dim_v, dim_w, bound=40.0):
        nu, nv, nw = rank * dim_u, rank * dim_v, rank * dim_w
        Ur, Vr, Wr, sr = p[0:nu].reshape(rank, dim_u), p[nu:nu+nv].reshape(rank, dim_v), p[nu+nv:nu+nv+nw].reshape(rank, dim_w), p[nu+nv+nw:]
        U = Ur / (torch.norm(Ur, dim=1, keepdim=True) + 1e-12)
        V = Vr / (torch.norm(Vr, dim=1, keepdim=True) + 1e-12)
        W = Wr / (torch.norm(Wr, dim=1, keepdim=True) + 1e-12)
        return U, V, W, bound * torch.tanh(sr)

    def solve_real_tensor(self, T_target, rank, bound=40.0, seed=42, steps=150, restart_every=50):
        d_u, d_v, d_w = T_target.shape
        n_vars = rank * (d_u + d_v + d_w + 1)
        def res_fn(p):
            U, V, W, sig = self.unpack_real(p, rank, d_u, d_v, d_w, bound)
            return (torch.einsum("r,ri,rj,rk->ijk", sig, U, V, W) - T_target).reshape(-1)
        jac_fn = jacrev(res_fn)
        torch.manual_seed(seed)
        p = torch.randn(n_vars, device=self.device) * 0.7; p[-rank:] = 0.0
        ghosts = []
        for step in range(1, steps + 1):
            d = res_fn(p); err = torch.norm(d).item()
            if err < 1e-14: break
            _, _, _, sig = self.unpack_real(p, rank, d_u, d_v, d_w, bound)
            with torch.no_grad():
                act = self.navigator(sig, np.log10(err + 1e-16), step / steps, len(ghosts), bound)
            damp = (1e-8 if err < 1e-2 else 1e-3) * (10.0 ** torch.clamp(act[0], -1.5, 1.5).item())
            defl_a = 0.5 * (1.0 + torch.clamp(act[1], -1.0, 1.0).item())
            defl = 1.0
            for g in ghosts: defl = defl * (1.0 + defl_a / (torch.sum((p - g)**2) + 1e-4))
            J = jac_fn(p)
            p = p - 0.85 * torch.linalg.solve(J.T @ J + damp * torch.eye(n_vars, device=self.device), J.T @ (d * defl))
            if step % restart_every == 0 and torch.norm(res_fn(p)).item() > 1e-3:
                ghosts.append(p.detach().clone())
                p = torch.randn(n_vars, device=self.device) * 0.7; p[-rank:] = 0.0
        for _ in range(25):
            d = res_fn(p)
            if torch.norm(d).item() < 1e-15: break
            J = jac_fn(p)
            p = p - torch.linalg.solve(J.T @ J + 1e-13 * torch.eye(n_vars, device=self.device), J.T @ d)
        final_err = torch.norm(res_fn(p)).item()
        U, V, W, sig = self.unpack_real(p, rank, d_u, d_v, d_w, bound)
        return final_err < 1e-12, final_err, (U, V, W, sig)
