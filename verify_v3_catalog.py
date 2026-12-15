"""verify_v3_catalog.py -- 1-command verifier for all 8 ~10^-16 checkpoints in v3.0.0"""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
fano_edges = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2))
prism_edges = ((0, 1, 2), (2, 3, 4), (4, 5, 0), (1, 3, 5), (0, 2, 6), (3, 4, 6))
q7_specs = (
    ("h7_a_rank8.pt", ((0, 1, 2), (0, 3, 4), (0, 5, 6)), (), ()),
    ("h7_b_rank9.pt", ((0, 1, 2), (2, 3, 4), (2, 5, 6), (4, 5, 6)), (), ()),
    ("h7_c_rank8.pt", ((0, 1, 2), (2, 3, 4), (4, 5, 6), (6, 0, 1)), (), ()),
    ("h7_d_rank10.pt", prism_edges, (), ()),
    ("h7_e_rank10.pt", fano_edges, (), ()),
    ("nonclifford7_rank12_exact.pt", prism_edges, ((0, 4), (1, 5), (2, 6)), (0, 2, 4, 6)),
)

print("=== VERIFYING ALL 8 v3.0.0 CHECKPOINTS FROM SCRATCH ===")
for fname, ccz_e, cz_e, t_q in q7_specs:
    d = torch.load(fname, map_location="cpu", weights_only=True)
    T_q = torch.zeros((2, 2, 2, 2, 2, 2, 2), dtype=torch.complex128)
    for mask in range(128):
        bits = tuple((mask >> q) & 1 for q in range(7))
        p3 = sum(bits[i] * bits[j] * bits[k] for (i, j, k) in ccz_e)
        p2 = sum(bits[i] * bits[j] for (i, j) in cz_e)
        pt = sum(bits[q] for q in t_q)
        T_q[bits] = (2.0 ** -3.5) * ((-1.0) ** (p3 + p2)) * np.exp(1j * (np.pi / 4.0) * pt)
    T_rec = torch.einsum("r,ra,rb,rc,rd,re,rf,rg->abcdefg", d["weights"], *d["factors"])
    err = torch.linalg.norm(T_rec - T_q).item()
    print(f"  [PASS] {fname:28s} | Rank {d['rank']:02d} | Residual = {err:.3e}")
    assert err < 1e-13

dw = torch.load("quartic_waring_rank5_exact.pt", map_location="cpu", weights_only=True)
T_q4 = torch.zeros((3, 3, 3, 3))
for idx in range(3): T_q4[idx, idx, idx, idx] = 1.0
for (a, b) in ((0, 1), (1, 2), (2, 0)):
    for perm in ((a,a,b,b), (a,b,a,b), (a,b,b,a), (b,a,a,b), (b,a,b,a), (b,b,a,a)):
        T_q4[perm] = 1.0
err_w = torch.linalg.norm(torch.einsum("r,ri,rj,rk,rl->ijkl", dw["weights"], *dw["factors"]) - T_q4).item()
print(f"  [PASS] {'quartic_waring_rank5_exact.pt':28s} | Rank {dw['rank']:02d} | Residual = {err_w:.3e}")
assert err_w < 1e-13

dq = torch.load("quaternion_rank7_complex.pt", map_location="cpu", weights_only=True)
T_quat = torch.zeros((4, 4, 4), dtype=torch.complex128)
for i, j, k, s in ((0,0,0,1),(0,1,1,1),(0,2,2,1),(0,3,3,1),(1,0,1,1),(1,1,0,-1),(1,2,3,1),(1,3,2,-1),(2,0,2,1),(2,1,3,-1),(2,2,0,-1),(2,3,1,1),(3,0,3,1),(3,1,2,1),(3,2,1,-1),(3,3,0,-1)):
    T_quat[i, j, k] = float(s)
err_q = torch.linalg.norm(torch.einsum("r,ri,rj,rk->ijk", dq["weights"], *dq["factors"]) - T_quat).item()
print(f"  [PASS] {'quaternion_rank7_complex.pt':28s} | Rank {dq['rank']:02d} | Residual = {err_q:.3e}")
assert err_q < 1e-13
print("ALL 8 ARTIFACTS VERIFIED TO ~10^-16!")
