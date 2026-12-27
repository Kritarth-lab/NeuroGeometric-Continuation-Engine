"""ER-22 structure-first LM scout; exploratory only, not a proof system."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.func import jacrev
import torch.nn.functional as F

from neuro_geometric_engine import damped_least_squares
from rank22_exact_benchmark import laderman_23_factors, target_tensor
from rank22_nullspace_completion import build_ZP_torch, full_nullspace_geometry, smooth_completion_objective


def pack_uv(U, V):
    if U.shape != (9, 22) or V.shape != (9, 22):
        raise ValueError("U,V must both have shape (9,22)")
    return torch.cat((U.reshape(-1), V.reshape(-1))).detach().clone()


def unpack_uv(x):
    if x.numel() != 396:
        raise ValueError("Expected 396 U,V parameters")
    return (F.normalize(x[:198].reshape(9,22), dim=0, eps=1e-12),
            F.normalize(x[198:].reshape(9,22), dim=0, eps=1e-12))


def structural_residual(x, *, ridge=1e-4, relative_ridge=None, min_mu=1e-3):
    if relative_ridge is not None:
        ridge = float(relative_ridge)
    if not 0 < min_mu < 1:
        raise ValueError("min_mu must lie between zero and one")
    u, v = unpack_uv(x)
    z, p = build_ZP_torch(u, v)
    m = smooth_completion_objective(z, p, target_rank=13, relative_ridge=ridge)
    s = m["singular_values"]
    tail = s[13:] / torch.linalg.vector_norm(s).clamp_min(1e-30)
    mu = m["surjectivity_ratio"]
    barrier = torch.sqrt(torch.relu(torch.as_tensor(min_mu, dtype=mu.dtype, device=mu.device)-mu)/min_mu + 1e-12)
    return torch.cat((tail, barrier.reshape(1)))


def make_initializations(random_seeds=(22001,), laderman_deletions=(0,), device="cpu"):
    starts = []
    for seed in random_seeds:
        g = torch.Generator(device=device).manual_seed(int(seed))
        u = torch.randn(9,22,generator=g,device=device,dtype=torch.float64)
        v = torch.randn(9,22,generator=g,device=device,dtype=torch.float64)
        starts.append((f"random_seed_{seed}",pack_uv(u,v)))
    if laderman_deletions:
        u23,v23,_ = laderman_23_factors()
        u23 = torch.tensor(u23,dtype=torch.float64,device=device)
        v23 = torch.tensor(v23,dtype=torch.float64,device=device)
        for d in laderman_deletions:
            if not 0 <= int(d) < 23:
                raise ValueError("Laderman deletion index must be 0..22")
            keep = [i for i in range(23) if i != int(d)]
            starts.append((f"laderman_drop_{int(d)+1}",pack_uv(u23[:,keep],v23[:,keep])))
    return starts


def complete_and_score(x, rtol=1e-9):
    u,v = unpack_uv(x)
    z,p = build_ZP_torch(u,v)
    g = full_nullspace_geometry(z,p,rtol=rtol,completion_rtol=rtol)
    out = {"estimated_rank_Z":g["estimated_rank_Z"],
           "estimated_nullity_Z":g["estimated_nullity_Z"],
           "restricted_map_rank":g["restricted_map_rank"],
           "surjective":g["surjective"],
           "numerical_completion_available":False,
           "rank22_candidate_found":False}
    if g["surjective"]:
        w = g["completion_W"].to(dtype=u.dtype,device=u.device)
        target = torch.tensor(target_tensor(),dtype=u.dtype,device=u.device)
        err = torch.einsum("ar,br,cr->abc",u,v,w)-target
        out.update({"numerical_completion_available":True,
                    "ZQ_residual":float(g["ZQ_residual"].cpu()),
                    "PQ_minus_I_residual":float(g["PQ_minus_I_residual"].cpu()),
                    "tensor_frobenius_residual":float(torch.linalg.vector_norm(err).cpu()),
                    "tensor_max_abs_residual":float(err.abs().max().cpu())})
    return out


def optimize_start(label, initial, *, steps_per_stage=5, damping=1e-3,
                   ridge_schedule=(1e-2,1e-3,1e-4), min_mu=1e-3):
    if steps_per_stage < 0 or not ridge_schedule or any(r <= 0 for r in ridge_schedule):
        raise ValueError("steps_per_stage must be nonnegative; ridge values positive")
    x = initial.detach().clone()
    r0 = structural_residual(x,ridge=ridge_schedule[0],min_mu=min_mu)
    initial_err = float(torch.linalg.vector_norm(r0).cpu())
    accepted = rejected = njac = nres = 0
    lam = float(damping)
    history = []
    for ridge in ridge_schedule:
        fn = lambda q: structural_residual(q,ridge=ridge,min_mu=min_mu)
        for _ in range(steps_per_stage):
            r = fn(x); nres += 1
            err = float(torch.linalg.vector_norm(r).detach().cpu())
            if not math.isfinite(err):
                rejected += 1
                break
            J = jacrev(fn)(x); njac += 1
            direction = damped_least_squares(J,r,lam,method="svd")
            scale, ok = 1.0, False
            for _ in range(9):
                candidate = x + scale*direction
                if torch.isfinite(candidate).all():
                    rc = fn(candidate); nres += 1
                    new_err = float(torch.linalg.vector_norm(rc).detach().cpu())
                    if math.isfinite(new_err) and new_err < err:
                        x = candidate.detach()
                        accepted += 1
                        ok = True
                        lam = max(1e-12,lam*0.5)
                        history.append({"ridge":ridge,"error":new_err,"accepted":True})
                        break
                scale *= 0.5
            if not ok:
                rejected += 1
                lam = min(1e4,lam*10)
                history.append({"ridge":ridge,"error":err,"accepted":False})
                if lam >= 1e4:
                    break
    final = structural_residual(x,ridge=ridge_schedule[-1],min_mu=min_mu)
    u,v = unpack_uv(x)
    z,p = build_ZP_torch(u,v)
    m = smooth_completion_objective(z,p,relative_ridge=ridge_schedule[-1])
    final_err = float(torch.linalg.vector_norm(final).detach().cpu())
    return {"label":label,"initial_structural_residual_norm":initial_err,
            "structural_residual_norm":final_err,
            "improvement_ratio":final_err/max(initial_err,1e-30),
            "relative_tail_energy":float(m["rank_tail_energy"].detach().cpu()),
            "surjectivity_ratio":float(m["surjectivity_ratio"].detach().cpu()),
            "accepted_steps":accepted,"rejected_steps":rejected,
            "jacobian_evaluations":njac,"residual_evaluations":nres,
            "history":history,"completion":complete_and_score(x),
            "U":u.detach().cpu().tolist(),"V":v.detach().cpu().tolist()}


def run_search(*, random_seeds=(22001,), laderman_deletions=(0,), steps_per_stage=5,
               ridge_schedule=(1e-2,1e-3,1e-4), min_mu=1e-3, device="cpu"):
    if not ridge_schedule or any(r <= 0 for r in ridge_schedule):
        raise ValueError("ridge_schedule must contain positive values")
    starts = make_initializations(random_seeds,laderman_deletions,device)
    results = [optimize_start(name,x,steps_per_stage=steps_per_stage,
                              ridge_schedule=ridge_schedule,min_mu=min_mu)
               for name,x in starts]
    results.sort(key=lambda r:r["structural_residual_norm"])
    return {"experiment":"ER-22 structure-first LM scout","rank":22,"target_rank_Z":13,
            "ridge_schedule":list(ridge_schedule),"steps_per_stage":steps_per_stage,
            "starts":len(starts),"rank22_candidate_found":False,
            "interpretation":"Exploratory numerical search only; small surrogate loss is not an exact decomposition certificate.",
            "results":results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--random-seeds",type=int,nargs="*",default=[22001])
    p.add_argument("--laderman-deletions",type=int,nargs="*",default=[0])
    p.add_argument("--steps-per-stage",type=int,default=5)
    p.add_argument("--ridge-schedule",type=float,nargs="*",default=[1e-2,1e-3,1e-4])
    p.add_argument("--min-surjectivity-ratio",type=float,default=1e-3)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,default=None)
    a = p.parse_args()
    report = run_search(random_seeds=a.random_seeds,laderman_deletions=a.laderman_deletions,
                        steps_per_stage=a.steps_per_stage,ridge_schedule=a.ridge_schedule,
                        min_mu=a.min_surjectivity_ratio,device=a.device)
    encoded = json.dumps(report,indent=2)
    if a.output:
        a.output.write_text(encoded+"\\n",encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
