"""
Controlled, matched-start tensor CP benchmark for NGMD.

All methods use the same CP parameterisation and identical initial vectors.
Baselines are given a residual-evaluation budget equal to the full engine's
observed residual-call count for the same seed/problem. Wall time, residual
calls, and Jacobian calls are reported; the budget is not a FLOP-equivalence
claim because Jacobian and optimizer calls have different costs.

Example:
  python benchmark_fair.py --seeds 5 --steps 100 --output benchmark_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from statistics import median
from typing import Dict, List, Optional

import torch
from torch.func import jacrev

from neuro_geometric_engine import (
    damped_least_squares,
    initialize_real_parameters,
    solve_real_tensor,
    unpack_real,
)


def get_2x2_matmul_tensor(device: torch.device) -> torch.Tensor:
    target = torch.zeros((4, 4, 4), dtype=torch.float64, device=device)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                target[2 * i + j, 2 * j + k, 2 * i + k] = 1.0
    return target


def get_3x3_permanent_tensor(device: torch.device) -> torch.Tensor:
    target = torch.zeros((9, 9, 9), dtype=torch.float64, device=device)
    permutations = [
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    ]
    for p0, p1, p2 in permutations:
        target[p0, 3 + p1, 6 + p2] = 1.0
    return target


def _residual_factory(target, rank: int, bound: Optional[float]):
    du, dv, dw = target.shape
    calls = {"residual": 0}

    def residual(parameters):
        calls["residual"] += 1
        U, V, W, weights = unpack_real(parameters, rank, du, dv, dw, bound)
        return (
            torch.einsum("r,ri,rj,rk->ijk", weights, U, V, W) - target
        ).reshape(-1)

    return residual, calls


def _result(name, parameters, residual_fn, calls, jacobian_calls, start_time, extra=None):
    error = float(torch.linalg.vector_norm(residual_fn(parameters)).item())
    row = {
        "method": name,
        "error": error,
        "success_1e-12": bool(error < 1e-12),
        "residual_evaluations": int(calls["residual"]),
        "jacobian_evaluations": int(jacobian_calls),
        "gradient_evaluations": 0,
        "wall_seconds": float(time.perf_counter() - start_time),
    }
    if extra:
        row.update(extra)
    return row


def run_adam(target, rank, bound, initial, budget: int, lr: float = 0.025):
    residual_fn, calls = _residual_factory(target, rank, bound)
    parameters = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([parameters], lr=lr)
    start = time.perf_counter()

    gradient_evaluations = 0
    for _ in range(max(0, int(budget) - 1)):
        optimizer.zero_grad(set_to_none=True)
        residual = residual_fn(parameters)
        loss = torch.mean(residual.square())
        loss.backward()
        gradient_evaluations += 1
        optimizer.step()

    return _result("Adam", parameters.detach(), residual_fn, calls, 0, start,
                   {"evaluation_budget": int(budget),
                    "gradient_evaluations": gradient_evaluations})


def run_lbfgs(target, rank, bound, initial, budget: int):
    residual_fn, calls = _residual_factory(target, rank, bound)
    parameters = initial.detach().clone().requires_grad_(True)
    start = time.perf_counter()
    max_eval = max(1, int(budget) - 1)
    optimizer = torch.optim.LBFGS(
        [parameters],
        lr=1.0,
        max_iter=max_eval,
        max_eval=max_eval,
        history_size=20,
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
        line_search_fn=None,
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        residual = residual_fn(parameters)
        loss = 0.5 * torch.sum(residual.square())
        loss.backward()
        return loss

    optimizer.step(closure)
    return _result("L-BFGS", parameters.detach(), residual_fn, calls, 0, start,
                   {"evaluation_budget": int(budget),
                    "gradient_evaluations": max(0, int(calls["residual"]) - 1)})


def run_fixed_lm(target, rank, bound, initial, budget: int, damping: float = 1e-3):
    residual_fn, calls = _residual_factory(target, rank, bound)
    jacobian_fn = jacrev(residual_fn)
    parameters = initial.detach().clone()
    jacobian_calls = 0
    start = time.perf_counter()
    last_error = float("inf")

    # Reserve one residual call for the final reported error.
    while calls["residual"] < max(0, int(budget) - 1):
        residual = residual_fn(parameters)
        last_error = float(torch.linalg.vector_norm(residual).item())
        if last_error < 1e-14 or calls["residual"] >= int(budget) - 1:
            break

        # A Jacobian transform invokes the same residual function once.
        if calls["residual"] >= int(budget) - 1:
            break
        J = jacobian_fn(parameters)
        jacobian_calls += 1
        direction = damped_least_squares(J, residual, damping, method="svd")

        accepted = False
        scale = 1.0
        for _ in range(9):
            if calls["residual"] >= int(budget) - 1:
                break
            candidate = parameters + scale * direction
            candidate_residual = residual_fn(candidate)
            candidate_error = float(torch.linalg.vector_norm(candidate_residual).item())
            if torch.isfinite(candidate).all() and candidate_error < last_error:
                parameters = candidate
                last_error = candidate_error
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break

    return _result("Fixed-LM", parameters, residual_fn, calls, jacobian_calls, start,
                   {"evaluation_budget": int(budget), "fixed_damping": float(damping),
                    "gradient_evaluations": 0})


def run_case(
    problem: str,
    target: torch.Tensor,
    rank: int,
    bound: Optional[float],
    seed: int,
    steps: int,
    navigator_path: Optional[str],
):
    # One exact starting vector is shared by every method in this case.
    initial = initialize_real_parameters(target, rank, seed=seed)
    start = time.perf_counter()
    engine_error, engine_solution, engine_diag = solve_real_tensor(
        target,
        rank=rank,
        bound=bound,
        seed=seed,
        steps=steps,
        restart_every=max(1, steps // 3),
        nav_path=navigator_path,
        initial_parameters=initial,
        return_diagnostics=True,
    )
    engine_seconds = time.perf_counter() - start
    policy_trace = engine_diag.get("policy_trace", [])
    engine_row = {
        "problem": problem,
        "seed": int(seed),
        "method": "NGMD-full",
        "error": float(engine_error),
        "success_1e-12": bool(engine_error < 1e-12),
        "residual_evaluations": int(engine_diag["residual_evaluations"]),
        "jacobian_evaluations": int(engine_diag["jacobian_evaluations"]),
        "gradient_evaluations": 0,
        "wall_seconds": float(engine_seconds),
        "evaluation_budget": int(engine_diag["residual_evaluations"]),
        "navigator": engine_diag["navigator"],
        "accepted_steps": int(engine_diag["accepted_steps"]),
        "rejected_steps": int(engine_diag["rejected_steps"]),
        "restarts": int(engine_diag["restarts"]),
        "deflation_active_steps": int(engine_diag["deflation_active_steps"]),
        "ghost_count_peak": int(engine_diag["ghost_count_peak"]),
        "mean_damping_action": float(sum(x["damping_action"] for x in policy_trace) / max(1, len(policy_trace))),
        "mean_deflation_action": float(sum(x["deflation_action"] for x in policy_trace) / max(1, len(policy_trace))),
    }

    # Policy ablation: same algorithm, seed, initial vector and iteration cap,
    # but deterministic neutral controls instead of the learned navigator.
    start = time.perf_counter()
    no_nav_error, _, no_nav_diag = solve_real_tensor(
        target,
        rank=rank,
        bound=bound,
        seed=seed,
        steps=steps,
        restart_every=max(1, steps // 3),
        nav_path=None,
        initial_parameters=initial,
        return_diagnostics=True,
    )
    no_nav_row = {
        "problem": problem,
        "seed": int(seed),
        "method": "NGMD-no-navigator",
        "error": float(no_nav_error),
        "success_1e-12": bool(no_nav_error < 1e-12),
        "residual_evaluations": int(no_nav_diag["residual_evaluations"]),
        "jacobian_evaluations": int(no_nav_diag["jacobian_evaluations"]),
        "gradient_evaluations": 0,
        "wall_seconds": float(time.perf_counter() - start),
        "evaluation_budget": int(no_nav_diag["residual_evaluations"]),
        "navigator": no_nav_diag["navigator"],
        "accepted_steps": int(no_nav_diag["accepted_steps"]),
        "rejected_steps": int(no_nav_diag["rejected_steps"]),
        "restarts": int(no_nav_diag["restarts"]),
        "deflation_active_steps": int(no_nav_diag["deflation_active_steps"]),
        "ghost_count_peak": int(no_nav_diag["ghost_count_peak"]),
        "mean_damping_action": float(sum(x["damping_action"] for x in no_nav_diag.get("policy_trace", [])) / max(1, len(no_nav_diag.get("policy_trace", [])))),
        "mean_deflation_action": float(sum(x["deflation_action"] for x in no_nav_diag.get("policy_trace", [])) / max(1, len(no_nav_diag.get("policy_trace", [])))),
    }

    # Keep branch restarts but disable only ghost repulsion. This isolates
    # whether stored failed branches change the local LM step.
    start = time.perf_counter()
    no_defl_error, _, no_defl_diag = solve_real_tensor(
        target,
        rank=rank,
        bound=bound,
        seed=seed,
        steps=steps,
        restart_every=max(1, steps // 3),
        nav_path=None,
        initial_parameters=initial,
        return_diagnostics=True,
        use_deflation=False,
        use_restarts=True,
    )
    no_defl_row = {
        "problem": problem,
        "seed": int(seed),
        "method": "NGMD-no-deflation",
        "error": float(no_defl_error),
        "success_1e-12": bool(no_defl_error < 1e-12),
        "residual_evaluations": int(no_defl_diag["residual_evaluations"]),
        "jacobian_evaluations": int(no_defl_diag["jacobian_evaluations"]),
        "gradient_evaluations": 0,
        "wall_seconds": float(time.perf_counter() - start),
        "evaluation_budget": int(no_defl_diag["residual_evaluations"]),
        "navigator": no_defl_diag["navigator"],
        "accepted_steps": int(no_defl_diag["accepted_steps"]),
        "rejected_steps": int(no_defl_diag["rejected_steps"]),
        "restarts": int(no_defl_diag["restarts"]),
        "deflation_active_steps": int(no_defl_diag["deflation_active_steps"]),
        "ghost_count_peak": int(no_defl_diag["ghost_count_peak"]),
    }

    # Ablate both ghost repulsion and random restarts to reveal the underlying
    # adaptive LM path without learned controls or branch switching.
    start = time.perf_counter()
    plain_error, _, plain_diag = solve_real_tensor(
        target,
        rank=rank,
        bound=bound,
        seed=seed,
        steps=steps,
        restart_every=max(1, steps // 3),
        nav_path=None,
        initial_parameters=initial,
        return_diagnostics=True,
        use_deflation=False,
        use_restarts=False,
    )
    plain_row = {
        "problem": problem,
        "seed": int(seed),
        "method": "NGMD-plain-LM",
        "error": float(plain_error),
        "success_1e-12": bool(plain_error < 1e-12),
        "residual_evaluations": int(plain_diag["residual_evaluations"]),
        "jacobian_evaluations": int(plain_diag["jacobian_evaluations"]),
        "gradient_evaluations": 0,
        "wall_seconds": float(time.perf_counter() - start),
        "evaluation_budget": int(plain_diag["residual_evaluations"]),
        "navigator": plain_diag["navigator"],
        "accepted_steps": int(plain_diag["accepted_steps"]),
        "rejected_steps": int(plain_diag["rejected_steps"]),
        "restarts": int(plain_diag["restarts"]),
        "deflation_active_steps": int(plain_diag["deflation_active_steps"]),
        "ghost_count_peak": int(plain_diag["ghost_count_peak"]),
    }

    budget = max(2, int(engine_diag["residual_evaluations"]))
    rows = [engine_row, no_nav_row, no_defl_row, plain_row]
    for runner in (run_fixed_lm, run_adam, run_lbfgs):
        row = runner(target, rank, bound, initial, budget)
        row.update({"problem": problem, "seed": int(seed), "navigator": "not-used"})
        rows.append(row)
    return rows


def summarize(rows: List[Dict[str, object]]):
    grouped = {}
    for row in rows:
        key = (row["problem"], row["method"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (problem, method), group in sorted(grouped.items()):
        errors = [float(item["error"]) for item in group]
        summary.append({
            "problem": problem,
            "method": method,
            "runs": len(group),
            "successes": sum(bool(item["success_1e-12"]) for item in group),
            "median_error": float(median(errors)),
            "median_residual_evaluations": float(median(
                int(item["residual_evaluations"]) for item in group
            )),
            "median_jacobian_evaluations": float(median(
                int(item["jacobian_evaluations"]) for item in group
            )),
            "median_gradient_evaluations": float(median(
                int(item["gradient_evaluations"]) for item in group
            )),
            "median_wall_seconds": float(median(
                float(item["wall_seconds"]) for item in group
            )),
            "total_restarts": int(sum(int(item.get("restarts", 0)) for item in group)),
            "median_deflation_active_steps": float(median(
                int(item.get("deflation_active_steps", 0)) for item in group
            )),
            "max_ghost_count": int(max(int(item.get("ghost_count_peak", 0)) for item in group)),
        })
    return summary


def paired_policy_summary(rows: List[Dict[str, object]]):
    """Compare learned and neutral policy on matching problem/seed runs."""
    result = []
    problems = sorted({str(row["problem"]) for row in rows})
    for problem in problems:
        full = {
            int(row["seed"]): row for row in rows
            if row["problem"] == problem and row["method"] == "NGMD-full"
        }
        neutral = {
            int(row["seed"]): row for row in rows
            if row["problem"] == problem and row["method"] == "NGMD-no-navigator"
        }
        common = sorted(set(full) & set(neutral))
        if not common:
            continue
        eval_delta = [
            int(full[seed]["residual_evaluations"]) -
            int(neutral[seed]["residual_evaluations"])
            for seed in common
        ]
        wall_delta = [
            float(full[seed]["wall_seconds"]) -
            float(neutral[seed]["wall_seconds"])
            for seed in common
        ]
        result.append({
            "problem": problem,
            "paired_seeds": len(common),
            "full_policy_successes": sum(bool(full[seed]["success_1e-12"]) for seed in common),
            "neutral_policy_successes": sum(bool(neutral[seed]["success_1e-12"]) for seed in common),
            "full_policy_fewer_residual_calls": sum(value < 0 for value in eval_delta),
            "neutral_policy_fewer_residual_calls": sum(value > 0 for value in eval_delta),
            "equal_residual_calls": sum(value == 0 for value in eval_delta),
            "median_residual_call_delta_full_minus_neutral": float(median(eval_delta)),
            "mean_residual_call_delta_full_minus_neutral": float(sum(eval_delta) / len(eval_delta)),
            "median_wall_seconds_delta_full_minus_neutral": float(median(wall_delta)),
            "full_policy_total_residual_calls": int(sum(
                int(full[seed]["residual_evaluations"]) for seed in common
            )),
            "neutral_policy_total_residual_calls": int(sum(
                int(neutral[seed]["residual_evaluations"]) for seed in common
            )),
            "full_policy_total_restarts": int(sum(int(full[seed].get("restarts", 0)) for seed in common)),
            "neutral_policy_total_restarts": int(sum(int(neutral[seed].get("restarts", 0)) for seed in common)),
            "full_policy_total_deflation_active_steps": int(sum(
                int(full[seed].get("deflation_active_steps", 0)) for seed in common
            )),
            "neutral_policy_total_deflation_active_steps": int(sum(
                int(neutral[seed].get("deflation_active_steps", 0)) for seed in common
            )),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=9000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="benchmark_fair_results.json")
    parser.add_argument("--navigator", default="navigator_v1.pt")
    args = parser.parse_args()
    if args.seeds < 1 or args.steps < 1:
        parser.error("--seeds and --steps must be positive")

    device = torch.device(args.device)
    navigator_path = args.navigator if args.navigator and os.path.isfile(args.navigator) else None
    tasks = [
        ("strassen_2x2", get_2x2_matmul_tensor(device), 7, 6.0),
        ("permanent_3x3", get_3x3_permanent_tensor(device), 4, 40.0),
    ]

    rows = []
    for problem, target, rank, bound in tasks:
        for seed in range(int(args.seed_start), int(args.seed_start) + args.seeds):
            print(f"[{problem}] seed={seed}", flush=True)
            case_rows = run_case(
                problem, target, rank, bound, seed, args.steps, navigator_path
            )
            rows.extend(case_rows)
            for row in case_rows:
                print(
                    f"  {row['method']:<18} err={row['error']:.3e} "
                    f"evals={row['residual_evaluations']} "
                    f"jac={row['jacobian_evaluations']} "
                    f"sec={row['wall_seconds']:.2f}",
                    flush=True,
                )

    payload = {
        "benchmark": "NGMD matched-initialization, residual-call-budget comparison",
        "precision": "float64",
        "tolerance": 1e-12,
        "seeds": args.seeds,
        "seed_start": int(args.seed_start),
        "steps": args.steps,
        "device": str(device),
        "methodology": {
            "initialization": "Identical real-CP parameter vector for all methods per problem and seed.",
            "budget": "Baselines receive the full NGMD run's observed residual-function call count.",
            "reported_cost": "Residual-function calls, Jacobian calls, gradient calls and wall time; not a FLOP-equivalence claim.",
            "policy_comparison": "The learned navigator and neutral-policy run are paired on identical initial parameters per problem and seed.",
            "deflation_activity": "The no-deflation ablation keeps random restarts but does not store/repel ghost branches; the plain-LM ablation disables both. Every run reports whether ghost repulsion actually activated; zero active steps means the run did not test its effectiveness.",
            "limitation": "Nonconvex runs remain seed-dependent; reconstruction success is an upper-bound witness, not a minimal-rank proof.",
        },
        "results": rows,
        "summary": summarize(rows),
        "paired_policy_summary": paired_policy_summary(rows),
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved {len(rows)} rows to {args.output}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
