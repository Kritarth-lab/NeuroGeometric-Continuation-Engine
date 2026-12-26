"""Reproducible rank-7 Waring control experiment for a literature ternary quartic.

This script searches for an R=7 reconstruction of the BBO real quartic example.
A successful reconstruction supplies an upper-bound witness. The literature supplies
the separate rank-7 classification for this example; the script does not manufacture
a proof from the residual or from failed lower-rank searches.
"""
from __future__ import annotations

import argparse
import json
import platform

import torch

from waring_ternary_quartic import (
    bbo_rank7_typical_example,
    numerical_catalecticant_signature,
    solve_real_ternary_quartic,
    verify_ternary_quartic_decomposition,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--output", default="quartic_rank7_pilot.json")
    parser.add_argument("--checkpoint", default="quartic_rank7_pilot.pt")
    args = parser.parse_args()
    if args.trials < 1 or args.steps < 1:
        parser.error("--trials and --steps must be positive")

    target = bbo_rank7_typical_example()
    signature = numerical_catalecticant_signature(target)
    error, forms, weights, diagnostics = solve_real_ternary_quartic(
        target,
        rank=7,
        trials=args.trials,
        steps=args.steps,
        seed=args.seed,
        tolerance=1e-12,
    )
    independent = verify_ternary_quartic_decomposition(
        target, forms, weights, atol=1e-12, rtol=1e-12
    )

    payload = {
        "experiment": "BBO hyperbolic real ternary quartic rank-lower-bound search",
        "seed": args.seed,
        "trials": args.trials,
        "steps": args.steps,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "device": str(target.device),
        "target_coefficients": target.tolist(),
        "catalecticant_signature_diagnostic": signature["signature"],
        "catalecticant_eigenvalues": signature["eigenvalues"].tolist(),
        "residual_error": float(error),
        "independent_verifier_passed": bool(independent["passed"]),
        "max_abs_coefficient_error": float(independent["max_abs_error"]),
        "relative_l2_error": float(independent["relative_l2_error"]),
        "diagnostics": diagnostics,
        "linear_forms": forms.tolist(),
        "weights": weights.tolist(),
        "claim_status": (
            "rank-7 numerical reconstruction found; compare with literature lower-bound "
            "argument independently"
            if independent["passed"]
            else "no numerical 7-term reconstruction found in this run; this does not contradict the literature lower bound"
        ),
    }
    torch.save(
        {
            "target_coefficients": target.cpu(),
            "linear_forms": forms.detach().cpu(),
            "weights": weights.detach().cpu(),
            "seed": args.seed,
            "diagnostics": diagnostics,
        },
        args.checkpoint,
    )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    print(f"Saved JSON: {args.output}")
    print(f"Saved candidate checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
