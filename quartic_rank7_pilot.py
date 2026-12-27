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
    bbo_hyperbolic_rank7_lower_bound_example,
    exact_xyz_line_product_rank7_decomposition,
    numerical_catalecticant_signature,
    verify_exact_xyz_line_product_rank7_control,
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

    target = bbo_hyperbolic_rank7_lower_bound_example()
    signature = numerical_catalecticant_signature(target)
    exact_target, exact_forms, exact_weights = exact_xyz_line_product_rank7_decomposition()
    exact_control = verify_exact_xyz_line_product_rank7_control()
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
        "exact_rational_rank7_control": {
            "polynomial": "x*y*z*(x+y+z)",
            "citation": "Michałek, Moon, Sturmfels and Ventura, Real rank geometry of ternary forms (2017), Example 4.4",
            "exact_identity": "12xyz(x+y+z)=x^4+y^4+z^4-(x+y)^4-(x+z)^4-(y+z)^4+(x+y+z)^4",
            "passed": bool(exact_control["exact_match"]),
            "rank_terms": int(exact_control["rank_terms"]),
            "target_coefficients": [str(value) for value in exact_target],
            "linear_forms": exact_forms,
            "weights": [str(value) for value in exact_weights],
            "max_abs_residual": str(exact_control["max_abs_residual"]),
        },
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
            "A floating-point 7-term reconstruction candidate was found and independently "
            "reconstructed within tolerance. This is not an exact upper-bound certificate. "
            "The BBO hyperbolic signature (4,2) theorem supplies a separate lower bound >= 7."
            if independent["passed"]
            else "No numerical 7-term reconstruction was found in this run; the literature lower bound remains valid."
        ),
        "minimality_proved": False,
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
