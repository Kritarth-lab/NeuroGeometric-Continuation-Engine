"""Reproducible Phase-1 experiments for the rational projective-cycle scout.

Run:
    python projective_cycle_rank7_experiment.py --max-frames 64 \
        --output projective_cycle_rank7_experiment.json

The experiment checks the scout against (1) the known exact rank-seven
quartic xyz(x+y+z), and (2) the BBO hyperbolic quartic
x^4+y^4+z^4-3x^2y^2-3x^2z^2+y^2z^2.

All target coefficients passed to the scout are integers/Fractions. Every
scout success must carry its own exact seven-term reconstruction. A search
failure is not a lower-bound certificate and does not imply rank eight.
"""
from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from projective_cycle_rank7_scout import (
    exact_projective_cycle_rank7_scout,
    scan_small_integer_coordinate_frames,
)
from waring_ternary_quartic import (
    TERNARY_QUARTIC_EXPONENTS,
    exact_xyz_line_product_rank7_decomposition,
    verify_exact_rational_ternary_quartic,
)


IDENTITY_FRAME = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
)
RATIONAL_SHEAR_FRAME = (
    (1, 1, 0),
    (0, 1, 1),
    (0, 0, 1),
)
BBO_COEFFICIENT_MAP = {
    (4, 0, 0): 1,
    (0, 4, 0): 1,
    (0, 0, 4): 1,
    (2, 2, 0): -3,
    (2, 0, 2): -3,
    (0, 2, 2): 1,
}


def _quartic_vector(mapping: Mapping[Tuple[int, int, int], int]) -> List[int]:
    """Pack exact integer coefficients in the scout's documented order."""
    return [int(mapping.get(exponent, 0)) for exponent in TERNARY_QUARTIC_EXPONENTS]


def _json_safe(value):
    """Convert exact arithmetic containers to JSON without losing rational values."""
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _summarize_exact_control() -> Dict[str, object]:
    target, forms, weights = exact_xyz_line_product_rank7_decomposition()
    report = verify_exact_rational_ternary_quartic(target, forms, weights)
    return {
        "independent_exact_verifier_passed": bool(report["exact_match"]),
        "rank_terms": int(report["rank_terms"]),
        "max_abs_residual": str(report["max_abs_residual"]),
        "arithmetic": report["arithmetic"],
        "minimality_proved_by_this_experiment": False,
        "meaning": (
            "The published rank-seven control identity was independently "
            "rechecked over Fraction arithmetic; this verifier checks the "
            "upper-bound identity, not the literature lower bound."
        ),
    }


def _run_scouts(
    coefficients: Sequence[object],
    *,
    bound: int,
    max_frames: int,
) -> Dict[str, object]:
    identity = exact_projective_cycle_rank7_scout(coefficients, IDENTITY_FRAME)
    shear = exact_projective_cycle_rank7_scout(coefficients, RATIONAL_SHEAR_FRAME)
    bounded_scan = scan_small_integer_coordinate_frames(
        coefficients, bound=bound, max_frames=max_frames
    )
    return {
        "identity_frame": _json_safe(identity),
        "rational_shear_frame": _json_safe(shear),
        "small_integer_frame_scan": _json_safe(bounded_scan),
    }


def run_experiment(*, bound: int = 1, max_frames: int = 64) -> Dict[str, object]:
    """Run deterministic exact-rational controls and return a JSON-safe report."""
    if isinstance(bound, bool) or not isinstance(bound, int) or bound < 1:
        raise ValueError("bound must be a positive integer.")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer.")

    started = time.perf_counter()
    xyz_target, _, _ = exact_xyz_line_product_rank7_decomposition()
    xyz_coefficients = [Fraction(value) for value in xyz_target]
    bbo_coefficients = _quartic_vector(BBO_COEFFICIENT_MAP)

    report = {
        "schema_version": 1,
        "experiment": "NGMD Phase 1: exact-rational projective-cycle rank-seven scout",
        "arithmetic": "exact rational Fraction arithmetic inside the scout and verifier",
        "configuration": {
            "integer_frame_entry_bound": bound,
            "maximum_coordinate_frames_per_quartic": max_frames,
            "frame_convention": "t = D x; the scout uses the dual differential basis",
        },
        "cases": [
            {
                "case_id": "xyz_line_product",
                "polynomial": "xyz(x+y+z)",
                "literature_context": (
                    "Known real Waring rank seven; this experiment independently "
                    "rechecks the exact seven-term identity."
                ),
                "coefficient_vector": [str(value) for value in xyz_coefficients],
                "known_exact_control": _summarize_exact_control(),
                "scout": _run_scouts(
                    xyz_coefficients, bound=bound, max_frames=max_frames
                ),
            },
            {
                "case_id": "bbo_hyperbolic_quartic",
                "polynomial": (
                    "x^4+y^4+z^4-3*x^2*y^2-3*x^2*z^2+y^2*z^2"
                ),
                "literature_context": (
                    "The BBO example has a published real Waring rank lower "
                    "bound of at least seven. The current experiment does not "
                    "supply an exact upper-bound decomposition or a rank-eight proof."
                ),
                "coefficient_vector": [str(value) for value in bbo_coefficients],
                "known_exact_control": None,
                "scout": _run_scouts(
                    bbo_coefficients, bound=bound, max_frames=max_frames
                ),
            },
        ],
        "interpretation_rules": {
            "exact_rational_rank_at_most_7_witness": (
                "Valid only when exact_reconstruction is true; proves rank <= 7 "
                "for that target, not minimality."
            ),
            "no_rational_candidate_found": (
                "Only means no witness was found in the finite frames tested. "
                "It is not a lower bound and does not imply rank >= 8."
            ),
            "minimality_proved": False,
            "rank_eight_claim": False,
        },
    }
    report["wall_seconds"] = round(time.perf_counter() - started, 6)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bound", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=Path("projective_cycle_rank7_experiment.json")
    )
    args = parser.parse_args()
    if args.bound < 1 or args.max_frames < 1:
        parser.error("--bound and --max-frames must be positive integers.")

    report = run_experiment(bound=args.bound, max_frames=args.max_frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        "experiment": report["experiment"],
        "wall_seconds": report["wall_seconds"],
        "known_xyz_exact_control": report["cases"][0]["known_exact_control"],
        "cases": [
            {
                "case_id": case["case_id"],
                "identity_status": case["scout"]["identity_frame"].get("status"),
                "shear_status": case["scout"]["rational_shear_frame"].get("status"),
                "scan_status": case["scout"]["small_integer_frame_scan"].get("status"),
                "frames_examined": case["scout"]["small_integer_frame_scan"].get("frames_examined"),
            }
            for case in report["cases"]
        ],
        "rank_eight_claim": False,
        "output": str(args.output),
    }
    print(json.dumps(compact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
