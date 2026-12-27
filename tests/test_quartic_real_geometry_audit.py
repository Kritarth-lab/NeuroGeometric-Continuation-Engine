"""Regression tests for exact real-geometry certificates."""
import unittest
from fractions import Fraction

from quartic_real_geometry_audit import (
    BBO_EXAMPLE_4_10,
    BBO_EXAMPLE_4_6,
    SCORZA_QUARTIC,
    scorza_quartic_exact_rank7_witness,
    exact_middle_catalecticant,
    exact_symmetric_inertia,
    run_audit,
)


class QuarticRealGeometryAuditTests(unittest.TestCase):
    def test_bbo_example_4_6_has_exact_rank_seven_certificate(self):
        report = run_audit()
        case = report["bbo_example_4_6"]

        self.assertEqual(
            (
                case["middle_catalecticant"]["positive"],
                case["middle_catalecticant"]["negative"],
                case["middle_catalecticant"]["zero"],
            ),
            (5, 1, 0),
        )
        self.assertTrue(case["seven_term_witness"]["exact_reconstruction"])
        self.assertEqual(case["seven_term_witness"]["max_abs_residual"], "0")
        self.assertEqual(case["seven_term_witness"]["terms"], 7)
        self.assertEqual(case["lower_bound"]["value"], 7)
        self.assertEqual(case["exact_real_waring_rank"], 7)
        self.assertFalse(report["rank_eight_claim"])

    def test_scorza_quartic_has_exact_seven_term_rational_witness(self):
        target, forms, weights = scorza_quartic_exact_rank7_witness()
        from waring_ternary_quartic import verify_exact_rational_ternary_quartic

        report = verify_exact_rational_ternary_quartic(target, forms, weights)
        self.assertTrue(report["exact_match"])
        self.assertEqual(report["rank_terms"], 7)
        self.assertEqual(str(report["max_abs_residual"]), "0")

    def test_bbo_example_4_6_line_label_discrepancy_is_exact(self):
        report = run_audit()["bbo_example_4_6"]
        self.assertEqual(
            report["printed_paper_line_y_equals_zero"][
                "distinct_real_projective_intersections"
            ],
            2,
        )
        self.assertEqual(
            report["corrected_line_z_equals_zero"][
                "distinct_real_projective_intersections"
            ],
            4,
        )

    def test_scorza_quartic_is_not_a_5_1_signature_candidate(self):
        report = run_audit()["scorza_quartic"]
        self.assertEqual(
            (
                report["middle_catalecticant"]["positive"],
                report["middle_catalecticant"]["negative"],
                report["middle_catalecticant"]["zero"],
            ),
            (2, 4, 0),
        )
        self.assertEqual(
            report["line_z_equals_zero"]["distinct_real_projective_intersections"],
            4,
        )
        self.assertFalse(report["rank_eight_candidate"])
        self.assertEqual(report["exact_real_waring_rank"], 7)

    def test_bbo_example_4_10_signature_control(self):
        inertia = exact_symmetric_inertia(
            exact_middle_catalecticant(BBO_EXAMPLE_4_10)
        )
        self.assertEqual(
            (inertia["positive"], inertia["negative"], inertia["zero"]),
            (4, 2, 0),
        )

    def test_exact_inertia_handles_a_two_by_two_off_diagonal_pivot(self):
        inertia = exact_symmetric_inertia([
            [0, 1],
            [1, 0],
        ])
        self.assertEqual(
            (inertia["positive"], inertia["negative"], inertia["zero"]),
            (1, 1, 0),
        )

    def test_exact_audit_rejects_binary_float_coefficients(self):
        with self.assertRaises(TypeError):
            exact_middle_catalecticant({
                (4, 0, 0): 0.1,
                (0, 4, 0): Fraction(1),
                (0, 0, 4): Fraction(1),
            })


if __name__ == "__main__":
    unittest.main()
