"""Exact tests for signed catalecticant completion and rank-eight filters."""
import unittest
from fractions import Fraction

from quartic_real_geometry_audit import BBO_EXAMPLE_4_6
from signed_catalecticant_completion import (
    anti_polar_quartic,
    line_product_restriction,
    rank_eight_lower_bound_criterion,
    signed_catalecticant_completion,
    two_negative_terms_line_test,
)


class SignedCatalecticantCompletionTests(unittest.TestCase):
    def test_bbo_example_4_6_has_exact_rank_five_psd_completion(self):
        report = signed_catalecticant_completion(
            BBO_EXAMPLE_4_6,
            [[1, 0, 0], [0, 1, 0]],
            [Fraction(13, 30), Fraction(13, 30)],
        )
        self.assertTrue(report["is_positive_semidefinite"])
        self.assertEqual(
            (report["inertia"]["positive"], report["inertia"]["negative"], report["inertia"]["zero"]),
            (5, 0, 1),
        )
        self.assertEqual(report["matrix_rank"], 5)
        self.assertEqual(report["reznick_upper_bound"], 7)

    def test_bbo_anti_polar_quartic_is_exact(self):
        anti = anti_polar_quartic(BBO_EXAMPLE_4_6)
        expected = {
            (4, 0, 0): Fraction(570, 13),
            (2, 2, 0): Fraction(1239, 13),
            (2, 0, 2): Fraction(-741, 13),
            (0, 4, 0): Fraction(570, 13),
            (0, 2, 2): Fraction(-741, 13),
            (0, 0, 4): Fraction(273, 13),
        }
        self.assertEqual(anti, expected)
        # With u=a^2, v=b^2, w=c^2 and s=u+v, the polynomial
        # inside the positive factor 3/13 is
        # 190*s^2 - 247*s*w + 91*w^2 + 33*u*v.
        # The binary quadratic has negative discriminant -8151.

    def test_negative_forms_line_is_positive_definite_for_bbo_control(self):
        # The two negative terms x^4 and y^4 define the line z=0.
        report = line_product_restriction(BBO_EXAMPLE_4_6, [0, 0, 1])
        self.assertTrue(report["positive_definite"])
        self.assertEqual(
            report["restriction_matrix"],
            [
                ["1/3", "0", "0"],
                ["0", "1/3", "0"],
                ["0", "0", "1"],
            ],
        )

    def test_two_negative_term_pair_passes_only_a_necessary_test(self):
        report = two_negative_terms_line_test(
            BBO_EXAMPLE_4_6, [1, 0, 0], [0, 1, 0]
        )
        self.assertTrue(report["applicable"])
        self.assertTrue(report["necessary_condition_for_this_pair"])
        self.assertIn("necessary", report["interpretation"])

    def test_rank_eight_criterion_is_explicitly_sufficient_not_an_existence_claim(self):
        text = rank_eight_lower_bound_criterion()
        self.assertIn("nonnegative", text)
        self.assertIn("positive definite", text)
        self.assertIn("sufficient", text)


if __name__ == "__main__":
    unittest.main()
