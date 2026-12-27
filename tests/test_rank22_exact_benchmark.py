import random
import unittest
from fractions import Fraction

from rank22_exact_benchmark import (
    build_ZP_exact, laderman_23_factors, numerical_residual,
    target_tensor, verify_exact, verify_ZP_completion,
)


class Rank22ExactBenchmarkTests(unittest.TestCase):
    def test_tensor_has_729_entries_and_27_ones(self):
        T = target_tensor()
        self.assertEqual(len(T), 9)
        self.assertTrue(all(len(x) == 9 for x in T))
        self.assertTrue(all(len(row) == 9 for x in T for row in x))
        self.assertEqual(sum(v for x in T for row in x for v in row), 27)

    def test_laderman_exact_23_term_control(self):
        U,V,W = laderman_23_factors()
        self.assertEqual([len(x[0]) for x in (U,V,W)], [23,23,23])
        report = verify_exact(U,V,W)
        self.assertEqual(report["entries_checked"], 729)
        self.assertEqual(report["mismatches"], 0)
        self.assertEqual(report["max_abs_error"], 0)
        self.assertTrue(report["exact"])

    def test_negative_space_identity_on_laderman_control(self):
        U,V,W = laderman_23_factors()
        Z,P = build_ZP_exact(U,V)
        self.assertEqual((len(Z),len(Z[0])), (72,23))
        self.assertEqual((len(P),len(P[0])), (9,23))
        report = verify_ZP_completion(U,V,W)
        self.assertEqual(report["Z_equations"], 648)
        self.assertEqual(report["PQ_equations"], 81)
        self.assertEqual(report["Z_mismatches"], 0)
        self.assertEqual(report["PQ_mismatches"], 0)
        self.assertTrue(report["exact"])

    def test_full_tensor_and_ZP_checks_both_reject_corruption(self):
        U,V,W = laderman_23_factors()
        W[0][0] += 1
        self.assertFalse(verify_exact(U,V,W)["exact"])
        self.assertFalse(verify_ZP_completion(U,V,W)["exact"])


    def test_full_tensor_and_reduced_conditions_agree_on_random_integer_factors(self):
        rng = random.Random(22027)
        for _ in range(12):
            U = [[rng.randint(-2, 2) for _ in range(22)] for _ in range(9)]
            V = [[rng.randint(-2, 2) for _ in range(22)] for _ in range(9)]
            W = [[rng.randint(-2, 2) for _ in range(22)] for _ in range(9)]
            self.assertEqual(
                verify_exact(U, V, W)["exact"],
                verify_ZP_completion(U, V, W)["exact"],
            )

    def test_exact_verifier_refuses_floats(self):
        U,V,W = laderman_23_factors()
        U[0][0] = float(U[0][0])
        with self.assertRaises(TypeError):
            verify_exact(U,V,W)

    def test_fractional_errors_are_not_rounded_away(self):
        U,V,W = laderman_23_factors()
        U[0][0] = Fraction(U[0][0]) + Fraction(1,2)
        report = verify_exact(U,V,W)
        self.assertFalse(report["exact"])
        self.assertNotEqual(report["max_abs_error"], 0)

    def test_numeric_diagnostic_on_exact_control(self):
        U,V,W = laderman_23_factors()
        report = numerical_residual(U,V,W)
        self.assertEqual(report["entries_checked"], 729)
        self.assertEqual(report["frobenius_residual"], 0.0)
        self.assertEqual(report["max_abs_residual"], 0.0)


if __name__ == "__main__":
    unittest.main()
