"""Tests for the reproducible projective-cycle research experiment."""
import json
import unittest

from projective_cycle_rank7_experiment import run_experiment


class ProjectiveCycleExperimentTests(unittest.TestCase):
    def test_exact_control_and_bounded_scout_report(self):
        report = run_experiment(bound=1, max_frames=2)

        xyz = report["cases"][0]
        self.assertEqual(xyz["case_id"], "xyz_line_product")
        control = xyz["known_exact_control"]
        self.assertTrue(control["independent_exact_verifier_passed"])
        self.assertEqual(control["rank_terms"], 7)
        self.assertEqual(control["max_abs_residual"], "0")

        bbo = report["cases"][1]
        self.assertEqual(bbo["case_id"], "bbo_hyperbolic_quartic")
        self.assertIsNone(bbo["known_exact_control"])

        for case in report["cases"]:
            scout = case["scout"]
            self.assertIn("status", scout["identity_frame"])
            self.assertIn("status", scout["rational_shear_frame"])
            self.assertLessEqual(
                scout["small_integer_frame_scan"]["frames_examined"], 2
            )
            self.assertFalse(report["interpretation_rules"]["minimality_proved"])

        self.assertFalse(report["interpretation_rules"]["rank_eight_claim"])
        json.dumps(report)  # The saved experiment record must be JSON serializable.


if __name__ == "__main__":
    unittest.main()
