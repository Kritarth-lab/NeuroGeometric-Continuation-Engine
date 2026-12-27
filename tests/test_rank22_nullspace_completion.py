import unittest
import torch

from rank22_nullspace_completion import (
    complete_third_factor,
    full_nullspace_geometry,
    smooth_completion_objective,
)


class FullNullspaceCompletionTests(unittest.TestCase):
    def _example(self, rank_z, nullity, *, seed=11):
        generator = torch.Generator().manual_seed(seed)
        left = torch.randn(72, rank_z, generator=generator, dtype=torch.float64)
        right = torch.randn(rank_z, rank_z, generator=generator, dtype=torch.float64)
        z = torch.zeros(72, 22, dtype=torch.float64)
        z[:, :rank_z] = left @ right
        p = torch.zeros(9, 22, dtype=torch.float64)
        width = min(9, nullity)
        p[:, rank_z:rank_z + width] = torch.eye(9, dtype=torch.float64)[:, :width]
        return z, p

    def test_rank_13_nullity_9_completion(self):
        z, p = self._example(13, 9)
        report = complete_third_factor(z, p)
        self.assertTrue(report["surjective"])
        self.assertEqual(report["estimated_rank_Z"], 13)
        self.assertEqual(report["estimated_nullity_Z"], 9)
        self.assertLess(float(report["ZQ_residual"]), 1e-10)
        self.assertLess(float(report["PQ_minus_I_residual"]), 1e-10)

    def test_rank_12_nullity_10_uses_the_whole_kernel(self):
        z, p = self._example(12, 10)
        report = full_nullspace_geometry(z, p)
        self.assertTrue(report["surjective"])
        self.assertEqual(report["estimated_rank_Z"], 12)
        self.assertEqual(report["estimated_nullity_Z"], 10)
        self.assertEqual(report["nullspace_basis"].shape, (22, 10))
        self.assertLess(float(report["ZQ_residual"]), 1e-10)
        self.assertLess(float(report["PQ_minus_I_residual"]), 1e-10)

    def test_arbitrary_nine_dimensional_slice_can_miss_required_direction(self):
        z, _ = self._example(12, 10)
        zero_p = torch.zeros(9, 22, dtype=torch.float64)
        basis = full_nullspace_geometry(z, zero_p)["nullspace_basis"]
        selector = torch.zeros(9, 10, dtype=torch.float64)
        selector[:, :9] = torch.eye(9, dtype=torch.float64)
        p = selector @ basis.transpose(0, 1)
        report = full_nullspace_geometry(z, p)
        self.assertTrue(report["surjective"])
        arbitrary_slice_map = p @ basis[:, 1:]
        self.assertEqual(int(torch.linalg.matrix_rank(arbitrary_slice_map).item()), 8)
        self.assertEqual(report["restricted_map_rank"], 9)

    def test_rank_14_nullity_8_cannot_complete_nine_outputs(self):
        z, p = self._example(14, 8)
        report = full_nullspace_geometry(z, p)
        self.assertFalse(report["surjective"])
        self.assertEqual(report["estimated_rank_Z"], 14)
        self.assertEqual(report["estimated_nullity_Z"], 8)
        self.assertIsNone(report["completion_Q"])

    def test_nullity_ge_9_but_restricted_map_rank_deficient(self):
        z, p = self._example(12, 10)
        p.zero_()
        p[:, 12:21] = torch.eye(9, dtype=torch.float64)
        p[8] = p[7]
        report = full_nullspace_geometry(z, p)
        self.assertFalse(report["surjective"])
        self.assertLess(report["restricted_map_rank"], 9)

    def test_surrogate_handles_full_nullspace_and_backpropagates(self):
        torch.manual_seed(22)
        z = torch.randn(72, 22, dtype=torch.float64, requires_grad=True)
        p = torch.randn(9, 22, dtype=torch.float64, requires_grad=True)
        result = smooth_completion_objective(z, p)
        result["combined_equal_weight_loss"].backward()
        self.assertTrue(torch.isfinite(result["combined_equal_weight_loss"]))
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_surrogate_scale_invariance(self):
        torch.manual_seed(23)
        z = torch.randn(72, 22, dtype=torch.float64)
        p = torch.randn(9, 22, dtype=torch.float64)
        a = smooth_completion_objective(z, p)
        b = smooth_completion_objective(7.5 * z, 7.5 * p)
        self.assertAlmostEqual(float(a["rank_tail_energy"]), float(b["rank_tail_energy"]), places=10)
        self.assertAlmostEqual(float(a["surjectivity_ratio"]), float(b["surjectivity_ratio"]), places=9)

    def test_invalid_shapes_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(ValueError):
            full_nullspace_geometry(torch.zeros(72, 22), torch.zeros(9, 21))
        with self.assertRaises(ValueError):
            full_nullspace_geometry(torch.full((72, 22), float("nan")), torch.zeros(9, 22))


if __name__ == "__main__":
    unittest.main()
