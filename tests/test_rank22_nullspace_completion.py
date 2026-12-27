import unittest
import torch

from rank22_exact_benchmark import build_ZP_exact, laderman_23_factors, target_tensor, verify_ZP_completion
from rank22_nullspace_completion import (
    build_ZP_torch, complete_third_factor, factor_completion_objective,
    full_nullspace_geometry, smooth_completion_objective,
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
        r = complete_third_factor(z, p)
        self.assertTrue(r["surjective"])
        self.assertEqual(r["estimated_rank_Z"], 13)
        self.assertEqual(r["estimated_nullity_Z"], 9)
        self.assertLess(float(r["ZQ_residual"]), 1e-10)
        self.assertLess(float(r["PQ_minus_I_residual"]), 1e-10)

    def test_rank_12_nullity_10_uses_the_whole_kernel(self):
        z, p = self._example(12, 10)
        r = full_nullspace_geometry(z, p)
        self.assertTrue(r["surjective"])
        self.assertEqual(r["estimated_rank_Z"], 12)
        self.assertEqual(r["estimated_nullity_Z"], 10)
        self.assertEqual(r["nullspace_basis_balanced_coordinates"].shape, (22, 10))
        self.assertLess(float(r["ZQ_residual"]), 1e-10)
        self.assertLess(float(r["PQ_minus_I_residual"]), 1e-10)

    def test_arbitrary_nine_dimensional_slice_can_miss_required_direction(self):
        z, _ = self._example(12, 10)
        zero_p = torch.zeros(9, 22, dtype=torch.float64)
        n = full_nullspace_geometry(z, zero_p)["nullspace_basis_balanced_coordinates"]
        selector = torch.zeros(9, 10, dtype=torch.float64)
        selector[:, :9] = torch.eye(9, dtype=torch.float64)
        p = selector @ n.T
        r = full_nullspace_geometry(z, p)
        self.assertTrue(r["surjective"])
        self.assertEqual(int(torch.linalg.matrix_rank(p @ n[:, 1:]).item()), 8)
        self.assertEqual(r["restricted_map_rank"], 9)

    def test_rank_14_nullity_8_cannot_complete_nine_outputs(self):
        z, p = self._example(14, 8)
        r = full_nullspace_geometry(z, p)
        self.assertFalse(r["surjective"])
        self.assertEqual(r["estimated_rank_Z"], 14)
        self.assertEqual(r["estimated_nullity_Z"], 8)
        self.assertIsNone(r["completion_Q"])

    def test_nullity_ge_9_but_restricted_map_rank_deficient(self):
        z, p = self._example(12, 10)
        p.zero_()
        p[:, 12:21] = torch.eye(9, dtype=torch.float64)
        p[8] = p[7]
        r = full_nullspace_geometry(z, p)
        self.assertFalse(r["surjective"])
        self.assertLess(r["restricted_map_rank"], 9)

    def test_surrogate_handles_full_nullspace_and_backpropagates(self):
        torch.manual_seed(22)
        z = torch.randn(72, 22, dtype=torch.float64, requires_grad=True)
        p = torch.randn(9, 22, dtype=torch.float64, requires_grad=True)
        out = smooth_completion_objective(z, p)
        out["combined_equal_weight_loss"].backward()
        self.assertTrue(torch.isfinite(out["combined_equal_weight_loss"]))
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_surrogate_scale_invariance(self):
        torch.manual_seed(23)
        z = torch.randn(72, 22, dtype=torch.float64)
        p = torch.randn(9, 22, dtype=torch.float64)
        a, b = smooth_completion_objective(z, p), smooth_completion_objective(7.5*z, 7.5*p)
        self.assertAlmostEqual(float(a["rank_tail_energy"]), float(b["rank_tail_energy"]), places=10)
        self.assertAlmostEqual(float(a["surjectivity_ratio"]), float(b["surjectivity_ratio"]), places=9)

    def test_surrogate_invariant_under_independent_term_scalings(self):
        torch.manual_seed(24)
        z = torch.randn(72, 22, dtype=torch.float64)
        p = torch.randn(9, 22, dtype=torch.float64)
        scales = torch.exp(torch.randn(22, dtype=torch.float64))
        scales[::2] *= -1.0
        a, b = smooth_completion_objective(z, p), smooth_completion_objective(z*scales, p*scales)
        self.assertAlmostEqual(float(a["rank_tail_energy"]), float(b["rank_tail_energy"]), places=9)
        self.assertAlmostEqual(float(a["surjectivity_ratio"]), float(b["surjectivity_ratio"]), places=8)

    def test_explicit_completion_survives_independent_term_scalings(self):
        z, p = self._example(12, 10)
        scales = torch.linspace(0.2, 4.0, 22, dtype=torch.float64)
        scales[::2] *= -1.0
        r = full_nullspace_geometry(z*scales, p*scales)
        self.assertTrue(r["surjective"])
        self.assertLess(float(r["ZQ_residual"]), 1e-9)
        self.assertLess(float(r["PQ_minus_I_residual"]), 1e-9)

    def test_laderman_23_exact_control_has_numeric_full_kernel_completion(self):
        u, v, w = laderman_23_factors()
        self.assertTrue(verify_ZP_completion(u, v, w)["exact"])
        zz, pp = build_ZP_exact(u, v)
        r = full_nullspace_geometry(
            torch.tensor(zz, dtype=torch.float64), torch.tensor(pp, dtype=torch.float64),
            rtol=1e-10, completion_rtol=1e-10,
        )
        self.assertTrue(r["surjective"])
        self.assertGreaterEqual(r["estimated_nullity_Z"], 9)
        self.assertLess(float(r["ZQ_residual"]), 1e-8)
        self.assertLess(float(r["PQ_minus_I_residual"]), 1e-8)

    def test_completed_laderman_control_reconstructs_all_729_entries(self):
        u, v, _ = laderman_23_factors()
        zz, pp = build_ZP_exact(u, v)
        c = full_nullspace_geometry(
            torch.tensor(zz, dtype=torch.float64), torch.tensor(pp, dtype=torch.float64),
            rtol=1e-10, completion_rtol=1e-10,
        )
        self.assertTrue(c["surjective"])
        ut, vt, wt = (torch.tensor(x, dtype=torch.float64) for x in (u, v, c["completion_W"]))
        recon = torch.einsum("ar,br,cr->abc", ut, vt, wt)
        target = torch.tensor(target_tensor(), dtype=torch.float64)
        self.assertEqual(recon.numel(), 729)
        self.assertLess(float(torch.linalg.vector_norm(recon-target)), 1e-8)

    def test_torch_ZP_builder_matches_exact_integer_builder(self):
        u, v, _ = laderman_23_factors()
        zz, pp = build_ZP_exact(u, v)
        z, p = build_ZP_torch(
            torch.tensor(u, dtype=torch.float64), torch.tensor(v, dtype=torch.float64)
        )
        self.assertTrue(torch.equal(z, torch.tensor(zz, dtype=torch.float64)))
        self.assertTrue(torch.equal(p, torch.tensor(pp, dtype=torch.float64)))

    def test_factor_level_objective_backpropagates_to_U_and_V(self):
        torch.manual_seed(25)
        u = torch.randn(9, 22, dtype=torch.float64, requires_grad=True)
        v = torch.randn(9, 22, dtype=torch.float64, requires_grad=True)
        out = factor_completion_objective(u, v)
        out["combined_equal_weight_loss"].backward()
        self.assertEqual(tuple(out["Z"].shape), (72, 22))
        self.assertEqual(tuple(out["P"].shape), (9, 22))
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertGreater(float(torch.linalg.vector_norm(u.grad)), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(v.grad)), 0.0)

    def test_invalid_shapes_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(ValueError):
            full_nullspace_geometry(torch.zeros(72, 22), torch.zeros(9, 21))
        with self.assertRaises(ValueError):
            full_nullspace_geometry(torch.full((72, 22), float("nan")), torch.zeros(9, 22))


if __name__ == "__main__":
    unittest.main()
