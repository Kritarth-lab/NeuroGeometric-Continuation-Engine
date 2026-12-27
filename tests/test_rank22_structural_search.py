import unittest
import torch

from rank22_exact_benchmark import laderman_23_factors
from rank22_structural_search import (
    complete_and_score,
    make_initializations,
    pack_uv,
    structural_residual,
    unpack_uv,
    optimize_start,
)


class Rank22StructuralSearchTests(unittest.TestCase):
    def test_factor_normalization_fixes_two_column_scales(self):
        torch.manual_seed(41)
        u = torch.randn(9, 22, dtype=torch.float64)
        v = torch.randn(9, 22, dtype=torch.float64)
        un, vn = unpack_uv(pack_uv(u, v))
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(un, dim=0), torch.ones(22, dtype=torch.float64)))
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(vn, dim=0), torch.ones(22, dtype=torch.float64)))

    def test_residual_shape_and_gradients(self):
        torch.manual_seed(42)
        x = pack_uv(torch.randn(9, 22, dtype=torch.float64), torch.randr(9, 22, dtype=torch.float64))
        x.requires_grad_(True)
        r = structural_residual(x, relative_ridge=1e-3)
        self.assertEqual(tuple(r.shape), (10,))
        loss = 0.5 * torch.dot(r, r)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(torch.linalg.vector_norm(x.grad)), 0.0)

    def test_laderman_deletion_initialization_has_22_columns(self):
        starts = make_initializations(random_seeds=(), laderman_deletions=(0, 22))
        self.assertEqual(len(starts), 2)
        for _, x in starts:
            u, v = unpack_uv(x)
            self.assertEqual(tuple(u.shape), (9, 22))
            self.assertEqual(tuple(v.shape), (9, 22))

    def test_one_step_lm_driver_returns_auditable_search_metrics(self):
        torch.manual_seed(43)
        u = torch.randn(9, 22, dtype=torch.float64)
        v = torch.randn(9, 22, dtype=torch.float64)
        report = optimize_start(
            "unit_smoke", pack_uv(u, v), steps_per_stage=1,
            ridge_schedule=(1e-3,),
        )
        self.assertGreaterEqual(report["jacobian_evaluations"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["structural_residual_norm"])))
        self.assertIs(report["completion"]["rank22_candidate_found"], False)

    def test_candidate_checker_does_not_call_floating_point_a_proof(self):
        u, v, _ = laderman_23_factors()
        x = pack_uv(torch.tensor(u, dtype=torch.float64)[:, :22], torch.tensor(v, dtype=torch.float64)[:, :22])
        report = complete_and_score(x)
        self.assertIs(report["rank22_candidate_found"], False)
        self.assertIn("estimated_rank_Z", report)


if __name__ == "__main__":
    unittest.main()
