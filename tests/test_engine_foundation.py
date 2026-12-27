"""Regression tests for the NGMD v4.0.1 foundation branch."""
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from benchmark_fair import run_adam, run_case, run_fixed_lm, run_lbfgs
from hyperbolic_quartic_sweep import (
    determinant_ternary_quartic,
    random_symmetric_matrix,
    random_symmetric_normal_matrix,
)
from waring_ternary_quartic import (
    TERNARY_QUARTIC_EXPONENTS,
    bbo_hyperbolic_rank7_lower_bound_example,
    canonicalize_waring_terms,
    fermat_ternary_quartic,
    initialize_waring_parameters,
    numerical_catalecticant_signature,
    verify_exact_xyz_line_product_rank7_control,
    xyz_line_product_ternary_quartic,
    quartic_coefficients_from_decomposition,
    solve_real_ternary_quartic,
    verify_exact_rational_ternary_quartic,
    verify_ternary_quartic_decomposition,
)
from projective_cycle_rank7_scout import (
    exact_projective_cycle_rank7_scout,
    scan_small_integer_coordinate_frames,
)
from neuro_geometric_engine import (
    ContinuationNavigator,
    NeuroGeometricEngine,
    _LegacyNotebookNavigator,
    _should_restart_real_tensor,
    damped_least_squares,
    deflated_gauss_newton_step,
    load_navigator,
    initialize_real_parameters,
    solve_complex_tensor,
    solve_real_tensor,
    unpack_real,
)


class FoundationTests(unittest.TestCase):
    def test_ternary_quartic_fermat_reconstruction_and_independent_verifier(self):
        target = fermat_ternary_quartic()
        forms = torch.eye(3, dtype=torch.float64)
        weights = torch.ones(3, dtype=torch.float64)
        expanded = quartic_coefficients_from_decomposition(forms, weights)
        self.assertTrue(torch.allclose(expanded, target, atol=1e-14, rtol=1e-14))
        report = verify_ternary_quartic_decomposition(target, forms, weights)
        self.assertTrue(report["passed"])
        self.assertEqual(report["rank_terms"], 3)
        self.assertLess(report["max_abs_error"], 1e-14)

    def test_real_ternary_quartic_solver_accepts_exact_rank3_start(self):
        target = fermat_ternary_quartic()
        forms = torch.eye(3, dtype=torch.float64)
        weights = torch.ones(3, dtype=torch.float64)
        initial = torch.cat((forms.reshape(-1), weights))
        error, result_forms, result_weights, diagnostics = solve_real_ternary_quartic(
            target, rank=3, trials=1, steps=1, initial_parameters=initial
        )
        report = verify_ternary_quartic_decomposition(target, result_forms, result_weights)
        self.assertLess(error, 1e-14)
        self.assertTrue(report["passed"])
        self.assertTrue(diagnostics["independent_verifier_passed"])
        self.assertFalse(diagnostics["minimality_proved"])

    def test_waring_solver_preserves_global_rng(self):
        target = fermat_ternary_quartic()
        initial = torch.cat((torch.eye(3, dtype=torch.float64).reshape(-1), torch.ones(3, dtype=torch.float64)))
        rng_before = torch.random.get_rng_state().clone()
        result = solve_real_ternary_quartic(
            target, rank=3, trials=1, steps=1, initial_parameters=initial
        )
        rng_after = torch.random.get_rng_state()
        self.assertTrue(torch.equal(rng_before, rng_after))
        self.assertLess(result[0], 1e-14)

    def test_waring_initializer_is_deterministic(self):
        target = fermat_ternary_quartic()
        first = initialize_waring_parameters(target, rank=8, seed=91)
        second = initialize_waring_parameters(target, rank=8, seed=91)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.numel(), 32)

    def test_waring_gauge_normalization_preserves_quartic(self):
        target = fermat_ternary_quartic()
        forms = torch.tensor(
            [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            dtype=torch.float64,
        )
        weights = torch.tensor([1.0 / 16.0, 1.0 / 81.0, 1.0 / 256.0], dtype=torch.float64)
        normalized_forms, normalized_weights = canonicalize_waring_terms(forms, weights)
        self.assertTrue(torch.allclose(normalized_forms, torch.eye(3, dtype=torch.float64)))
        self.assertTrue(torch.allclose(normalized_weights, torch.ones(3, dtype=torch.float64)))
        report = verify_ternary_quartic_decomposition(target, normalized_forms, normalized_weights)
        self.assertTrue(report["passed"])

    def test_negative_fourth_power_coefficient_is_preserved(self):
        target = torch.zeros(15, dtype=torch.float64)
        # Monomial order starts with x^4.
        target[0] = -1.0
        forms = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        weights = torch.tensor([-1.0], dtype=torch.float64)
        report = verify_ternary_quartic_decomposition(target, forms, weights)
        self.assertTrue(report["passed"])

    def test_exact_rational_waring_verifier_certifies_and_rejects_float_inputs(self):
        target = [0] * 15
        target[0] = 1
        target[10] = 1
        target[14] = 1
        report = verify_exact_rational_ternary_quartic(
            target,
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [1, 1, 1],
        )
        self.assertTrue(report["exact_match"])
        self.assertEqual(report["max_abs_residual"], 0)
        corrupted = list(target)
        corrupted[0] = 2
        failed = verify_exact_rational_ternary_quartic(
            corrupted,
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [1, 1, 1],
        )
        self.assertFalse(failed["exact_match"])
        self.assertEqual(failed["max_abs_residual"], 1)
        with self.assertRaises(TypeError):
            verify_exact_rational_ternary_quartic(
                [1.0] + [0] * 14,
                [[1, 0, 0]],
                [1],
            )
        rational = verify_exact_rational_ternary_quartic(
            ["1/2"] + [0] * 14,
            [["1/2", 0, 0]],
            [8],
        )
        self.assertTrue(rational["exact_match"])

    def test_literature_rank7_quartic_has_exact_rational_certificate(self):
        report = verify_exact_xyz_line_product_rank7_control()
        self.assertTrue(report["exact_match"])
        self.assertEqual(report["rank_terms"], 7)
        self.assertEqual(report["max_abs_residual"], 0)
        self.assertTrue(all(value == 0 for value in report["residual_coefficients"]))

    def test_real_waring_solver_reconstructs_exact_rank7_control_from_seeded_identity(self):
        target = xyz_line_product_ternary_quartic()
        raw_forms = torch.tensor(
            [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,0.],
             [1.,0.,1.],[0.,1.,1.],[1.,1.,1.]],
            dtype=torch.float64,
        )
        raw_weights = torch.tensor(
            [1/12,1/12,1/12,-(2.0**2)/12,-(2.0**2)/12,-(2.0**2)/12,(3.0**2)/12],
            dtype=torch.float64,
        )
        initial = torch.cat((raw_forms.reshape(-1), raw_weights))
        error, forms, weights, diagnostics = solve_real_ternary_quartic(
            target, rank=7, trials=1, steps=2, initial_parameters=initial
        )
        report = verify_ternary_quartic_decomposition(target, forms, weights)
        self.assertLess(error, 1e-12)
        self.assertTrue(report["passed"])
        self.assertTrue(diagnostics["independent_verifier_passed"])

    def test_waring_coefficient_map_has_finite_gradients_and_rejects_complex_inputs(self):
        forms = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(4, dtype=torch.float64, requires_grad=True)
        coefficients = quartic_coefficients_from_decomposition(forms, weights)
        loss = torch.sum(coefficients.square())
        grad_forms, grad_weights = torch.autograd.grad(loss, (forms, weights))
        self.assertTrue(torch.isfinite(grad_forms).all())
        self.assertTrue(torch.isfinite(grad_weights).all())
        with self.assertRaises(TypeError):
            quartic_coefficients_from_decomposition(
                torch.ones((1, 3), dtype=torch.complex128),
                torch.ones(1, dtype=torch.float64),
            )
        with self.assertRaises(TypeError):
            verify_ternary_quartic_decomposition(
                fermat_ternary_quartic().to(torch.complex128),
                torch.eye(3), torch.ones(3),
            )
        with self.assertRaises(TypeError):
            quartic_coefficients_from_decomposition(
                torch.ones((1, 3), dtype=torch.float64),
                torch.ones(1, dtype=torch.complex128),
            )
        with self.assertRaises(TypeError):
            canonicalize_waring_terms(
                torch.ones((1, 3), dtype=torch.float64),
                torch.ones(1, dtype=torch.complex128),
            )


    def test_symmetric_determinantal_quartic_expansion(self):
        identity = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
        zero = [[0 for _ in range(4)] for _ in range(4)]
        coefficients = determinant_ternary_quartic(zero, zero)
        expected = torch.zeros(15, dtype=torch.float64)
        expected[0] = 1.0
        self.assertTrue(torch.equal(coefficients, expected))

        # det(xI + yI) = (x+y)^4, coefficient-by-coefficient.
        coefficients = determinant_ternary_quartic(identity, zero)
        expected = torch.zeros(15, dtype=torch.float64)
        for index, (a, b, c) in enumerate(TERNARY_QUARTIC_EXPONENTS):
            if c == 0:
                expected[index] = float(math.comb(4, b))
        self.assertTrue(torch.equal(coefficients, expected))

    def test_random_symmetric_matrix_sampler_is_reproducible(self):
        import random
        first = random_symmetric_matrix(random.Random(123), radius=3)
        second = random_symmetric_matrix(random.Random(123), radius=3)
        self.assertEqual(first, second)
        self.assertTrue(all(first[i][j] == first[j][i] for i in range(4) for j in range(4)))

    def test_random_normal_symmetric_matrix_sampler_is_reproducible(self):
        import random
        first = random_symmetric_normal_matrix(random.Random(321), scale=1.5)
        second = random_symmetric_normal_matrix(random.Random(321), scale=1.5)
        self.assertEqual(first, second)
        self.assertTrue(all(first[i][j] == first[j][i] for i in range(4) for j in range(4)))
        coefficients = determinant_ternary_quartic(first, second)
        self.assertEqual(coefficients.numel(), 15)
        self.assertTrue(torch.isfinite(coefficients).all())

    def test_projective_cycle_scout_exactly_reconstructs_rational_rank7_control(self):
        # Exact rational control assembled from three binary pairs plus the peeled term.
        target = [
            "-5/24", "17/6", "11/6", "-3/4", "1/2",
            "-1/4", "17/6", "1/2", "1/2", "11/6",
            "-5/24", "7/6", "-1/4", "7/6", "-1/8",
        ]
        result = exact_projective_cycle_rank7_scout(
            target, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        self.assertEqual(result["status"], "exact_rational_rank_at_most_7_witness")
        self.assertTrue(result["exact_reconstruction"])
        self.assertEqual(result["rank_terms"], 7)
        self.assertFalse(result["minimality_proved"])
        independent = verify_exact_rational_ternary_quartic(
            target,
            [term["form"] for term in result["terms"]],
            [term["weight"] for term in result["terms"]],
        )
        self.assertTrue(independent["exact_match"])
        self.assertEqual(independent["max_abs_residual"], 0)

    def test_projective_cycle_scout_handles_nonidentity_direction_frame(self):
        target = [
            "-5/24", "2", "14/3", "13/2", "13",
            "-1/2", "9", "21", "9", "17/3",
            "9/2", "13", "23/2", "9", "7/4",
        ]
        directions = [[1, 1, 0], [0, 1, 1], [0, 0, 1]]
        result = exact_projective_cycle_rank7_scout(target, directions)
        self.assertTrue(result["exact_reconstruction"])
        independent = verify_exact_rational_ternary_quartic(
            target,
            [term["form"] for term in result["terms"]],
            [term["weight"] for term in result["terms"]],
        )
        self.assertTrue(independent["exact_match"])
        self.assertEqual(independent["max_abs_residual"], 0)

    def test_projective_cycle_frame_search_and_float_rejection(self):
        target = [
            "-5/24", "17/6", "11/6", "-3/4", "1/2",
            "-1/4", "17/6", "1/2", "1/2", "11/6",
            "-5/24", "7/6", "-1/4", "7/6", "-1/8",
        ]
        found = scan_small_integer_coordinate_frames(target, bound=1, max_frames=1)
        self.assertTrue(found["exact_reconstruction"])
        self.assertEqual(found["frames_examined"], 1)

        approximate = list(target)
        approximate[0] = -5.0 / 24.0
        rejected = exact_projective_cycle_rank7_scout(
            approximate, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        self.assertEqual(rejected["status"], "invalid_or_degenerate_frame")
        self.assertIn("floats are rejected", rejected["reason"])

    def test_projective_cycle_scout_rejects_malformed_coordinate_frames(self):
        target = [
            "-5/24", "17/6", "11/6", "-3/4", "1/2",
            "-1/4", "17/6", "1/2", "1/2", "11/6",
            "-5/24", "7/6", "-1/4", "7/6", "-1/8",
        ]
        malformed = exact_projective_cycle_rank7_scout(
            target, [[1, 0], [0, 1], [0, 0]]
        )
        self.assertEqual(malformed["status"], "invalid_or_degenerate_frame")
        self.assertIn("3x3 matrix", malformed["reason"])

        with self.assertRaises(ValueError):
            scan_small_integer_coordinate_frames(target, bound=1.5, max_frames=1)
        with self.assertRaises(ValueError):
            scan_small_integer_coordinate_frames(target, bound=1, max_frames=0)

    def test_bbo_rank7_example_middle_catalecticant_signature(self):
        target = bbo_hyperbolic_rank7_lower_bound_example()
        report = numerical_catalecticant_signature(target)
        self.assertEqual(report["signature"], (4, 2, 0))
        self.assertTrue(report["is_numerical_diagnostic_only"])

    def test_neutral_policy_is_safe_default_for_public_solvers(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        _, _, diagnostics = solve_real_tensor(
            target, rank=1, steps=2, return_diagnostics=True
        )
        self.assertEqual(diagnostics["navigator"], "neutral:no-path")

        engine = NeuroGeometricEngine(device="cpu")
        self.assertIsNone(engine.navigator_path)
        _, _, _, engine_diagnostics = engine.solve_real_tensor(
            target, rank=1, steps=2, return_diagnostics=True
        )
        self.assertEqual(engine_diagnostics["navigator"], "neutral:no-path")

    def test_public_wrapper_is_importable_at_module_scope(self):
        engine = NeuroGeometricEngine(device="cpu", navigator_path=None)
        self.assertEqual(str(engine.device), "cpu")

    def test_svd_and_qr_damped_least_squares_agree(self):
        torch.manual_seed(7)
        J = torch.randn(35, 9, dtype=torch.float64)
        residual = torch.randn(35, dtype=torch.float64)
        damping = 1e-5
        step_svd = damped_least_squares(J, residual, damping, method="svd")
        step_qr = damped_least_squares(J, residual, damping, method="qr")
        self.assertTrue(torch.isfinite(step_svd).all())
        self.assertTrue(torch.isfinite(step_qr).all())
        self.assertTrue(torch.allclose(step_svd, step_qr, rtol=1e-8, atol=1e-10))

    def test_legacy_34_feature_navigator_loads(self):
        model = _LegacyNotebookNavigator(max_r=30)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.pt")
            torch.save(model.state_dict(), path)
            loaded, kind = load_navigator(path, torch.device("cpu"), strict=True)
            self.assertEqual(kind, "legacy-notebook-34")
            action = loaded(
                torch.ones(7, dtype=torch.float64),
                -4.0,
                0.5,
                2,
                40.0,
            )
            self.assertEqual(tuple(action.shape), (2,))
            self.assertTrue(torch.isfinite(action).all())

    def test_current_navigator_checkpoint_loads(self):
        model = ContinuationNavigator(state_dim=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "current.pt")
            torch.save(model.state_dict(), path)
            loaded, kind = load_navigator(path, torch.device("cpu"), strict=True)
            self.assertEqual(kind, "continuation-policy-8")

    def test_published_navigator_v1_checkpoint_loads(self):
        # Test the repository's actual published checkpoint, not just a
        # randomly generated state-dict with the same architecture.
        repo_root = os.path.dirname(os.path.dirname(__file__))
        path = os.path.join(repo_root, "navigator_v1.pt")
        self.assertTrue(os.path.isfile(path), "navigator_v1.pt must be present in the repository")
        loaded, kind = load_navigator(path, torch.device("cpu"), strict=True)

        # The checkpoint itself determines the architecture. The published
        # file currently resolves to the 8-feature actor/critic policy.
        self.assertEqual(kind, "continuation-policy-8")
        output = loaded(torch.ones(1, 8, dtype=torch.float64))
        self.assertEqual(len(output), 3)
        mean, log_std, value = output
        self.assertEqual(tuple(mean.shape), (1, 2))
        self.assertEqual(tuple(log_std.shape), (1, 2))
        self.assertEqual(tuple(value.shape), (1, 1))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(torch.isfinite(log_std).all())
        self.assertTrue(torch.isfinite(value).all())

    def test_missing_navigator_uses_neutral_fallback(self):
        loaded, kind = load_navigator(None, torch.device("cpu"), strict=True)
        self.assertEqual(kind, "neutral:no-path")

    def test_initializer_is_reproducible_and_preserves_global_rng(self):
        target = torch.ones((2, 3, 2), dtype=torch.float64)
        torch.manual_seed(1234)
        state_before = torch.random.get_rng_state().clone()
        first = initialize_real_parameters(target, rank=2, seed=99)
        state_after = torch.random.get_rng_state()
        second = initialize_real_parameters(target, rank=2, seed=99)
        self.assertTrue(torch.equal(state_before, state_after))
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.numel(), 2 * (2 + 3 + 2 + 1))
        self.assertTrue(torch.equal(first[-2:], torch.zeros(2, dtype=torch.float64)))

    def test_explicit_initial_parameters_and_evaluation_diagnostics(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        initial = initialize_real_parameters(target, rank=1, seed=321)
        result = solve_real_tensor(
            target,
            rank=1,
            seed=999,
            steps=2,
            nav_path=None,
            initial_parameters=initial,
            return_diagnostics=True,
        )
        error, solution, diagnostics = result
        self.assertLess(error, 1e-14)
        self.assertGreaterEqual(diagnostics["residual_evaluations"], 2)
        self.assertEqual(diagnostics["jacobian_evaluations"], 0)
        with self.assertRaises(ValueError):
            solve_real_tensor(
                target, rank=1, steps=1, nav_path=None,
                initial_parameters=torch.ones(3, dtype=torch.float64),
            )

    def test_benchmark_baselines_accept_same_start_and_report_cost(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        initial = initialize_real_parameters(target, rank=1, seed=17)
        budget = 6
        rows = [
            run_fixed_lm(target, 1, 40.0, initial, budget),
            run_adam(target, 1, 40.0, initial, budget),
            run_lbfgs(target, 1, 40.0, initial, budget),
        ]
        self.assertEqual({row["method"] for row in rows}, {"Fixed-LM", "Adam", "L-BFGS"})
        for row in rows:
            self.assertLess(float(row["error"]), 1e-14)
            self.assertLessEqual(int(row["residual_evaluations"]), budget)
            self.assertGreaterEqual(int(row["residual_evaluations"]), 1)
            self.assertGreaterEqual(float(row["wall_seconds"]), 0.0)

    def test_navigator_receives_jacobian_singular_values_not_cp_weights(self):
        class CaptureNavigator(ContinuationNavigator):
            def __init__(self):
                super().__init__(state_dim=8)
                self.last_state = None

            def forward(self, state):
                self.last_state = state.detach().clone()
                mean = torch.zeros((state.shape[0], 2), dtype=state.dtype, device=state.device)
                return mean, torch.zeros_like(mean), torch.zeros(
                    (state.shape[0], 1), dtype=state.dtype, device=state.device
                )

        target = torch.tensor(
            [[[0.2, 0.7], [0.3, -0.4]], [[0.9, -0.1], [0.5, 0.6]]],
            dtype=torch.float64,
        )
        initial = initialize_real_parameters(target, rank=1, seed=203)

        def residual_fn(parameters):
            U, V, W, weights = unpack_real(parameters, 1, 2, 2, 2, 40.0)
            return (
                torch.einsum("r,ri,rj,rk->ijk", weights, U, V, W) - target
            ).reshape(-1)

        initial_residual = residual_fn(initial)
        initial_error = float(torch.linalg.vector_norm(initial_residual).item())
        jacobian = torch.func.jacrev(residual_fn)(initial)
        singular_values = torch.linalg.svdvals(jacobian)
        normalized = singular_values / torch.max(torch.abs(singular_values)).clamp_min(1e-12)
        expected_state = torch.tensor(
            [[
                math.log10(max(initial_error, 1e-300)) / 16.0,
                1.0,
                float(torch.mean(normalized).item()),
                float(torch.min(normalized).item()),
                float(torch.max(torch.abs(singular_values)).item()) / 40.0,
                0.0,
                1.0 if initial_error < 1e-2 else 0.0,
                1.0 if initial_error < 1e-6 else 0.0,
            ]],
            dtype=torch.float64,
        )

        navigator = CaptureNavigator()
        with patch(
            "neuro_geometric_engine.load_navigator",
            return_value=(navigator, "capture-test"),
        ):
            _, _, diagnostics = solve_real_tensor(
                target,
                rank=1,
                bound=40.0,
                steps=1,
                restart_every=10,
                nav_path="capture-test",
                initial_parameters=initial,
                return_diagnostics=True,
                use_deflation=False,
                use_restarts=False,
            )

        self.assertIsNotNone(navigator.last_state)
        self.assertTrue(torch.allclose(navigator.last_state, expected_state, rtol=1e-11, atol=1e-12))
        self.assertAlmostEqual(
            diagnostics["policy_trace"][0]["jacobian_sigma_min"],
            float(torch.min(singular_values).item()),
            places=11,
        )
        self.assertAlmostEqual(
            diagnostics["policy_trace"][0]["jacobian_sigma_max"],
            float(torch.max(singular_values).item()),
            places=11,
        )

    def test_restart_requires_repeated_stalls_not_just_large_residual(self):
        self.assertFalse(_should_restart_real_tensor(2.0, 0, 10))
        self.assertFalse(_should_restart_real_tensor(2.0, 4, 10))
        self.assertTrue(_should_restart_real_tensor(2.0, 5, 10))
        self.assertFalse(_should_restart_real_tensor(1e-4, 10, 10))

    def test_solver_can_disable_deflation_and_restarts(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        initial = initialize_real_parameters(target, rank=1, seed=88)
        error, _, diagnostics = solve_real_tensor(
            target, rank=1, steps=2, nav_path=None,
            initial_parameters=initial, return_diagnostics=True,
            use_deflation=False, use_restarts=False,
        )
        self.assertLess(error, 1e-14)
        self.assertFalse(diagnostics["use_deflation"])
        self.assertFalse(diagnostics["use_restarts"])
        self.assertEqual(diagnostics["restarts"], 0)
        self.assertEqual(diagnostics["deflation_active_steps"], 0)
        self.assertEqual(diagnostics["ghost_count_peak"], 0)
        self.assertTrue(all(item["ghost_count"] == 0 for item in diagnostics["policy_trace"]))

    def test_stalled_solver_activates_conservative_restart_and_ghost_path(self):
        target = torch.ones((2, 2, 2), dtype=torch.float64)
        initial = initialize_real_parameters(target, rank=1, seed=712)

        def reject_every_trial(parameters, direction, residual_fn, current_error, **kwargs):
            return parameters, current_error, False

        with patch("neuro_geometric_engine._line_search", side_effect=reject_every_trial):
            _, _, diagnostics = solve_real_tensor(
                target,
                rank=1,
                steps=12,
                restart_every=10,
                nav_path=None,
                initial_parameters=initial,
                return_diagnostics=True,
                use_deflation=True,
                use_restarts=True,
            )

        self.assertEqual(diagnostics["restarts"], 1)
        self.assertEqual(len(diagnostics["restart_events"]), 1)
        self.assertGreaterEqual(diagnostics["restart_events"][0]["stall_count"], 5)
        self.assertTrue(diagnostics["restart_events"][0]["ghost_added"])
        self.assertEqual(diagnostics["ghost_count_peak"], 1)
        self.assertGreater(diagnostics["deflation_active_steps"], 0)
        self.assertTrue(any(item["ghost_count"] == 1 for item in diagnostics["policy_trace"]))

    def test_ghost_repulsion_changes_the_damped_step_when_ghost_exists(self):
        point = torch.zeros(2, dtype=torch.float64)
        ghost = torch.tensor([1.0, 0.0], dtype=torch.float64)
        jacobian = torch.eye(2, dtype=torch.float64)
        residual = torch.tensor([1.0, 0.0], dtype=torch.float64)
        plain = deflated_gauss_newton_step(
            point, residual, jacobian, 1e-2, [],
            alpha=0.5, learning_rate=0.85, method="svd",
        )
        repelled = deflated_gauss_newton_step(
            point, residual, jacobian, 1e-2, [ghost],
            alpha=0.5, learning_rate=0.85, method="svd",
        )
        self.assertTrue(torch.isfinite(repelled).all())
        self.assertGreater(float(torch.linalg.vector_norm(repelled - plain)), 1e-8)
        self.assertLess(float(torch.linalg.vector_norm(repelled)), float(torch.linalg.vector_norm(plain)))

    def test_nonzero_rank_one_tensor_reconstructs_from_exact_start(self):
        u = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        v = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        w = torch.tensor([[1.0, 1.0]], dtype=torch.float64) / torch.sqrt(torch.tensor(2.0))
        weights = torch.tensor([2.0], dtype=torch.float64)
        target = torch.einsum("r,ri,rj,rk->ijk", weights, u, v, w)
        initial = torch.cat((u.reshape(-1), v.reshape(-1), w.reshape(-1), weights))
        error, solution, diagnostics = solve_real_tensor(
            target, rank=1, bound=None, seed=77, steps=3, nav_path=None,
            initial_parameters=initial, return_diagnostics=True,
        )
        reconstructed = torch.einsum("r,ri,rj,rk->ijk", solution[3], solution[0], solution[1], solution[2])
        self.assertLess(error, 1e-14)
        self.assertTrue(torch.allclose(reconstructed, target, atol=1e-14, rtol=1e-14))
        self.assertTrue(diagnostics["finite"])

    def test_benchmark_case_runs_end_to_end_on_known_zero_tensor(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        rows = run_case(
            "test_zero", target, rank=1, bound=40.0, seed=19,
            steps=2, navigator_path=None,
        )
        self.assertEqual(
            {row["method"] for row in rows},
            {"NGMD-full", "NGMD-no-navigator", "NGMD-no-deflation", "NGMD-plain-LM", "Fixed-LM", "Adam", "L-BFGS"},
        )
        for row in rows:
            self.assertLess(float(row["error"]), 1e-14)
            self.assertGreaterEqual(int(row["residual_evaluations"]), 1)
            self.assertIn("gradient_evaluations", row)

    def test_complex_solver_smoke_and_rng_isolation(self):
        target = torch.zeros((2, 2), dtype=torch.complex128)
        state_before = torch.random.get_rng_state().clone()
        error, solution, diagnostics = solve_complex_tensor(
            target, rank=1, bound=None, trials=1, steps=1,
            return_diagnostics=True,
        )
        state_after = torch.random.get_rng_state()
        self.assertTrue(torch.equal(state_before, state_after))
        self.assertTrue(torch.isfinite(torch.tensor(error)))
        factors, weights = solution
        self.assertEqual(len(factors), 2)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertGreater(diagnostics["residual_evaluations"], 0)
        self.assertGreaterEqual(diagnostics["jacobian_evaluations"], 1)

    def test_zero_real_tensor_uses_backward_compatible_return(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        error, solution = solve_real_tensor(
            target,
            rank=1,
            seed=11,
            steps=2,
            nav_path=None,
        )
        self.assertEqual(len(solution), 4)
        self.assertLess(error, 1e-14)

    def test_optional_diagnostics_are_returned(self):
        target = torch.zeros((2, 2, 2), dtype=torch.float64)
        result = solve_real_tensor(
            target,
            rank=1,
            seed=11,
            steps=2,
            nav_path=None,
            return_diagnostics=True,
        )
        self.assertEqual(len(result), 3)
        error, solution, diagnostics = result
        self.assertLess(error, 1e-14)
        self.assertIn("accepted_steps", diagnostics)
        self.assertTrue(diagnostics["finite"])
        self.assertEqual(len(solution), 4)


if __name__ == "__main__":
    unittest.main()
