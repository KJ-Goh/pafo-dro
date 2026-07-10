import math
import unittest

import numpy as np

from pafo_dro.kernels.gradient_shock import (
    certified_safe_prefix_cap,
    selected_history_shock_bound,
    selected_history_worst_case_shock,
    soc_oracle_residual,
    unconstrained_oracle_residual,
)


class OracleSafePrefixHelperTests(unittest.TestCase):
    def test_certified_cap_algebra(self):
        self.assertEqual(certified_safe_prefix_cap(10, 7, 0.0, 2.0), 0)
        self.assertEqual(certified_safe_prefix_cap(10, 7, -0.1, 2.0), 0)
        self.assertEqual(certified_safe_prefix_cap(10, 7, 2.0, 2.0), 7)
        self.assertEqual(certified_safe_prefix_cap(10, 7, 0.5, 2.0), 3)

    def test_certified_cap_is_maximal_under_envelope(self):
        m = 23
        remaining = 50
        sigma = 0.37
        H = 1.8
        cap = certified_safe_prefix_cap(m, remaining, sigma, H)
        self.assertLessEqual(selected_history_worst_case_shock(m, cap, H), sigma + 1e-12)
        self.assertGreater(selected_history_worst_case_shock(m, cap + 1, H), sigma)

    def test_selected_history_bound_tightens_two_g_bound(self):
        G = 3.0
        g_T = np.array([1.0, 1.5])
        H = selected_history_shock_bound(G, g_T)
        self.assertLessEqual(H, 2.0 * G)
        sigma = 0.8
        new_cap = certified_safe_prefix_cap(100, 100, sigma, H)
        old_cap = math.floor((sigma * 100) / (2.0 * G - sigma))
        self.assertGreaterEqual(new_cap, old_cap)

    def test_unconstrained_residual_is_norm(self):
        g = np.array([3.0, 4.0])
        self.assertEqual(unconstrained_oracle_residual(g), 5.0)

    def test_soc_residual_cases(self):
        interior_theta = np.array([0.2, 1.0])
        s = np.array([3.0, 4.0])
        self.assertAlmostEqual(soc_oracle_residual(interior_theta, s), 5.0)

        boundary_theta = np.array([1.0, 1.0])
        s_boundary = np.array([-2.0, 0.0])
        expected = min(np.linalg.norm(s_boundary + mu * np.array([1.0, -1.0])) for mu in np.linspace(0.0, 4.0, 20001))
        self.assertAlmostEqual(soc_oracle_residual(boundary_theta, s_boundary), expected, places=5)

        apex_theta = np.array([0.0, 0.0])
        s_apex = np.array([1.0, -2.0])
        self.assertGreater(soc_oracle_residual(apex_theta, s_apex), 0.0)

        with self.assertRaises(ValueError):
            soc_oracle_residual(np.array([2.0, 1.0]), np.array([0.0, 0.0]))


class OracleSafePrefixSmokeTests(unittest.TestCase):
    def test_svm_certified_mode_smoke(self):
        from pafo_dro.kernels import svm

        X = np.array([[2.0, 0.0], [1.0, 0.2], [-1.5, 0.1], [-2.0, -0.2], [0.3, 1.0], [-0.2, -1.0]])
        y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
        _, _, T, _, stats = svm.p2l_projected_trust_region_batch_polished_T_only(
            X,
            y,
            kappa=0.5,
            rho=0.01,
            tau=0.05,
            max_add=6,
            K_inner=2,
            eta0=0.05,
            do_polish=False,
            polish_steps=0,
            bootstrap_batch=2,
            bootstrap_outer_iters=1,
            bootstrap_min_T=2,
            pafo_batching="oracle_residual_budget_safe_prefix",
            residual_budget_target_fraction=10.0,
            J_max=2,
            residual_check_every=1,
            stop_rule="max",
        )
        self.assertGreaterEqual(T.size, 1)
        self.assertTrue(hasattr(stats, "adaptive_trace"))

    def test_logistic_certified_mode_smoke(self):
        from pafo_dro.kernels import logistic

        X = np.array([[2.0, 0.0], [1.0, 0.2], [-1.5, 0.1], [-2.0, -0.2], [0.3, 1.0], [-0.2, -1.0]])
        y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
        _, _, T, _, stats = logistic.p2l_projected_trust_region_logistic(
            X,
            y,
            kappa=0.5,
            rho=0.01,
            tau=0.05,
            max_add=6,
            K_inner=2,
            eta0=0.05,
            final_polish_steps=0,
            ray_polish=False,
            warm_start_mode="zero",
            bootstrap_batch=2,
            pafo_batching="oracle_residual_budget_safe_prefix",
            residual_budget_target_fraction=10.0,
            J_max=2,
            residual_check_every=1,
            stop_rule="max",
        )
        self.assertGreaterEqual(T.size, 1)
        self.assertTrue(hasattr(stats, "adaptive_trace"))

    def test_logistic_tau_above_log2_still_has_fixed_initial_set(self):
        from pafo_dro.kernels import logistic

        X = np.array([[2.0, 0.0], [1.0, 0.2], [-1.5, 0.1], [-2.0, -0.2], [0.3, 1.0], [-0.2, -1.0]])
        y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
        _, _, T, _, stats = logistic.p2l_projected_trust_region_logistic(
            X,
            y,
            kappa=0.5,
            rho=0.01,
            tau=0.70,
            max_add=6,
            K_inner=1,
            eta0=0.05,
            final_polish_steps=0,
            ray_polish=False,
            warm_start_mode="zero",
            pafo_batching="oracle_residual_budget_safe_prefix",
            oracle_safe_initial_selected_size=2,
            oracle_safe_residual_policy="correction_target_plus_growth",
            oracle_safe_correction_residual_fraction=1.0,
            oracle_safe_target_growth_batch=1,
            J_max=1,
            residual_check_every=1,
            stop_rule="max",
        )
        self.assertGreaterEqual(T.size, 2)
        self.assertNotEqual(getattr(stats, "termination_reason", ""), "empty_active_set")

    def test_svm_tight_correction_target_runs_inner_steps_before_growth(self):
        from pafo_dro.kernels import svm

        X = np.array([[2.0, 0.0], [1.0, 0.2], [-1.5, 0.1], [-2.0, -0.2], [0.3, 1.0], [-0.2, -1.0]])
        y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
        _, _, T, _, stats = svm.p2l_projected_trust_region_batch_polished_T_only(
            X,
            y,
            kappa=0.5,
            rho=0.01,
            tau=0.05,
            max_add=6,
            K_inner=1,
            eta0=0.05,
            inner_batch_size=2,
            do_polish=False,
            polish_steps=0,
            pafo_batching="oracle_residual_budget_safe_prefix",
            oracle_safe_initial_selected_size=2,
            oracle_safe_residual_policy="correction_target_plus_growth",
            oracle_safe_correction_residual_fraction=0.01,
            oracle_safe_target_growth_batch=1,
            J_max=4,
            residual_check_every=1,
            stop_rule="max",
        )
        self.assertGreaterEqual(T.size, 2)
        self.assertGreaterEqual(getattr(stats, "avg_inner_steps", 0.0), 1.0)

    def test_regression_certified_modes_smoke(self):
        from pafo_dro.kernels import eps_regression, huber_regression

        X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=float)
        y = np.array([0.0, 1.1, 1.9, 3.2, 4.1, 5.2], dtype=float)
        for module, delta in ((huber_regression, 1.0), (eps_regression, 0.2)):
            beta, bias, T, obj, stats = module.p2l_gradient_trust_region_score(
                X,
                y,
                rho=0.01,
                delta=delta,
                tau_score=0.01,
                max_add=6,
                K_inner=2,
                step_scale=0.1,
                inner_batch_size=2,
                final_polish_steps=0,
                warm_start_mode="zero",
                bootstrap_batch=2,
                bootstrap_outer_iters=1,
                bootstrap_min_T=2,
                pafo_batching="oracle_residual_budget_safe_prefix",
                residual_budget_target_fraction=10.0,
                J_max=2,
                residual_check_every=1,
                stop_rule="max",
            )
            self.assertTrue(np.isfinite(obj))
            self.assertGreaterEqual(T.size, 1)
            self.assertTrue(hasattr(stats, "adaptive_trace"))

    def test_regression_tight_correction_target_runs_inner_steps(self):
        from pafo_dro.kernels import huber_regression

        X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=float)
        y = np.array([0.0, 1.1, 1.9, 3.2, 4.1, 5.2], dtype=float)
        _, _, T, _, stats = huber_regression.p2l_gradient_trust_region_score(
            X,
            y,
            rho=0.01,
            delta=1.0,
            tau_score=0.01,
            max_add=6,
            K_inner=1,
            step_scale=0.1,
            inner_batch_size=2,
            final_polish_steps=0,
            warm_start_mode="zero",
            pafo_batching="oracle_residual_budget_safe_prefix",
            oracle_safe_initial_selected_size=2,
            oracle_safe_residual_policy="correction_target_plus_growth",
            oracle_safe_correction_residual_fraction=0.01,
            oracle_safe_target_growth_batch=1,
            J_max=4,
            residual_check_every=1,
            stop_rule="max",
        )
        self.assertGreaterEqual(T.size, 2)
        self.assertGreaterEqual(getattr(stats, "avg_inner_steps", 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
