import unittest

import cvxpy as cp
import numpy as np

from pafo_dro.methods.proximal_bundle import (
    CallbackBundleTask,
    BundleState,
    ProximalBundleConfig,
    SelectedObjectiveEvaluation,
    make_bundle_cut,
    project_simplex,
    solve_bundle_master_projected_gradient,
    solve_selected_with_proximal_bundle,
)


class MeanQuadraticTask:
    def __init__(self, centers: np.ndarray):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.dimension = self.centers.shape[1]

    def evaluate_selected_objective(self, theta: np.ndarray, selected_indices: np.ndarray) -> SelectedObjectiveEvaluation:
        theta = self.project(theta)
        z = self.centers[np.asarray(selected_indices, dtype=int)]
        diffs = theta[None, :] - z
        losses = 0.5 * np.sum(diffs * diffs, axis=1)
        loss_grad = np.mean(diffs, axis=0)
        return SelectedObjectiveEvaluation(
            theta=theta,
            objective_value=float(np.mean(losses)),
            full_subgradient=loss_grad,
            regularizer_value=0.0,
            regularizer_subgradient=np.zeros(self.dimension),
            mean_selected_loss=float(np.mean(losses)),
            mean_selected_loss_subgradient=loss_grad,
        )

    def evaluate_mean_loss_components(self, theta: np.ndarray, indices: np.ndarray):
        ev = self.evaluate_selected_objective(theta, indices)
        return ev.mean_selected_loss, ev.mean_selected_loss_subgradient

    def project(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta, dtype=np.float64).reshape(self.dimension)

    def oracle_residual(self, theta: np.ndarray, selected_indices: np.ndarray) -> float:
        ev = self.evaluate_selected_objective(theta, selected_indices)
        return float(np.linalg.norm(ev.full_subgradient))


class ProximalBundleTests(unittest.TestCase):
    def test_project_simplex_known_cases(self):
        np.testing.assert_allclose(project_simplex(np.array([0.2, 0.3, 0.5])), [0.2, 0.3, 0.5])
        np.testing.assert_allclose(project_simplex(np.array([-1.0, 2.0, 0.0])), [0.0, 1.0, 0.0])
        out = project_simplex(np.array([3.0, 1.0, -2.0]))
        self.assertAlmostEqual(float(out.sum()), 1.0)
        self.assertTrue(np.all(out >= 0.0))

    def test_master_matches_cvxpy_epigraph_problem(self):
        task = MeanQuadraticTask(np.array([[0.0, 0.0]]))
        cuts = []
        for i, point in enumerate((np.array([0.0, 0.0]), np.array([1.0, -1.0]), np.array([-0.5, 0.5]))):
            ev = task.evaluate_selected_objective(point, np.array([0]))
            cuts.append(make_bundle_cut(ev, cut_id=i, selected_size=1, selected_version=1, creation_order=i, is_current_centre_cut=i == 0))
        centre = np.array([0.25, -0.25])
        config = ProximalBundleConfig(proximal_eta=0.7, master_gap_abs_tol=1e-7, master_gap_rel_tol=1e-7, master_dual_kkt_tol=1e-6, master_max_iterations=2000)
        result = solve_bundle_master_projected_gradient(centre, cuts, task, config)

        theta = cp.Variable(2)
        t = cp.Variable()
        constraints = [t >= cut.intercept + cut.full_subgradient @ theta for cut in cuts]
        prob = cp.Problem(cp.Minimize(t + cp.sum_squares(theta - centre) / (2.0 * config.proximal_eta)), constraints)
        prob.solve(solver="CLARABEL")

        self.assertEqual(result.status, "master_solved")
        self.assertLess(result.primal_dual_gap, 5e-5)
        self.assertAlmostEqual(result.primal_value, float(prob.value), places=4)
        np.testing.assert_allclose(result.primal_candidate, np.asarray(theta.value).reshape(-1), atol=5e-4)

    def test_transport_refreshes_cut_values_and_gradients(self):
        task = MeanQuadraticTask(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]))
        config = ProximalBundleConfig(max_bundle_iterations=0)
        initial = np.array([0, 1])
        correction = solve_selected_with_proximal_bundle(task, initial, np.array([0.5, 0.0]), None, 10.0, config)
        state = correction.bundle_state
        grown = np.array([0, 1, 2])
        correction2 = solve_selected_with_proximal_bundle(task, grown, state.serious_centre, state, 10.0, config)
        for cut in correction2.bundle_state.cuts:
            ev = task.evaluate_selected_objective(cut.point, grown)
            self.assertAlmostEqual(cut.objective_value, ev.objective_value, places=10)
            np.testing.assert_allclose(cut.full_subgradient, ev.full_subgradient, atol=1e-10)

    def test_correction_success_uses_oracle_residual_gate(self):
        task = MeanQuadraticTask(np.array([[1.0, 0.0], [1.0, 0.0]]))
        config = ProximalBundleConfig(proximal_eta=1.0, max_bundle_iterations=15, master_max_iterations=500)
        correction = solve_selected_with_proximal_bundle(task, np.array([0, 1]), np.array([0.0, 0.0]), None, 1e-5, config)
        self.assertEqual(correction.status, "correction_target_satisfied")
        self.assertLessEqual(correction.oracle_residual_final, 1e-5)
        np.testing.assert_allclose(correction.theta, [1.0, 0.0], atol=1e-4)

    def test_failure_does_not_report_success_when_oracle_gate_unmet(self):
        task = MeanQuadraticTask(np.array([[1.0, 0.0], [1.0, 0.0]]))
        config = ProximalBundleConfig(proximal_eta=1.0, max_bundle_iterations=0)
        correction = solve_selected_with_proximal_bundle(task, np.array([0, 1]), np.array([0.0, 0.0]), None, 1e-9, config)
        self.assertNotEqual(correction.status, "correction_target_satisfied")
        self.assertGreater(correction.oracle_residual_final, 1e-9)


if __name__ == "__main__":
    unittest.main()
