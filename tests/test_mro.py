from __future__ import annotations

import unittest

import numpy as np

from pafo_dro.baselines import mro


class MRORepresentationTests(unittest.TestCase):
    def test_signed_feature_representation(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.25]])
        y = np.array([1.0, -1.0, 1.0])
        signed = mro.signed_feature_representation(X, y)
        np.testing.assert_allclose(signed, y[:, None] * X)
        self.assertEqual(signed.shape, X.shape)

    def test_joint_xy_representation(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, -1.0]])
        y = np.array([0.5, -0.25])
        Z = mro.joint_xy_representation(X, y)
        np.testing.assert_allclose(Z[:, :-1], X)
        np.testing.assert_allclose(Z[:, -1], y)
        self.assertEqual(Z.shape, (2, 3))

    def test_signed_svm_objective_matches_original_margin_form(self) -> None:
        X = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
        y = np.array([1.0, -1.0, 1.0])
        w = np.array([0.25, -0.75])
        lam = 1.2
        kappa = 0.5
        rho = 0.01
        A = mro.signed_feature_representation(X, y)
        signed_obj = mro.svm_signed_weighted_objective(A, np.full(3, 1.0 / 3.0), w, lam, kappa, rho)
        margins = y * (X @ w)
        losses = np.maximum(0.0, np.maximum(1.0 - margins, 1.0 + margins - kappa * lam))
        original_obj = rho * lam + float(np.mean(losses))
        self.assertAlmostEqual(signed_obj, original_obj)

    def test_signed_logistic_objective_matches_original_margin_form(self) -> None:
        X = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
        y = np.array([1.0, -1.0, 1.0])
        w = np.array([0.25, -0.75])
        lam = 1.2
        kappa = 0.5
        rho = 0.01
        A = mro.signed_feature_representation(X, y)
        signed_obj = mro.logistic_signed_weighted_objective(A, np.full(3, 1.0 / 3.0), w, lam, kappa, rho)
        margins = y * (X @ w)
        losses = np.maximum(np.logaddexp(0.0, -margins), np.logaddexp(0.0, margins) - kappa * lam)
        original_obj = rho * lam + float(np.mean(losses))
        self.assertAlmostEqual(signed_obj, original_obj)


class MROClusteringTests(unittest.TestCase):
    def test_full_bypass_weights_and_distortion(self) -> None:
        Z = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]])
        cluster = mro.mro_cluster_data(Z, K=Z.shape[0], seed=0, representation="joint_xy")
        np.testing.assert_allclose(cluster.centers, Z)
        np.testing.assert_allclose(cluster.weights, np.full(Z.shape[0], 1.0 / Z.shape[0]))
        self.assertAlmostEqual(float(np.sum(cluster.weights)), 1.0)
        distortion = mro.compute_mro_distortion(Z, cluster.centers, cluster.labels, p=2.0)
        self.assertEqual(distortion.eta_p, 0.0)
        self.assertEqual(distortion.eta_root, 0.0)

    def test_single_cluster_distortion_matches_mean_powered_distance(self) -> None:
        Z = np.array([[0.0], [2.0], [4.0]])
        centroids = np.array([[2.0]])
        assignments = np.array([0, 0, 0])
        distortion = mro.compute_mro_distortion(Z, centroids, assignments, p=2.0)
        self.assertAlmostEqual(distortion.eta_p, (4.0 + 0.0 + 4.0) / 3.0)
        self.assertAlmostEqual(distortion.eta_root, np.sqrt((8.0 / 3.0)))


class MROCertificateTests(unittest.TestCase):
    def test_ek_radius_decreases_with_n(self) -> None:
        cfg = mro.EKRadiusConfig(
            beta=0.05,
            p=1.0,
            dim=3,
            c1=2.0,
            c2=1.0,
            large_radius_tail_exponent=2.0,
            theorem_reference="unit test",
            constants_provenance="unit test constants",
            constants_theorem_valid=True,
        )
        small = mro.compute_ek_base_radius(100, cfg)
        large = mro.compute_ek_base_radius(1000, cfg)
        self.assertLessEqual(large.epsilon_base, small.epsilon_base)

    def test_invalid_constants_raise_in_strict_mode(self) -> None:
        cfg = mro.EKRadiusConfig(
            beta=0.05,
            p=1.0,
            dim=2,
            c1=2.0,
            c2=1.0,
            large_radius_tail_exponent=2.0,
            theorem_reference="unit test",
            constants_provenance="diagnostic constants",
            constants_theorem_valid=False,
            strict_theorem_mode=True,
        )
        with self.assertRaises(ValueError):
            mro.compute_ek_base_radius(10, cfg)

    def test_certificate_combination_epsilon_and_powered(self) -> None:
        distortion = mro.MRODistortionResult(
            eta_p=0.09,
            eta_root=0.3,
            p=2.0,
            n=10,
            k=3,
            dim=2,
            max_cluster_radius=1.0,
            mean_cluster_radius=0.3,
            weighted=False,
        )
        ek = mro.EKRadiusResult(
            epsilon_base=0.2,
            beta=0.05,
            p=2.0,
            dim=2,
            exponent_small_radius=2.0,
            exponent_large_radius=2.0,
            c1=2.0,
            c2=1.0,
            log_term=1.0,
            regime="small_radius",
            theorem_reference="unit test",
            constants_provenance="unit test constants",
            constants_theorem_valid=True,
            certificate_status="theorem_valid",
        )
        eps_cfg = mro.MROEKCertificateConfig(
            p=2.0,
            beta=0.05,
            radius_parameterization="epsilon",
            strict_theorem_mode=True,
        )
        powered_cfg = mro.MROEKCertificateConfig(
            p=2.0,
            beta=0.05,
            radius_parameterization="rho_powered",
            strict_theorem_mode=True,
        )
        eps = mro.compute_mro_ek_certificate(10, distortion, ek, eps_cfg)
        powered = mro.compute_mro_ek_certificate(10, distortion, ek, powered_cfg)
        self.assertAlmostEqual(eps.epsilon_mro_cert, 0.5)
        self.assertAlmostEqual(eps.rho_mro_cert, 0.5)
        self.assertAlmostEqual(powered.rho_mro_cert, 0.25)


if __name__ == "__main__":
    unittest.main()
