from __future__ import annotations

import unittest

import numpy as np

from pafo_dro.certificate.confidence import ConfidencePlan
from pafo_dro.certificate.capabilities import capability_for_model
from pafo_dro.certificate.data_protocol import SupportManifest
from pafo_dro.certificate.gao_theorem import (
    bounded_support_t1_constant,
    classification_loss_lipschitz_bound,
    classification_score_parameter_envelope,
    gao_t_from_delta,
    log_covering_number,
)
from pafo_dro.certificate.mro_theorem import (
    deterministic_support_base_radius,
    exact_cluster_distortion,
    missing_base_radius_result,
    mro_total_radius,
)
from pafo_dro.certificate.parameter_domain import parameter_domain_manifest
from pafo_dro.certificate.pafo_bound import p2l_epsilon_bar
from pafo_dro.certificate.ramp import ramp_lipschitz, ramp_values


class CertificateUtilityTests(unittest.TestCase):
    def test_ramp_dominates_indicator_and_has_expected_slope(self) -> None:
        tau = 1.0
        gamma = 0.25
        values = np.array([0.5, 0.75, 0.875, 1.0, 1.5])
        ramp = ramp_values(values, tau, gamma)
        indicator = values > tau
        self.assertTrue(np.all(ramp >= indicator.astype(float)))
        self.assertAlmostEqual(ramp[2], 0.5)
        self.assertAlmostEqual(ramp_lipschitz(gamma), 4.0)

    def test_confidence_plan_bonferroni(self) -> None:
        plan = ConfidencePlan(total_delta=0.05, mode="bonferroni", num_claims=5)
        self.assertAlmostEqual(plan.effective_delta(), 0.01)
        self.assertAlmostEqual(plan.confidence(), 0.99)

    def test_p2l_bound_monotone_in_selected_size(self) -> None:
        vals = [p2l_epsilon_bar(k, 20, 0.05) for k in range(0, 21)]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(vals, vals[1:])))
        self.assertEqual(vals[-1], 1.0)

    def test_gao_t1_and_confidence_conversion(self) -> None:
        support = SupportManifest(
            dimension=2,
            lower=np.array([-1.0, -1.0]),
            upper=np.array([1.0, 1.0]),
            norm="l2",
            diameter=float(np.sqrt(8.0)),
            feature_radius=1.0,
            joint_radius=float(np.sqrt(2.0)),
            transform_description="unit box",
        )
        self.assertAlmostEqual(bounded_support_t1_constant(support), 16.0)
        t = gao_t_from_delta(100, 0.05)
        self.assertAlmostEqual(1.0 - 1.0 / 100.0 - np.exp(-t), 0.95)
        with self.assertRaises(ValueError):
            gao_t_from_delta(100, 0.01)
        self.assertGreater(log_covering_number(3, 2.0, 100), 0.0)

    def test_mro_distortion_and_deterministic_base_radius(self) -> None:
        Z = np.array([[0.0], [2.0], [4.0]])
        centers = np.array([[2.0]])
        labels = np.array([0, 0, 0])
        distortion = exact_cluster_distortion(Z, centers, labels, p=1.0)
        self.assertAlmostEqual(distortion.eta_p, 4.0 / 3.0)
        support = SupportManifest(
            dimension=1,
            lower=np.array([0.0]),
            upper=np.array([4.0]),
            norm="l2",
            diameter=4.0,
            feature_radius=4.0,
            joint_radius=4.0,
            transform_description="interval",
        )
        base = deterministic_support_base_radius(support, 0.05)
        self.assertTrue(base.valid)
        self.assertAlmostEqual(base.radius, 4.0)
        self.assertEqual(base.backend, "bounded_support_deterministic_containment")
        self.assertAlmostEqual(mro_total_radius(base, distortion), 4.0 + 4.0 / 3.0)

    def test_missing_base_radius_fail_closed(self) -> None:
        Z = np.array([[0.0], [2.0], [4.0]])
        centers = np.array([[2.0]])
        labels = np.array([0, 0, 0])
        distortion = exact_cluster_distortion(Z, centers, labels, p=1.0)
        result = missing_base_radius_result("event", distortion)
        self.assertFalse(result.valid)
        self.assertIsNone(result.value)
        self.assertIn("no certified backend", result.failure_reason)

    def test_classification_capabilities_reject_original_mro_but_support_gao(self) -> None:
        svm = capability_for_model("svm")
        self.assertIn("unsupported", svm.mro_theorem)
        self.assertIn("supported", svm.gao_theorem)
        logistic = capability_for_model("logistic")
        self.assertIn("unsupported", logistic.mro_theorem)
        self.assertIn("supported", logistic.gao_theorem)

    def test_classification_gao_metric_constants(self) -> None:
        self.assertAlmostEqual(classification_loss_lipschitz_bound(2.0, 3.0, 4.0), 3.0)
        self.assertAlmostEqual(classification_loss_lipschitz_bound(2.0, 3.0, 12.0), 2.0)
        self.assertAlmostEqual(classification_score_parameter_envelope(3.0, 4.0), 5.0)
        with self.assertRaises(ValueError):
            classification_loss_lipschitz_bound(1.0, 1.0, 0.0)

    def test_parameter_domain_manifest_boundary_audit(self) -> None:
        inside = parameter_domain_manifest(
            parameter_dimension=2,
            parameter_radius=2.0,
            lambda_cap=None,
            theta=np.array([1.0, 1.0]),
        )
        self.assertFalse(inside.boundary_hit)
        self.assertAlmostEqual(inside.theta_norm, np.sqrt(2.0))
        boundary = parameter_domain_manifest(
            parameter_dimension=2,
            parameter_radius=np.sqrt(2.0),
            lambda_cap=10.0,
            theta=np.array([1.0, 1.0]),
        )
        self.assertTrue(boundary.boundary_hit)
        self.assertEqual(boundary.lambda_cap, 10.0)


if __name__ == "__main__":
    unittest.main()
