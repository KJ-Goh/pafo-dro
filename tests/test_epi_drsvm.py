from __future__ import annotations

import numpy as np

from pafo_dro.datasets.base import DatasetBundle
from pafo_dro.kernels import svm as svm_kernel
from pafo_dro.models import get_model
from pafo_dro.optimization.epi_drsvm.dual_certificate import cheap_dual_certificate
from pafo_dro.optimization.epi_drsvm.objective import component_subgradient, drsvm_objective
from pafo_dro.optimization.epi_drsvm.soc_projection import project_soc, soc_feasibility_residual
from pafo_dro.optimization.epi_drsvm.theorem_bound import generic_rate_bound, harmonic_sums, optimized_gamma


def test_epi_objective_matches_pafo_svm() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 5))
    y = rng.choice([-1.0, 1.0], size=20)
    w = rng.normal(size=5)
    lam = float(np.linalg.norm(w) + 0.5)
    rho = 0.01
    kappa = 0.5
    assert abs(drsvm_objective(X, y, w, lam, rho_w=rho, kappa_label=kappa) - svm_kernel.dro_objective_value(X, y, w, lam, kappa, rho)) < 1e-12


def test_soc_projection_feasible_and_idempotent() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        u = rng.normal(size=4)
        t = float(rng.normal())
        w, lam = project_soc(u, t)
        assert soc_feasibility_residual(w, lam) <= 1e-10
        w2, lam2 = project_soc(w, lam)
        np.testing.assert_allclose(w, w2, atol=1e-12)
        assert abs(lam - lam2) <= 1e-12


def test_subgradient_directional_inequality() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=4)
    w = rng.normal(size=4)
    lam = float(np.linalg.norm(w) + 1.0)
    gw, gl, _ = component_subgradient(z, w, lam, rho_w=0.01, kappa_label=0.5, tie_tolerance=1e-12)
    direction_w = rng.normal(size=4)
    direction_l = float(rng.normal())
    eps = 1e-6
    def f(ww, ll):
        zw = float(np.dot(z, ww))
        return 0.01 * ll + max(0.0, 1.0 - zw, 1.0 + zw - 0.5 * ll)
    fd = (f(w + eps * direction_w, lam + eps * direction_l) - f(w, lam)) / eps
    sub = float(np.dot(gw, direction_w) + gl * direction_l)
    assert fd >= sub - 1e-4


def test_generic_bound_optimized_gamma_algebra() -> None:
    rho = 0.02
    L = 3.0
    K = 11
    bound, gamma = generic_rate_bound(rho, L, K, None)
    S, H = harmonic_sums(K)
    assert abs(gamma - optimized_gamma(rho, L, K)) < 1e-12
    assert abs(bound - 2.0 * L * np.sqrt(H) / (rho * S)) < 1e-12


def test_cheap_dual_weak_duality() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(25, 4))
    y = rng.choice([-1.0, 1.0], size=25)
    w = rng.normal(size=4)
    lam = float(np.linalg.norm(w) + 0.25)
    cert = cheap_dual_certificate(X, y, w, lam, rho_w=0.05, kappa_label=0.5)
    assert cert.cheap_dual_lower_bound <= cert.primal_upper + 1e-10
    assert cert.feasibility_residual <= 1e-8


def test_non_svm_adapter_fails_closed_for_epi() -> None:
    data = DatasetBundle(
        name="tiny_logistic",
        task="classification",
        X_train=np.zeros((2, 2)),
        y_train=np.array([-1.0, 1.0]),
        X_test=np.zeros((1, 2)),
        y_test=np.array([1.0]),
    )
    cfg = {"model": {"name": "logistic", "kappa": 0.5}, "solver": {}, "experiment": {"seed": 0}, "hyperparameters": {}}
    row = get_model("logistic").run_method("EPI-IPPA-L2", data, 0.01, cfg)
    assert row["epi_status"] == "not_applicable_model_specific"
    assert not row["epi_valid"]

