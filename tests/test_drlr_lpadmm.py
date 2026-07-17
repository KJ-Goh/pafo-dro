from __future__ import annotations

import numpy as np
import cvxpy as cp

from pafo_dro.optimization.drlr_lpadmm.config import DRLRTheoremConfig
from pafo_dro.optimization.drlr_lpadmm.beta_trust_region import solve_l2_trust_region
from pafo_dro.optimization.drlr_lpadmm.conjugate import psi_conjugate
from pafo_dro.optimization.drlr_lpadmm.dual_certificate import fixed_lambda_certificate
from pafo_dro.optimization.drlr_lpadmm.lpadmm import solve_fixed_lambda_lpadmm
from pafo_dro.optimization.drlr_lpadmm.lpadmm import _mu_update
from pafo_dro.optimization.drlr_lpadmm.outer_certified import solve_drlr_certified
from pafo_dro.optimization.drlr_lpadmm.objective import direct_inner_objective, grad_f, psi_values, robust_objective, signed_design, split_objective
from pafo_dro.kernels import logistic as logistic_kernel
from pafo_dro.datasets.base import DatasetBundle
from pafo_dro.models import get_model


def test_objective_identity() -> None:
    rng = np.random.default_rng(0)
    m = rng.normal(size=100)
    lam = 0.7
    kappa = 0.5
    left = np.logaddexp(0.0, -m) + np.maximum(m - lam * kappa, 0.0)
    right = np.maximum(np.logaddexp(0.0, -m), np.logaddexp(0.0, m) - lam * kappa)
    np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)


def test_split_identity() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4))
    y = rng.choice([-1.0, 1.0], size=30)
    beta = rng.normal(size=4)
    A = signed_design(X, y)
    b = 0.3
    np.testing.assert_allclose(split_objective(A @ beta, b), float(np.mean(psi_values(A @ beta, b))), rtol=1e-12)


def test_beta_trust_region_feasible() -> None:
    rng = np.random.default_rng(2)
    A = rng.normal(size=(20, 3))
    c = rng.normal(size=20)
    res = solve_l2_trust_region(A, c, 0.25)
    assert np.linalg.norm(res.beta) <= 0.25 + 1e-7
    assert res.stationarity_residual < 1e-5


def test_conjugate_finite_on_domain() -> None:
    s = np.linspace(-1.0, 1.0, 101)
    vals = psi_conjugate(s, 0.4)
    assert np.all(np.isfinite(vals))
    assert np.isinf(psi_conjugate(np.array([-1.1, 1.1]), 0.4)).all()


def test_conjugate_matches_grid_supremum() -> None:
    t = np.linspace(-20.0, 20.0, 20001)
    b = 0.4
    for s in [-0.8, -0.2, 0.2, 0.8]:
        grid = np.max(s * t - psi_values(t, b))
        closed = float(psi_conjugate(np.array([s]), b)[0])
        assert abs(grid - closed) < 2.0e-3


def test_mu_update_matches_scalar_grid_minimizer() -> None:
    A_beta = np.array([0.2])
    mu_old = np.array([-0.1])
    w_old = np.array([0.03])
    b = 0.25
    rho = 0.7
    closed = float(_mu_update(A_beta, mu_old, w_old, b, rho)[0])
    grid = np.linspace(closed - 0.1, closed + 0.1, 20001)
    grad = grad_f(mu_old)[0]
    vals = grad * (grid - mu_old[0]) + 0.5 * abs(grid - b) + 0.5 * rho * (A_beta[0] - grid - w_old[0] / rho) ** 2
    assert abs(closed - float(grid[np.argmin(vals)])) < 2.0e-5


def test_weak_duality_after_lpadmm() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(25, 5))
    y = rng.choice([-1.0, 1.0], size=25)
    A = signed_design(X, y)
    res = solve_fixed_lambda_lpadmm(
        A,
        0.8,
        0.5,
        rho_admm_initial=0.02,
        penalty_growth=1.0,
        max_iterations=50,
        tol_primal=1e-5,
        tol_dual=1e-5,
        tol_objective=1e-8,
        tol_beta_kkt=1e-6,
        theorem_mode=True,
        use_average=True,
    )
    cert = fixed_lambda_certificate(A, res.beta, res.w, 0.8, 0.5)
    assert cert.dual_lower <= cert.primal_upper + 1e-8


def test_adaptive_mode_does_not_claim_paper_theorem() -> None:
    rng = np.random.default_rng(33)
    A = rng.normal(size=(12, 3))
    res = solve_fixed_lambda_lpadmm(
        A,
        0.5,
        0.5,
        rho_admm_initial=0.02,
        penalty_growth=1.04,
        max_iterations=10,
        tol_primal=1.0,
        tol_dual=1.0,
        tol_objective=1.0,
        tol_beta_kkt=1.0,
        theorem_mode=True,
        use_average=True,
    )
    assert not res.paper_native_inner_theorem_valid


def test_objective_parity_with_pafo_logistic_evaluator() -> None:
    rng = np.random.default_rng(34)
    X = rng.normal(size=(30, 4))
    y = rng.choice([-1.0, 1.0], size=30)
    beta = rng.normal(size=4)
    lam = max(float(np.linalg.norm(beta)) + 0.1, 0.2)
    rho = 0.01
    kappa = 0.5
    A = signed_design(X, y)
    assert abs(robust_objective(A, beta, lam, kappa, rho) - logistic_kernel.logistic_dro_objective(X, y, beta, lam, kappa, rho)) < 1e-12


def test_non_logistic_adapter_fails_closed() -> None:
    data = DatasetBundle(
        name="tiny_svm",
        task="classification",
        X_train=np.zeros((2, 2)),
        y_train=np.array([-1.0, 1.0]),
        X_test=np.zeros((1, 2)),
        y_test=np.array([1.0]),
    )
    cfg = {"model": {"name": "svm", "kappa": 0.5}, "solver": {}, "experiment": {"seed": 0}, "hyperparameters": {}}
    row = get_model("svm").run_method("DRLR-LPADMM", data, 0.01, cfg)
    assert row["drlr_status"] == "not_applicable_model_specific"
    assert not row["drlr_valid"]


def test_fixed_lambda_certificate_encloses_cvxpy_optimum() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(12, 3))
    y = rng.choice([-1.0, 1.0], size=12)
    A = signed_design(X, y)
    lam = 0.6
    kappa = 0.5
    res = solve_fixed_lambda_lpadmm(
        A,
        lam,
        kappa,
        rho_admm_initial=0.05,
        penalty_growth=1.0,
        max_iterations=120,
        tol_primal=1e-6,
        tol_dual=1e-6,
        tol_objective=1e-9,
        tol_beta_kkt=1e-7,
        theorem_mode=True,
        use_average=True,
    )
    beta = cp.Variable(A.shape[1])
    mu = A @ beta
    prob = cp.Problem(cp.Minimize(cp.sum(cp.maximum(cp.logistic(-mu), cp.logistic(mu) - lam * kappa)) / A.shape[0]), [cp.norm(beta, 2) <= lam])
    prob.solve(solver="CLARABEL")
    assert res.certificate.dual_lower <= float(prob.value) + 1e-5
    assert float(prob.value) <= res.certificate.primal_upper + 1e-4


def test_outer_certificate_encloses_cvxpy_full_optimum() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(10, 2))
    y = rng.choice([-1.0, 1.0], size=10)
    rho = 0.05
    kappa = 0.5
    cfg = DRLRTheoremConfig(max_inner_iterations=80, target_full_gap=0.8, max_outer_intervals=8)
    result = solve_drlr_certified(X, y, rho_w=rho, kappa_label=kappa, config=cfg)
    beta = cp.Variable(X.shape[1])
    lam = cp.Variable(nonneg=True)
    margin = cp.multiply(y, X @ beta)
    prob = cp.Problem(
        cp.Minimize(rho * lam + cp.sum(cp.maximum(cp.logistic(-margin), cp.logistic(margin) - kappa * lam)) / X.shape[0]),
        [cp.norm(beta, 2) <= lam],
    )
    prob.solve(solver="CLARABEL")
    assert result.robust_objective_lower <= float(prob.value) + 1e-5
    assert float(prob.value) <= result.robust_objective_upper + 1e-3
