from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np


class BundleImplementationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SelectedObjectiveEvaluation:
    theta: np.ndarray
    objective_value: float
    full_subgradient: np.ndarray
    regularizer_value: float
    regularizer_subgradient: np.ndarray
    mean_selected_loss: float
    mean_selected_loss_subgradient: np.ndarray


class ProximalBundleTask(Protocol):
    dimension: int

    def evaluate_selected_objective(
        self,
        theta: np.ndarray,
        selected_indices: np.ndarray,
    ) -> SelectedObjectiveEvaluation:
        ...

    def evaluate_mean_loss_components(
        self,
        theta: np.ndarray,
        indices: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        ...

    def project(self, theta: np.ndarray) -> np.ndarray:
        ...

    def oracle_residual(
        self,
        theta: np.ndarray,
        selected_indices: np.ndarray,
    ) -> float:
        ...


@dataclass
class CallbackBundleTask:
    dimension: int
    evaluate_selected_objective_fn: Callable[[np.ndarray, np.ndarray], SelectedObjectiveEvaluation]
    evaluate_mean_loss_components_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]
    project_fn: Callable[[np.ndarray], np.ndarray]
    oracle_residual_fn: Callable[[np.ndarray, np.ndarray], float]

    def evaluate_selected_objective(self, theta: np.ndarray, selected_indices: np.ndarray) -> SelectedObjectiveEvaluation:
        return self.evaluate_selected_objective_fn(theta, selected_indices)

    def evaluate_mean_loss_components(self, theta: np.ndarray, indices: np.ndarray) -> tuple[float, np.ndarray]:
        return self.evaluate_mean_loss_components_fn(theta, indices)

    def project(self, theta: np.ndarray) -> np.ndarray:
        return self.project_fn(theta)

    def oracle_residual(self, theta: np.ndarray, selected_indices: np.ndarray) -> float:
        return self.oracle_residual_fn(theta, selected_indices)


@dataclass
class BundleCut:
    cut_id: int
    point: np.ndarray
    objective_value: float
    full_subgradient: np.ndarray
    intercept: float
    regularizer_value: float
    regularizer_subgradient: np.ndarray
    mean_selected_loss: float
    mean_selected_loss_subgradient: np.ndarray
    selected_size: int
    selected_version: int
    creation_order: int
    is_current_centre_cut: bool = False


@dataclass
class BundleState:
    selected_version: int
    selected_size: int
    serious_centre: np.ndarray
    centre_objective_value: float
    cuts: list[BundleCut]
    last_alpha_by_cut_id: dict[int, float] = field(default_factory=dict)
    next_cut_id: int = 0
    creation_counter: int = 0
    selected_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


@dataclass
class BundleMasterResult:
    status: str
    alpha: np.ndarray
    primal_candidate: np.ndarray
    primal_value: float
    dual_value: float
    primal_dual_gap: float
    dual_projected_gradient_residual: float
    model_value_at_candidate: float
    proximal_term: float
    iterations: int
    step_size: float


@dataclass
class ProximalBundleConfig:
    proximal_eta: float = 1.0
    serious_beta: float = 0.2
    bundle_memory_policy: str = "full"
    max_bundle_cuts: int | None = None
    max_bundle_iterations: int = 20
    master_step_scale: float = 1.0
    master_max_iterations: int = 250
    master_gap_abs_tol: float = 1e-5
    master_gap_rel_tol: float = 1e-5
    master_dual_kkt_tol: float = 1e-4
    feasibility_tolerance: float = 1e-8
    lower_model_tolerance: float = 1e-7
    gap_negative_tolerance: float = 1e-7
    predicted_reduction_tolerance: float = 1e-10
    stall_point_tolerance: float = 1e-9
    max_stalled_bundle_iterations: int = 3
    transport_bundle: bool = True

    @classmethod
    def from_dict(cls, data: dict | None) -> "ProximalBundleConfig":
        data = dict(data or {})
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class ProximalBundleCorrectionResult:
    status: str
    theta: np.ndarray
    bundle_state: BundleState
    oracle_residual_initial: float
    oracle_residual_final: float
    correction_target_epsilon: float
    bundle_iterations: int
    total_master_iterations: int
    serious_steps: int
    null_steps: int
    exact_selected_oracle_evaluations: int
    final_selected_objective: float
    last_master_gap: float
    last_model_error: float
    last_displacement_norm: float
    failure_reason: str | None
    trace_rows: list[dict] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)


def _as_float_array(x: np.ndarray, *, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if shape is not None and arr.shape != shape:
        raise BundleImplementationError(f"{name} has shape {arr.shape}, expected {shape}.")
    if not np.all(np.isfinite(arr)):
        raise BundleImplementationError(f"{name} contains non-finite values.")
    return arr


def validate_selected_evaluation(ev: SelectedObjectiveEvaluation, dim: int, *, tol: float = 1e-8) -> SelectedObjectiveEvaluation:
    theta = _as_float_array(ev.theta, name="theta", shape=(dim,))
    full = _as_float_array(ev.full_subgradient, name="full_subgradient", shape=(dim,))
    reg_g = _as_float_array(ev.regularizer_subgradient, name="regularizer_subgradient", shape=(dim,))
    loss_g = _as_float_array(ev.mean_selected_loss_subgradient, name="mean_selected_loss_subgradient", shape=(dim,))
    vals = [ev.objective_value, ev.regularizer_value, ev.mean_selected_loss]
    if not all(np.isfinite(float(v)) for v in vals):
        raise BundleImplementationError("selected objective evaluation contains non-finite scalar values.")
    if abs(float(ev.objective_value) - float(ev.regularizer_value) - float(ev.mean_selected_loss)) > tol * max(1.0, abs(float(ev.objective_value))):
        raise BundleImplementationError("selected objective decomposition is inconsistent.")
    if np.linalg.norm(full - reg_g - loss_g) > tol * max(1.0, np.linalg.norm(full)):
        raise BundleImplementationError("selected subgradient decomposition is inconsistent.")
    return SelectedObjectiveEvaluation(
        theta=theta.copy(),
        objective_value=float(ev.objective_value),
        full_subgradient=full.copy(),
        regularizer_value=float(ev.regularizer_value),
        regularizer_subgradient=reg_g.copy(),
        mean_selected_loss=float(ev.mean_selected_loss),
        mean_selected_loss_subgradient=loss_g.copy(),
    )


def project_simplex(v: np.ndarray, *, tolerance: float = 1e-12) -> np.ndarray:
    z = np.asarray(v, dtype=np.float64).reshape(-1)
    if z.size == 0:
        raise ValueError("Cannot project onto an empty simplex.")
    if z.size == 1:
        return np.array([1.0], dtype=np.float64)
    u = np.sort(z)[::-1]
    cssv = np.cumsum(u)
    rho_candidates = u - (cssv - 1.0) / np.arange(1, z.size + 1) > 0.0
    if not np.any(rho_candidates):
        theta = (cssv[-1] - 1.0) / float(z.size)
    else:
        rho = int(np.nonzero(rho_candidates)[0][-1])
        theta = (cssv[rho] - 1.0) / float(rho + 1)
    w = np.maximum(z - theta, 0.0)
    s = float(np.sum(w))
    if abs(s - 1.0) > tolerance:
        w = w / s
    return w.astype(np.float64)


def make_bundle_cut(
    ev: SelectedObjectiveEvaluation,
    *,
    cut_id: int,
    selected_size: int,
    selected_version: int,
    creation_order: int,
    is_current_centre_cut: bool,
) -> BundleCut:
    intercept = float(ev.objective_value - np.dot(ev.full_subgradient, ev.theta))
    cut = BundleCut(
        cut_id=int(cut_id),
        point=ev.theta.copy(),
        objective_value=float(ev.objective_value),
        full_subgradient=ev.full_subgradient.copy(),
        intercept=intercept,
        regularizer_value=float(ev.regularizer_value),
        regularizer_subgradient=ev.regularizer_subgradient.copy(),
        mean_selected_loss=float(ev.mean_selected_loss),
        mean_selected_loss_subgradient=ev.mean_selected_loss_subgradient.copy(),
        selected_size=int(selected_size),
        selected_version=int(selected_version),
        creation_order=int(creation_order),
        is_current_centre_cut=bool(is_current_centre_cut),
    )
    check = cut.objective_value - float(np.dot(cut.full_subgradient, cut.point))
    if abs(check - cut.intercept) > 1e-8 * max(1.0, abs(check)):
        raise BundleImplementationError("bundle cut intercept check failed.")
    return cut


def bundle_affine_values(theta: np.ndarray, cuts: Sequence[BundleCut]) -> np.ndarray:
    z = np.asarray(theta, dtype=np.float64).reshape(-1)
    return np.asarray([c.intercept + float(np.dot(c.full_subgradient, z)) for c in cuts], dtype=np.float64)


def bundle_model_value(theta: np.ndarray, cuts: Sequence[BundleCut]) -> float:
    if not cuts:
        raise BundleImplementationError("bundle model requested with no cuts.")
    return float(np.max(bundle_affine_values(theta, cuts)))


def _initialize_alpha(cuts: Sequence[BundleCut], previous: dict[int, float] | None) -> np.ndarray:
    if previous:
        alpha = np.asarray([float(previous.get(c.cut_id, 0.0)) for c in cuts], dtype=np.float64)
        if np.all(np.isfinite(alpha)) and float(np.sum(alpha)) > 1e-14 and np.all(alpha >= -1e-12):
            return project_simplex(alpha)
    return np.full(len(cuts), 1.0 / float(len(cuts)), dtype=np.float64)


def solve_bundle_master_projected_gradient(
    centre: np.ndarray,
    cuts: Sequence[BundleCut],
    task: ProximalBundleTask,
    config: ProximalBundleConfig,
    previous_alpha_by_cut_id: dict[int, float] | None = None,
) -> BundleMasterResult:
    if not cuts:
        raise BundleImplementationError("bundle master requires at least one cut.")
    c = np.asarray(centre, dtype=np.float64).reshape(-1)
    L = len(cuts)
    a = np.asarray([cut.intercept for cut in cuts], dtype=np.float64)
    G = np.column_stack([cut.full_subgradient for cut in cuts]).astype(np.float64)
    eta = float(config.proximal_eta)
    if eta <= 0.0:
        raise BundleImplementationError("proximal_eta must be positive.")
    alpha = _initialize_alpha(cuts, previous_alpha_by_cut_id)
    norm_G = float(np.linalg.norm(G, ord=2))
    Lq = eta * norm_G * norm_G
    if Lq <= 1e-24:
        alpha = np.zeros(L, dtype=np.float64)
        alpha[int(np.argmax(a))] = 1.0
        gamma = 1.0
    else:
        gamma = float(config.master_step_scale) / max(Lq, 1e-24)
    if not (0.0 < float(config.master_step_scale) <= 1.0):
        raise BundleImplementationError("master_step_scale must be in (0, 1].")

    status = "master_solve_failed"
    last = None
    for q in range(int(config.master_max_iterations) + 1):
        gbar = G @ alpha
        theta = task.project(c - eta * gbar)
        theta = _as_float_array(theta, name="master primal_candidate", shape=c.shape)
        affine = a + G.T @ theta
        model_value = float(np.max(affine))
        prox = float(np.dot(theta - c, theta - c) / (2.0 * eta))
        primal = float(model_value + prox)
        dual = float(np.dot(alpha, a) + np.dot(gbar, theta) + prox)
        gap = float(primal - dual)
        if gap < -float(config.gap_negative_tolerance):
            raise BundleImplementationError(f"materially negative master gap: {gap}")
        gap = max(0.0, gap)
        dual_grad = affine
        alpha_next = project_simplex(alpha + gamma * dual_grad)
        residual = float(np.linalg.norm(alpha - alpha_next) / max(gamma, 1e-24))
        last = (alpha.copy(), theta, primal, dual, gap, residual, model_value, prox, q, gamma)
        gap_tol = float(config.master_gap_abs_tol) + float(config.master_gap_rel_tol) * max(1.0, abs(primal), abs(dual))
        if gap <= gap_tol and residual <= float(config.master_dual_kkt_tol):
            status = "master_solved"
            break
        if Lq <= 1e-24:
            status = "master_solved"
            break
        alpha = alpha_next

    if last is None:
        return BundleMasterResult(
            status="invalid_master_state",
            alpha=alpha,
            primal_candidate=c.copy(),
            primal_value=float("nan"),
            dual_value=float("nan"),
            primal_dual_gap=float("nan"),
            dual_projected_gradient_residual=float("nan"),
            model_value_at_candidate=float("nan"),
            proximal_term=float("nan"),
            iterations=0,
            step_size=float("nan"),
        )
    alpha_last, theta, primal, dual, gap, residual, model_value, prox, iters, step_size = last
    return BundleMasterResult(
        status=status,
        alpha=alpha_last,
        primal_candidate=theta,
        primal_value=primal,
        dual_value=dual,
        primal_dual_gap=gap,
        dual_projected_gradient_residual=residual,
        model_value_at_candidate=model_value,
        proximal_term=prox,
        iterations=int(iters),
        step_size=float(step_size),
    )


def _append_cut(state: BundleState, ev: SelectedObjectiveEvaluation, *, is_centre: bool) -> BundleCut:
    if is_centre:
        for c in state.cuts:
            c.is_current_centre_cut = False
    cut = make_bundle_cut(
        ev,
        cut_id=state.next_cut_id,
        selected_size=state.selected_size,
        selected_version=state.selected_version,
        creation_order=state.creation_counter,
        is_current_centre_cut=is_centre,
    )
    state.next_cut_id += 1
    state.creation_counter += 1
    state.cuts.append(cut)
    return cut


def _ensure_centre_cut(task: ProximalBundleTask, state: BundleState, config: ProximalBundleConfig) -> int:
    centre = np.asarray(state.serious_centre, dtype=np.float64)
    for cut in state.cuts:
        if np.linalg.norm(cut.point - centre) <= float(config.stall_point_tolerance):
            ev = task.evaluate_selected_objective(centre, state.selected_indices)
            ev = validate_selected_evaluation(ev, task.dimension)
            if abs(cut.objective_value - ev.objective_value) <= float(config.lower_model_tolerance) * max(1.0, abs(ev.objective_value)):
                cut.is_current_centre_cut = True
                for other in state.cuts:
                    if other.cut_id != cut.cut_id:
                        other.is_current_centre_cut = False
                state.centre_objective_value = float(ev.objective_value)
                return 0
    ev = validate_selected_evaluation(task.evaluate_selected_objective(centre, state.selected_indices), task.dimension)
    state.centre_objective_value = float(ev.objective_value)
    _append_cut(state, ev, is_centre=True)
    return 1


def _refresh_bundle_for_selected_set(
    task: ProximalBundleTask,
    state: BundleState | None,
    inherited_theta: np.ndarray,
    selected_indices: np.ndarray,
    config: ProximalBundleConfig,
) -> tuple[BundleState, int, int]:
    selected_indices = np.asarray(selected_indices, dtype=int).reshape(-1)
    if selected_indices.size <= 0:
        raise BundleImplementationError("proximal bundle requires a nonempty selected set.")
    centre = task.project(np.asarray(inherited_theta, dtype=np.float64).reshape(-1))
    centre = _as_float_array(centre, name="inherited centre", shape=(task.dimension,))
    if state is None or not bool(config.transport_bundle):
        ev = validate_selected_evaluation(task.evaluate_selected_objective(centre, selected_indices), task.dimension)
        new_state = BundleState(
            selected_version=1 if state is None else state.selected_version + 1,
            selected_size=int(selected_indices.size),
            serious_centre=centre.copy(),
            centre_objective_value=float(ev.objective_value),
            cuts=[],
            selected_indices=selected_indices.copy(),
        )
        _append_cut(new_state, ev, is_centre=True)
        return new_state, 0, 0

    if state.selected_size == int(selected_indices.size) and np.array_equal(state.selected_indices, selected_indices):
        state.serious_centre = centre.copy()
        _ensure_centre_cut(task, state, config)
        return state, 0, 0

    old = set(np.asarray(state.selected_indices, dtype=int).tolist())
    new = set(selected_indices.tolist())
    if not old.issubset(new):
        raise BundleImplementationError("bundle transport requires monotone selected-set growth.")
    added = np.asarray([i for i in selected_indices if int(i) not in old], dtype=int)
    old_size = int(state.selected_size)
    new_size = int(selected_indices.size)
    if added.size <= 0:
        state.selected_indices = selected_indices.copy()
        state.selected_size = new_size
        _ensure_centre_cut(task, state, config)
        return state, 0, 0

    retained: list[BundleCut] = []
    alpha = float(added.size) / float(new_size)
    transport_evals = 0
    for cut in state.cuts:
        mean_added, grad_added = task.evaluate_mean_loss_components(cut.point, added)
        grad_added = _as_float_array(grad_added, name="transport added loss gradient", shape=(task.dimension,))
        mean_loss = (1.0 - alpha) * float(cut.mean_selected_loss) + alpha * float(mean_added)
        loss_grad = (1.0 - alpha) * cut.mean_selected_loss_subgradient + alpha * grad_added
        full_grad = cut.regularizer_subgradient + loss_grad
        obj = float(cut.regularizer_value + mean_loss)
        cut.mean_selected_loss = float(mean_loss)
        cut.mean_selected_loss_subgradient = loss_grad
        cut.full_subgradient = full_grad
        cut.objective_value = obj
        cut.intercept = float(obj - np.dot(full_grad, cut.point))
        cut.selected_size = new_size
        cut.selected_version = state.selected_version + 1
        cut.is_current_centre_cut = False
        retained.append(cut)
        transport_evals += 1
    state.cuts = retained
    state.selected_version += 1
    state.selected_size = new_size
    state.selected_indices = selected_indices.copy()
    state.serious_centre = centre.copy()
    ev = validate_selected_evaluation(task.evaluate_selected_objective(centre, selected_indices), task.dimension)
    state.centre_objective_value = float(ev.objective_value)
    _append_cut(state, ev, is_centre=True)
    return state, len(retained), transport_evals


def _apply_memory_policy(state: BundleState, config: ProximalBundleConfig) -> int:
    cap = config.max_bundle_cuts
    if cap is None or int(cap) <= 0 or len(state.cuts) <= int(cap):
        return 0
    policy = str(config.bundle_memory_policy or "full").lower()
    if policy == "full":
        raise BundleImplementationError("full bundle memory reached max_bundle_cuts.")
    if policy != "centre_plus_recent":
        raise BundleImplementationError(f"Unknown bundle memory policy: {policy}")
    centre_cuts = [c for c in state.cuts if c.is_current_centre_cut]
    keep_ids = {c.cut_id for c in centre_cuts[:1]}
    recent = sorted([c for c in state.cuts if c.cut_id not in keep_ids], key=lambda c: c.creation_order, reverse=True)
    for c in recent[: max(0, int(cap) - len(keep_ids))]:
        keep_ids.add(c.cut_id)
    before = len(state.cuts)
    state.cuts = [c for c in state.cuts if c.cut_id in keep_ids]
    return before - len(state.cuts)


def solve_selected_with_proximal_bundle(
    task: ProximalBundleTask,
    selected_indices: np.ndarray,
    inherited_theta: np.ndarray,
    inherited_bundle: BundleState | None,
    correction_target_epsilon: float,
    config: ProximalBundleConfig,
    *,
    outer_iter: int = 0,
) -> ProximalBundleCorrectionResult:
    timing = {"selected_eval_time": 0.0, "master_time": 0.0, "projection_time": 0.0, "transport_time": 0.0}
    t_transport = time.perf_counter()
    state, transported_count, transport_evals = _refresh_bundle_for_selected_set(
        task, inherited_bundle, inherited_theta, selected_indices, config
    )
    timing["transport_time"] += time.perf_counter() - t_transport
    initial_residual = float(task.oracle_residual(state.serious_centre, state.selected_indices))
    final_residual = initial_residual
    serious = 0
    null = 0
    exact_evals = 1
    total_master_iters = 0
    last_gap = float("nan")
    last_model_error = float("nan")
    last_displacement = float("nan")
    trace: list[dict] = []
    stalled = 0

    for j in range(int(config.max_bundle_iterations) + 1):
        final_residual = float(task.oracle_residual(state.serious_centre, state.selected_indices))
        if final_residual <= float(correction_target_epsilon):
            return ProximalBundleCorrectionResult(
                status="correction_target_satisfied",
                theta=state.serious_centre.copy(),
                bundle_state=state,
                oracle_residual_initial=initial_residual,
                oracle_residual_final=final_residual,
                correction_target_epsilon=float(correction_target_epsilon),
                bundle_iterations=j,
                total_master_iterations=total_master_iters,
                serious_steps=serious,
                null_steps=null,
                exact_selected_oracle_evaluations=exact_evals,
                final_selected_objective=float(state.centre_objective_value),
                last_master_gap=last_gap,
                last_model_error=last_model_error,
                last_displacement_norm=last_displacement,
                failure_reason=None,
                trace_rows=trace,
                timing=timing,
            )
        if j >= int(config.max_bundle_iterations):
            break

        _ensure_centre_cut(task, state, config)
        t_master = time.perf_counter()
        master = solve_bundle_master_projected_gradient(
            state.serious_centre,
            state.cuts,
            task,
            config,
            state.last_alpha_by_cut_id,
        )
        timing["master_time"] += time.perf_counter() - t_master
        total_master_iters += int(master.iterations)
        last_gap = float(master.primal_dual_gap)
        if master.status != "master_solved":
            return ProximalBundleCorrectionResult(
                status="master_solve_failed",
                theta=state.serious_centre.copy(),
                bundle_state=state,
                oracle_residual_initial=initial_residual,
                oracle_residual_final=final_residual,
                correction_target_epsilon=float(correction_target_epsilon),
                bundle_iterations=j,
                total_master_iterations=total_master_iters,
                serious_steps=serious,
                null_steps=null,
                exact_selected_oracle_evaluations=exact_evals,
                final_selected_objective=float(state.centre_objective_value),
                last_master_gap=last_gap,
                last_model_error=last_model_error,
                last_displacement_norm=last_displacement,
                failure_reason=master.status,
                trace_rows=trace,
                timing=timing,
            )
        state.last_alpha_by_cut_id = {cut.cut_id: float(master.alpha[i]) for i, cut in enumerate(state.cuts)}

        t_eval = time.perf_counter()
        ev = validate_selected_evaluation(
            task.evaluate_selected_objective(master.primal_candidate, state.selected_indices),
            task.dimension,
        )
        timing["selected_eval_time"] += time.perf_counter() - t_eval
        exact_evals += 1
        candidate_model = bundle_model_value(ev.theta, state.cuts)
        model_error = float(ev.objective_value - candidate_model)
        if model_error < -float(config.lower_model_tolerance):
            raise BundleImplementationError(f"materially negative model error: {model_error}")
        model_error = max(0.0, model_error)
        last_model_error = model_error
        displacement = float(np.linalg.norm((state.serious_centre - ev.theta) / float(config.proximal_eta)))
        last_displacement = displacement
        predicted = float(state.centre_objective_value - master.primal_value)
        if predicted < -float(config.predicted_reduction_tolerance):
            raise BundleImplementationError(f"negative predicted reduction: {predicted}")
        actual = float(state.centre_objective_value - ev.objective_value)
        step_type = "null"
        cuts_discarded = 0
        if predicted <= float(config.predicted_reduction_tolerance):
            if np.linalg.norm(ev.theta - state.serious_centre) <= float(config.stall_point_tolerance):
                stalled += 1
            else:
                stalled = 0
        elif actual >= float(config.serious_beta) * predicted:
            state.serious_centre = ev.theta.copy()
            state.centre_objective_value = float(ev.objective_value)
            _append_cut(state, ev, is_centre=True)
            serious += 1
            stalled = 0
            step_type = "serious"
        else:
            _append_cut(state, ev, is_centre=False)
            null += 1
            stalled = 0
            step_type = "null"
        try:
            cuts_discarded = _apply_memory_policy(state, config)
        except BundleImplementationError:
            return ProximalBundleCorrectionResult(
                status="bundle_iteration_limit_reached",
                theta=state.serious_centre.copy(),
                bundle_state=state,
                oracle_residual_initial=initial_residual,
                oracle_residual_final=final_residual,
                correction_target_epsilon=float(correction_target_epsilon),
                bundle_iterations=j + 1,
                total_master_iterations=total_master_iters,
                serious_steps=serious,
                null_steps=null,
                exact_selected_oracle_evaluations=exact_evals,
                final_selected_objective=float(state.centre_objective_value),
                last_master_gap=last_gap,
                last_model_error=last_model_error,
                last_displacement_norm=last_displacement,
                failure_reason="max_bundle_cuts_reached",
                trace_rows=trace,
                timing=timing,
            )
        residual_after = float(task.oracle_residual(state.serious_centre, state.selected_indices))
        trace.append({
            "outer_iter": int(outer_iter),
            "bundle_iter": int(j),
            "selected_version": int(state.selected_version),
            "selected_size": int(state.selected_size),
            "bundle_size": int(len(state.cuts)),
            "serious_centre_objective": float(state.centre_objective_value),
            "oracle_residual_at_centre": float(final_residual),
            "correction_target_epsilon": float(correction_target_epsilon),
            "master_iterations": int(master.iterations),
            "master_step_size": float(master.step_size),
            "master_primal_value": float(master.primal_value),
            "master_dual_value": float(master.dual_value),
            "master_primal_dual_gap": float(master.primal_dual_gap),
            "master_dual_projected_gradient_residual": float(master.dual_projected_gradient_residual),
            "candidate_objective": float(ev.objective_value),
            "candidate_model_value": float(candidate_model),
            "model_error": float(model_error),
            "proximal_displacement_norm": float(displacement),
            "predicted_reduction": float(predicted),
            "actual_reduction": float(actual),
            "serious_beta": float(config.serious_beta),
            "step_type": step_type,
            "centre_objective_after": float(state.centre_objective_value),
            "oracle_residual_after_if_checked": float(residual_after),
            "exact_selected_oracle_evaluations": int(exact_evals),
            "cuts_added": 1,
            "cuts_discarded": int(cuts_discarded),
            "transported_cut_count": int(transported_count),
            "transport_batch_evaluations": int(transport_evals),
            "status": "running",
        })
        if stalled >= int(config.max_stalled_bundle_iterations):
            return ProximalBundleCorrectionResult(
                status="oracle_gate_stalled",
                theta=state.serious_centre.copy(),
                bundle_state=state,
                oracle_residual_initial=initial_residual,
                oracle_residual_final=residual_after,
                correction_target_epsilon=float(correction_target_epsilon),
                bundle_iterations=j + 1,
                total_master_iterations=total_master_iters,
                serious_steps=serious,
                null_steps=null,
                exact_selected_oracle_evaluations=exact_evals,
                final_selected_objective=float(state.centre_objective_value),
                last_master_gap=last_gap,
                last_model_error=last_model_error,
                last_displacement_norm=last_displacement,
                failure_reason="stalled_without_oracle_gate",
                trace_rows=trace,
                timing=timing,
            )

    return ProximalBundleCorrectionResult(
        status="bundle_iteration_limit_reached",
        theta=state.serious_centre.copy(),
        bundle_state=state,
        oracle_residual_initial=initial_residual,
        oracle_residual_final=final_residual,
        correction_target_epsilon=float(correction_target_epsilon),
        bundle_iterations=int(config.max_bundle_iterations),
        total_master_iterations=total_master_iters,
        serious_steps=serious,
        null_steps=null,
        exact_selected_oracle_evaluations=exact_evals,
        final_selected_objective=float(state.centre_objective_value),
        last_master_gap=last_gap,
        last_model_error=last_model_error,
        last_displacement_norm=last_displacement,
        failure_reason="bundle_iteration_limit_reached",
        trace_rows=trace,
        timing=timing,
    )
