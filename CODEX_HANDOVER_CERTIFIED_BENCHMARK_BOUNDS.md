# Codex handover: theorem-valid DUALCORE, MRO, and Gao certificates for PAFO experiments

## 0. Objective and non-negotiable standard

Modify the experiment codebase so that it has a separate **certificate-compatible experimental track** in which the assumptions of the following three benchmark papers are either satisfied and checked, or the corresponding certificate is reported as unavailable:

1. **Huang et al. (NeurIPS 2022), _Coresets for Wasserstein Distributionally Robust Optimization Problems_** (DUALCORE).
2. **Wang et al. (2025), _Mean Robust Optimization_** (MRO).
3. **Gao, _Finite-Sample Guarantees for Wasserstein Distributionally Robust Optimization: Breaking the Curse of Dimensionality_** (Gao).

The new code must compute:

- PAFO's existing P2L-style tail-risk certificate;
- DUALCORE's objective-approximation certificate when the theorem can genuinely be instantiated;
- MRO's original finite-sample/robust-expectation certificate when a theorem-valid base Wasserstein radius is available;
- Gao's original expected-loss bound using an explicit theorem specialization;
- a ramp-transformed MRO bound and a ramp-transformed Gao bound on the **same exceedance event** certified by PAFO;
- all constants, assumptions, confidence levels, and failure reasons needed to audit each value.

**Do not manufacture numerical constants, estimate unknown population constants from the certificate sample, use cross-validation radii while calling them theorem-valid, silently substitute an empirical approximation for a theorem guarantee, or continue after an assumption check fails.** The implementation must fail closed and state why a certificate is unavailable.

The existing attacked-training/clean-test experiment remains useful and must be preserved as a separate performance track. Do not rewrite its results as theorem-valid population guarantees.

---

## 1. Current canonical SVM code: specific issues to correct

Use the attached `svm.py` as the canonical example and propagate the same architectural changes to logistic, epsilon-insensitive, and Huber experiment files.

The current SVM code has the following certificate blockers:

1. **Data-dependent preprocessing on the certificate sample.**
   - `main()` computes `X_mean` and `X_std` from all training observations and transforms every training point using those shared statistics.
   - This makes the transformed observations dependent and also makes PAFO reconstruction depend on unselected points.

2. **Non-i.i.d. adaptive corruption.**
   - `apply_training_corruption()` trains a boundary reference model on the same training sample, ranks all margins jointly, and flips the bottom fixed fraction.
   - The attacked observations are coupled and are not i.i.d. draws from a fixed distribution.
   - The clean test set is not drawn from the attacked distribution in any case.

3. **Unbounded feasible domain.**
   - `solve_full_cvxpy()` and `solve_weighted_cvxpy()` enforce `||w|| <= lambda` and `lambda >= 0`, but no upper bound on `lambda` or `w`.
   - DUALCORE requires a bounded parameter ball and a bounded dual query interval.
   - Gao's uniform bound requires a controlled parameter-space covering number.

4. **The current DUALCORE path is an empirical repo-style baseline, not Theorem 2 construction.**
   - It fixes a 15% budget.
   - It uses an anchor obtained from a random uniform coreset solve.
   - It allocates samples by a heuristic layer-budget calculation rather than theorem-prescribed per-cell counts.
   - It falls back to uniform sampling when anchor scores are small.
   - It truncates the returned coreset to the requested size by keeping the largest weights.
   - None of these operations produce a numerical theorem-valid `epsilon`.

5. **The current PAFO call is not in certificate mode.**
   - It passes `stop_quantile=0.995`, rather than requiring all remaining observations to satisfy the stopping condition.
   - It passes `do_polish=True`. Post-certificate polishing changes the returned hypothesis and can invalidate the compression reconstruction and appropriateness condition.

6. **The current runner mixes training, tuning, certification, and evaluation.**
   - Hyperparameters, corruption, solver runs, and reporting all happen in one function.
   - There is no machine-readable assumption manifest or certificate status.

Do not patch these points locally inside `main()`. Introduce common infrastructure used by all four tasks.

---

## 2. Required high-level experiment split

Implement two explicitly named tracks.

### 2.1 Performance track

Name: `attacked_performance`

Preserve the current attacked-training/clean-test workflow and its runtime, accuracy, and RMSE comparisons. It is not the source of theorem-valid MRO, Gao, or P2L clean-population certificates.

Its output must include:

```json
{
  "track": "attacked_performance",
  "population_certificate_valid": false,
  "reason": "adaptive attacked training and clean evaluation distributions differ"
}
```

DUALCORE's empirical full-objective evaluation can still be reported here, because that is conditional on the observed dataset, but it must not be mislabeled as the NeurIPS coreset theorem unless the certified construction described later is used.

### 2.2 Certificate track

Name: `clean_certificate`

Requirements:

- certificate observations are i.i.d. from one clean distribution;
- preprocessing is fixed independently of the certificate sample;
- all hyperparameters and parameter caps are fixed before certificate training;
- the final certified PAFO model is not modified after termination;
- the test set remains untouched and is used only for empirical validation of the certified quantity.

The certificate track should be the source of all headline numerical certificates.

An optional independently corrupted i.i.d. channel may be implemented later, but it must be a fixed pointwise stochastic map chosen from the pilot data and applied independently to each certificate observation. Such a guarantee is for the corrupted population, not the clean population. Do not implement this optional channel in the first pass.

---

## 3. Repository architecture

Adapt names to the repository, but create equivalent modules rather than continuing to place everything in a single experiment file.

```text
experiments/
  certificate_runner.py
  performance_runner.py
  task_specs/
    svm_spec.py
    logistic_spec.py
    epsilon_spec.py
    huber_spec.py

certificate/
  config.py
  status.py
  confidence.py
  pafo_bound.py
  ramp.py
  dualcore_theorem.py
  mro_theorem.py
  gao_theorem.py
  assumption_checks.py
  result_schema.py

data/
  split.py
  pilot_transform.py
  support_manifest.py

optimization/
  parameter_domain.py
  common_solvers.py
```

Every theorem module must return a structured result, never a bare float:

```python
@dataclass(frozen=True)
class CertificateResult:
    name: str
    valid: bool
    value: float | None
    confidence: float | None
    event: str
    theorem_reference: str
    constants: dict[str, float | int | str]
    assumptions: dict[str, bool | str | float]
    warnings: list[str]
    failure_reason: str | None
    computation_time_s: float
```

A certificate with an unmet assumption must have `valid=False`, `value=None`, and a precise `failure_reason`. Do not return `nan` and continue.

---

## 4. Pilot/certificate/test data protocol

### 4.1 Three-way logical split

For each task, produce:

```text
D_pilot, D_cert, D_test
```

- `D_pilot`: select preprocessing, clipping maps, parameter caps, fixed model hyperparameters, `rho` grid, PAFO threshold, MRO `K` values, and ramp width.
- `D_cert`: train all methods and compute all theorem quantities.
- `D_test`: empirical evaluation only.

The original official test split should remain `D_test`. Split the original training set into `D_pilot` and `D_cert` using a fixed, recorded permutation. The split must be performed before fitting any scaler, corruption model, anchor model, or cap.

A reasonable default is 10% pilot and 90% certificate, but expose it in configuration. The final paper must state the resulting certificate sample size `n`, because all bounds use `n=|D_cert|`, not the original training count.

### 4.2 Fixed preprocessing

Create a serializable `PilotTransform` with:

```python
fit(D_pilot) -> PilotTransform
transform(D) -> transformed_D
support_manifest() -> SupportManifest
```

Rules:

- Never call `fit()` on `D_cert` or `D_test`.
- The transform must guarantee deterministic support bounds after transformation.
- Record hashes of pilot indices and transform parameters.

#### MNIST

Use deterministic pixel scaling `x / 255` and no certificate-sample z-score standardization. This gives `x in [0,1]^784` exactly. A pilot split is still needed for parameter caps and hyperparameters, but not for pixel scaling.

#### LETTER and regression datasets

Use pilot-fitted clipping and affine scaling:

1. Determine clipping endpoints using `D_pilot` only.
2. Clip every future observation to those endpoints.
3. Map features to a fixed box, preferably `[-1,1]^d`.
4. For regression, clip and map the target to `[-1,1]` as well.
5. Store the inverse target transform for RMSE reporting.

The theorem then applies to the transformed/clipped population. State this explicitly in outputs.

Do not use empirical certificate-set minima, maxima, means, standard deviations, quantiles, PCA directions, or feature selection.

### 4.3 Support manifest

For every task, generate:

```python
@dataclass(frozen=True)
class SupportManifest:
    dimension: int
    lower: np.ndarray
    upper: np.ndarray
    norm: Literal["l2", "l1"]
    diameter: float
    feature_radius: float
    joint_radius: float | None
    transform_description: str
```

For an `l2` box `[a,b]`, compute the diameter exactly as `||b-a||_2`. Do not estimate it from observed certificate points.

This manifest is the source of Gao's bounded-support `T1` constant and all deterministic Lipschitz envelopes.

### 4.4 i.i.d. guard

The certificate runner must reject:

- adaptive boundary attacks;
- selecting an exact global fraction of examples for corruption;
- preprocessing fitted on `D_cert`;
- using the clean test set to choose any parameter;
- sampling without replacement from a finite training table and then treating repeated seeds as fresh population draws without documenting the convention.

Add a `DataProvenance` object and an assertion:

```python
assert provenance.iid_certificate_sample
assert provenance.transform_independent_of_certificate
assert provenance.test_untouched
```

---

## 5. Common compact parameter domains

All methods in the certificate track must optimize over the same compact domain. A bound is not a fair comparator if PAFO, Full-CVXPy, DUALCORE, and MRO use different feasible sets.

### 5.1 Cap selection

Caps may be:

- fixed a priori in configuration; or
- chosen using `D_pilot` only, then frozen.

Never set a cap from the solution on `D_cert` and call the result theorem-valid.

Report whether any final solution lies within a numerical tolerance of a cap. If many runs hit the cap, revise the cap using the pilot track and rerun from scratch.

### 5.2 SVM/logistic domain

Use a common object such as:

```python
ClassificationDomain(
    w_radius=B_w,
    lambda_cap=Lambda,
    center=np.zeros(d),
)
```

with constraints

```math
||w||_2 <= B_w,
0 <= lambda <= Lambda,
||w||_2 <= lambda.
```

Add these constraints to:

- full CVXPy solve;
- weighted CVXPy solve;
- exact P2L solves;
- proximal bundle subproblems;
- projected first-order updates;
- MRO solve where relevant.

Use one verified projection routine for all first-order methods. Do not clip `w` and `lambda` independently when that can violate `||w|| <= lambda`.

### 5.3 Regression domain

Include the intercept in the bounded model parameter:

```math
||(beta,b)||_2 <= B_theta,
0 <= lambda <= Lambda,
```

plus the existing loss-specific feasibility relation between `lambda` and the data-Lipschitz modulus, if the reformulation requires it.

### 5.4 Domain manifest

Export:

```python
@dataclass(frozen=True)
class ParameterDomainManifest:
    parameter_dimension: int
    center: np.ndarray
    radius: float
    lambda_cap: float | None
    chosen_from: Literal["a_priori", "pilot"]
    boundary_hit: bool
```

This object is consumed directly by DUALCORE and Gao.

---

## 6. Shared loss, score, and transport-geometry API

Do not duplicate slightly different definitions of the loss or PAFO score across solvers and bound modules.

Each task must implement:

```python
class TaskCertificateSpec(Protocol):
    def nominal_loss(theta, z) -> float: ...
    def pafo_score(theta, z) -> float: ...
    def batch_pafo_score(theta, Z) -> np.ndarray: ...
    def data_lipschitz_bound(theta, support) -> float: ...
    def uniform_data_lipschitz_bound(domain, support) -> float: ...
    def parameter_sensitivity_bound(z, domain) -> float: ...
    def uniform_parameter_sensitivity_bound(domain, support) -> float: ...
    def transport_metric(z1, z2) -> float: ...
    def weighted_empirical_loss(theta, Z, weights) -> float: ...
```

The event compared across PAFO, MRO-ramp, and Gao-ramp must be exactly

```math
R_tau(theta) = P(pafo_score(theta,Z) > tau_cert).
```

`tau_cert` must be the exact effective threshold justified by the strengthened PAFO residual/oracle analysis. Do not substitute classification error, hinge positivity, RMSE, or another score merely because it is easier to compute.

### 6.1 Classification geometry warning

The current SVM objective uses finite-cost label transport and the robust branch

```math
max{0, 1-y w^T x, 1+y w^T x-kappa lambda}.
```

This is compatible with the DUALCORE paper's classification specialization. Gao's explicit linear-prediction example instead uses label-preserving transport (infinite cost for changing a label). MRO's finite-sample theorem assumes a convex support containing the cluster centers; ordinary centroids of discrete labels violate this assumption.

Therefore:

- DUALCORE may be certified on the finite-label-cost SVM/logistic objective when its other assumptions hold.
- Do **not** claim the original MRO theorem on SVM/logistic by clustering labels into fractional centroids or by silently clustering separately by class. A classwise version would be a new theoretical extension.
- Do **not** claim Gao's explicit linear-class result for the current finite-label-cost objective. Either run a clearly separate label-preserving certificate objective, or report Gao-classification as unsupported.

The primary all-method theorem comparison should be the epsilon-insensitive regression task. Huber regression is also suitable for MRO's radius guarantee and Gao's Lipschitz bound, although MRO's separate `D(K)` value theorem does not directly cover Huber.

---

## 7. PAFO certificate-mode changes

The strengthened PAFO optimizer may retain gradient-residual awareness and proximal bundle optimization. The following conditions are mandatory for the P2L certificate.

### 7.1 Exact stopping condition

Replace quantile stopping with an exact all-remaining check:

```python
remaining_scores = score[~in_T]
stop_satisfied = remaining_scores.size == 0 or np.max(remaining_scores) <= tau_cert
```

Do not use `0.995`, `top_q`, a sampled subset, or any approximate percentile for the final certification decision.

Approximate monitoring may still be used internally to decide when to perform a full check, but the algorithm must not return `certified_run=True` until the full check passes.

### 7.2 No post-certificate polishing

In certificate mode:

```python
do_polish = False
```

Do not update the model after the final selected prefix and stopping check. A separate polished model may be reported in the performance track, but it has no PAFO compression certificate.

### 7.3 Deterministic reconstruction

- deterministic selected-prefix ordering;
- fixed tie-break by original certificate index;
- fixed optimizer randomness independent of data, or deterministic optimizer;
- preprocessing and caps are external pilot-fitted state;
- no full-data state is used by the learner except the allowed score-and-select loop.

### 7.4 Residual-aware threshold

Use the already-derived PAFO theorem for combining oracle residual, bundle gap, and the nominal threshold. Do not invent a new sign convention or simply add every residual.

Expose:

```python
nominal_tau
certified_residual_allowance
certificate_tau
residual_theorem_reference
```

The exact `certificate_tau` used by the all-remaining check must be the same threshold used in the reported event and in the MRO/Gao ramp transformations.

### 7.5 Bound computation

Compute the P2L root in log-space to avoid overflow. Return `1` when `|T|=n`. Store:

```json
{
  "n": 11700,
  "selected_size": 4200,
  "delta": 0.05,
  "bound": 0.37,
  "stop_satisfied": true,
  "preferent_reconstruction_verified": true,
  "post_certificate_updates": 0
}
```

If termination occurs because of `max_outer`, `max_add`, solver failure, or an objective-stagnation rule before exact stopping, return no PAFO risk certificate.

---

## 8. DUALCORE: implement a separate theorem-construction mode

Keep the existing 15% repo-style DUALCORE baseline under a name such as `dualcore_empirical`. Add a distinct `dualcore_certified` implementation based on the proof of Theorem 2.

### 8.1 Guarantee being computed

The certificate is

```math
(1-epsilon) R_full(theta) <= R_core(theta) <= (1+epsilon) R_full(theta)
```

uniformly over the specified compact parameter domain, with probability at least `1-1/n` over the coreset sampling. If the reduced problem is solved to factor `alpha`, report the induced full-data factor

```math
alpha (1+epsilon)/(1-epsilon).
```

Do not compare raw `epsilon` numerically with PAFO's tail probability.

### 8.2 Query interval

Implement the paper's bound

```math
tau(theta) = C(theta) [2^(p-1) + (1 + 2^(p-1) r_xi^p)/sigma^p].
```

Use a certified upper bound `C_max` over the compact parameter domain and the paper's data radius

```math
r_xi = max_i d(xi_i, xi_0).
```

Choose `lambda_anc` and `l_d` so that the entire interval `[kappa(theta),tau(theta)]` lies inside `[lambda_anc-l_d, lambda_anc+l_d]`, following the paper. Record the resulting interval. Add its upper end as a solver constraint in certificate mode.

Do not use the anchor `lambda` returned by the random uniform subset as the query-domain cap.

### 8.3 Anchor

The anchor must be fixed before the theorem sampling stage. Use either:

- a deterministic anchor, such as zero; or
- a pilot-trained anchor fixed independently of `D_cert`.

If a randomized pilot anchor is used, store its seed and treat it as fixed conditional information. Do not reuse the same random stream for anchor fitting and theorem sampling.

### 8.4 Exact lower/upper oracles

Implement paper specializations exactly where available:

- SVM/logistic, `p=1`, unbounded adversarial feature space:

```math
h_i(theta,lambda)
 = max{L(y_i theta^T x_i), L(-y_i theta^T x_i)-lambda gamma}.
```

- Huber regression:

```math
h_i(theta,lambda)=Huber(theta^T x_i-y_i)
```

for `lambda >= kappa(theta)`.

For these cases set `a_i=b_i=h_i`.

Do not claim a theorem specialization for epsilon-insensitive regression until an explicit Moreau-envelope derivation and all constants have been added and reviewed. It may still use the empirical DUALCORE baseline.

### 8.5 Required constants

Compute and export:

```text
A, B, L, l_p, l_d, R, H_lower, d, n, N_layers
```

where `H_lower` is a **certified positive lower bound** on

```math
min_{theta in Theta, lambda in valid query domain} H(theta,lambda).
```

For SVM/logistic, use monotonicity in `lambda` only if proven for the exact `h_i`; then reduce the minimization to the upper endpoint and solve the remaining convex problem. A solver's approximate primal value is not automatically a rigorous lower bound. Accept `H_lower` only from:

- a valid dual objective/lower bound with a documented numerical gap; or
- an analytic lower bound.

If only `H_lower=0` can be certified, the multiplicative sample bound is vacuous. Return `valid=False`; do not add a constant to the loss to force positivity.

### 8.6 Grid cells

Implement the paper's two partitions and their intersections exactly:

```text
A_0,...,A_N
B_0,...,B_N
C_ij=A_i intersect B_j
```

Even when `a_i=b_i`, use the same generic grid implementation and verify that every point belongs to exactly one cell.

### 8.7 Explicit proof-constant instantiation

The conference theorem uses `tilde O`. To obtain an auditable numerical certificate, implement a separately labeled **explicit proof instantiation** of Lemmas 2-4 using:

- the exact range bound in Lemma 2;
- the paper's choices of `epsilon_1`, `epsilon_2`, `epsilon_3`, and `eta`;
- the standard two-sided Hoeffding inequality;
- an explicit Euclidean covering-number bound for the parameter ball;
- an explicit uniform grid count for the dual interval.

This is not to be labeled as a constant numerically stated by the paper. Use:

```text
certificate_variant = "Theorem 2 proof instantiated with explicit Hoeffding and covering constants"
```

For a cell, use a sufficient count of the form

```math
m_ij >= Delta_ij^2/(2 delta_ij^2) log(2/eta_cell),
```

with `Delta_ij` and `delta_ij` exactly following Lemma 2 and the choices in the proof. If sampling without replacement, this Hoeffding count remains a conservative sufficient condition. Cap `m_ij` at the full cell size by including the entire cell.

Handle zero constants by their mathematical limiting cases rather than division by zero:

- if `R=0`, no lambda discretization term is needed;
- if `L=0`, no parameter-Lipschitz discretization term is needed;
- if `A<=0`, `B<=0`, or `H_lower<=0`, no multiplicative theorem certificate is available.

### 8.8 Target-epsilon and inverse-epsilon modes

Implement both:

1. `construct_for_epsilon(epsilon)`
   - compute theorem-required count per cell;
   - sample exactly that count or the full cell;
   - return the guaranteed `epsilon` and actual size.

2. `smallest_certified_epsilon(max_total_size)`
   - bisection over `epsilon in (0,1)`;
   - use monotonicity of required sample counts;
   - return the smallest `epsilon` whose required coreset size is within the budget;
   - if no `epsilon<1` fits, report unavailable.

The existing fixed 15% allocation does not inherit this certificate. Do not post-hoc assign the inverse-epsilon result to a coreset sampled by a different allocation.

### 8.9 Remove invalid certified-mode behavior

In certified mode:

- no uniform fallback;
- no keeping only the largest weights;
- no dropping cells;
- no changing sample counts after construction;
- no projected approximate solve unless its `alpha` factor is certified;
- weights must be exactly `|C_ij|/(n |Q_ij|)` and sum to one within tolerance.

### 8.10 DUALCORE outputs

```json
{
  "valid": true,
  "epsilon": 0.42,
  "confidence": 0.99991,
  "coreset_size": 11700,
  "compression_ratio": 1.0,
  "reduced_solver_alpha": 1.00001,
  "full_objective_factor": 2.448,
  "A": 0.71,
  "B": 0.71,
  "H_lower": 0.003,
  "L": 12.4,
  "R": 0.5,
  "proof_constant_variant": "explicit_hoeffding_cover"
}
```

It is acceptable and scientifically useful if the certified construction requires the full dataset or is vacuous. Do not hide that result.

---

## 9. MRO: theorem-valid clustering radius and population bound

Audit the existing MRO implementation before changing it. The certified mode must use the exact weighted centroid distribution and theorem radius, not merely reuse the practical cross-validated radius.

### 9.1 Applicability

The original MRO finite-sample radius theorem is directly suitable for the regression tasks after fixed clipping/scaling, because their joint support can be a convex box.

Do not claim the original theorem for ordinary SVM/logistic clustering over discrete labels. Fractional label centroids are outside the support, and classwise clustering is not the original theorem.

### 9.2 Centroid distribution

For a predetermined `K`, compute a partition `C_1,...,C_K`, arithmetic centroids, and weights

```math
bar z_k = |C_k|^{-1} sum_{i in C_k} z_i,
w_k = |C_k|/n.
```

`K` must be fixed from pilot data or treated as one of several predeclared values with multiplicity correction. Do not select `K` using test performance.

Cluster once per certificate dataset and `K`; reuse the same clusters for every `rho` when the transport geometry is unchanged.

The theorem is valid for any clustering. Do not replace the actual distortion by the clustering library's inertia unless they are mathematically identical.

### 9.3 Exact clustering penalty

Compute

```math
eta_n(K) = n^{-1} sum_k sum_{i in C_k} ||z_i-bar z_k||^p
```

using the exact norm and `p` of the MRO ambiguity set. The penalty is

```math
cluster_radius = eta_n(K)^(1/p).
```

For `p=1`, do not use `sqrt(kmeans_inertia/n)`. For `p=2` with Euclidean norm, verify equality before using inertia.

### 9.4 Base Wasserstein radius is a required theorem dependency

MRO Theorem 3.3 requires a radius `epsilon_n(beta)` satisfying

```math
P^n(W_p(P,P_hat_n) <= epsilon_n(beta)) >= 1-beta.
```

The MRO paper leaves the concentration function `phi` abstract and cites external concentration theorems. Therefore, the code must introduce:

```python
class MROBaseRadiusCertificate(Protocol):
    def radius(self, n: int, beta: float, support, tail_constants) -> float: ...
    def theorem_reference(self) -> str: ...
    def assumptions(self) -> dict: ...
```

Implement an actual backend only after transcribing the full piecewise inequality and all constants from the cited concentration theorem. Add the source to the repository documentation. Do not guess the exponents or constants from big-O notation.

Permitted inputs are certified/a-priori constants such as bounded support, dimension, and stated light-tail parameters. Not permitted:

- cross-validation radius;
- empirical quantile of pairwise distances;
- bootstrap radius without a theorem proving coverage;
- fitting tail constants on `D_cert` and treating them as known;
- reusing Gao's loss-specific radius as a distribution-containment radius. Gao's main result does not generally prove `P` lies in the Wasserstein ball.

If no base-radius backend is configured, still compute `eta_n(K)` but return:

```json
{
  "valid": false,
  "failure_reason": "MRO paper leaves epsilon_n(beta) to an external concentration theorem; no certified backend supplied"
}
```

This is preferable to a false numerical guarantee.

### 9.5 Total MRO radius

When a valid base radius exists, use exactly

```math
epsilon_MRO = epsilon_n(beta) + eta_n(K)^(1/p).
```

Do not combine the terms in quadrature or retune the total radius.

### 9.6 Original MRO numerical bound

For a returned model `theta`, compute the robust expected loss centered at the centroid distribution:

```math
B_MRO_mean(theta)
 = sup_{Q:W_p(Q,P_hat_K)<=epsilon_MRO} E_Q[loss(theta,Z)].
```

Then, on the distribution-containment event,

```math
E_P[loss(theta,Z)] <= B_MRO_mean(theta).
```

Use the existing exact reformulation where available. Solver status and primal feasibility must be checked. If only an approximate upper bound is obtained, report the solver tolerance and preserve the upper-bound direction.

The MRO paper's separate `D(K)` worst-case-value theorem is an additional result, not the finite-sample population certificate. Compute it only for loss structures actually covered by the paper. Do not claim its maximum-of-concave result for logistic or Huber.

### 9.7 MRO bound comparable with PAFO

Use the fixed ramp function from Section 11. For the final PAFO score `a_theta(z)` and `tau_cert`, define

```math
B_MRO_ramp(theta)
 = sup_{Q:W_1(Q,P_hat_K)<=epsilon_MRO}
     E_Q[phi_{tau,gamma}(a_theta(Z))].
```

Because `1{a_theta>tau} <= phi_{tau,gamma}(a_theta)`, the same MRO containment event implies

```math
R_tau(theta) <= B_MRO_ramp(theta).
```

Preferred computation order:

1. exact robust ramp expectation, if an exact convex reformulation is implemented and reviewed;
2. otherwise, a certified Kantorovich-Rubinstein upper bound

```math
sum_k w_k phi(a_theta(bar z_k))
 + epsilon_MRO * Lip_z(phi o a_theta),
```

capped at 1.

The second result must be labeled `mro_ramp_lipschitz_upper`, not as an exact robust value.

Do not optimize the ramp width on `D_cert`.

---

## 10. Gao: implement the explicit `p=1` covering-number certificate first

The initial Gao implementation should use Corollary 2's covering-number/Lipschitz-regularization route. Do not begin with the localized Rademacher result unless the local-complexity fixed point has been derived with explicit constants for a task.

### 10.1 Original bound

For a loss family `{f_theta: theta in Theta}`, implement

```math
rho_n = sqrt(tau_T1 [t + log N(1/n;Theta)] / n),
```

and the Corollary 2 residual

```math
r_n = [2 E kappa(Z) + sqrt(Var kappa(Z)) + kappa_M
       + 2^(p-1) kappa_L((tau_T1 t/n)^(p/2)+E||Z||^p)]/n.
```

For the required first implementation use bounded support and choose a uniform envelope `kappa(Z)<=kappa_bar`, so `kappa_L=0`, `kappa_M=kappa_bar`. Replace unknown moments only by mathematically valid deterministic upper bounds. For example, if `0<=kappa<=kappa_bar`, use

```math
E kappa <= kappa_bar,
sqrt(Var kappa) <= kappa_bar/2.
```

Store both the paper formula and the substituted conservative value.

The original computable Gao bound is

```math
E_P[f_theta(Z)]
 <= empirical_mean(f_theta)
    + rho_n Lip_z(f_theta)
    + r_n.
```

This is the first inequality in the Lipschitz part of Corollary 2 and does not require equality between Wasserstein regularization and Lipschitz regularization.

Do not label the right-hand side as the empirical WDRO robust objective unless Assumption 1(II), including the slope-at-infinity condition, is actually established.

### 10.2 `T1` constant

Gao states that any distribution on bounded support with diameter `D` satisfies `T1(2 D^2)`. Therefore, for the bounded transformed population, use

```math
tau_T1 = 2 D^2
```

with `D` taken from the deterministic support manifest, not the observed certificate diameter.

This route will be conservative but computable and theorem-valid.

### 10.3 Parameter covering number

If the parameter domain is contained in a `q`-dimensional Euclidean ball of radius `B`, use the explicit covering bound

```math
log N(1/n;Theta) <= q log(1+2 B n).
```

If the domain is centered away from zero, use its radius, not the norm of its center plus an unrecorded margin. If the actual feasible set is an intersection, covering it by the containing ball is valid and conservative.

### 10.4 Confidence conversion

Corollary 2 has confidence at least

```math
1 - 1/n - exp(-t).
```

Given desired failure probability `delta_eff`, require `delta_eff > 1/n` and set

```math
t = -log(delta_eff - 1/n).
```

If `delta_eff <= 1/n`, return unavailable rather than clipping `t`.

### 10.5 Loss-specific constants

Use augmented features where an intercept is present.

#### Label-preserving hinge SVM

Only for a separate Gao-compatible classification geometry:

```math
Lip_z(f_w) <= ||w|| <= B_w,
kappa(z) <= ||x|| <= R_x.
```

Do not use this specialization for the finite-label-cost robust branch without a separate proof.

#### Label-preserving logistic regression

Because the derivative of softplus has magnitude at most one:

```math
Lip_z(f_w) <= B_w,
kappa(z) <= R_x.
```

#### Epsilon-insensitive regression

For `theta=(beta,b)` and joint Euclidean `z=(x,y)`:

```math
Lip_z(f_theta) <= sqrt(||beta||^2+1)
               <= sqrt(B_beta^2+1),
kappa(z) <= ||(x,1)|| <= sqrt(R_x^2+1).
```

Use the actual domain convention if `beta` and `b` share one ball.

#### Huber regression

For Huber threshold `delta_h`:

```math
Lip_z(f_theta) <= delta_h sqrt(||beta||^2+1),
kappa(z) <= delta_h ||(x,1)||.
```

These constants must be unit-tested numerically on random points within the declared support and domain, but random testing is only a sanity check, not the proof.

### 10.6 Gao bound comparable with PAFO

Apply the same covering-number theorem to

```math
f_theta^ramp(z) = phi_{tau,gamma}(a_theta(z)).
```

Use

```math
Lip_z(f_theta^ramp) <= Lip_z(a_theta)/gamma,
kappa_ramp(z) <= kappa_a(z)/gamma.
```

Then compute

```math
B_Gao_ramp(theta)
 = empirical_mean(phi(a_theta(z_i)))
   + rho_n Lip_z(phi o a_theta)
   + r_n_ramp,
```

and cap at 1. Since the indicator is bounded by the ramp,

```math
R_tau(theta) <= B_Gao_ramp(theta)
```

at Gao's confidence level.

This is preferable to applying Markov's inequality to the raw expected loss. Markov may be reported only as a secondary ablation.

### 10.7 Model subject

Compute Gao certificates in two modes:

- `subject="pafo_model"`: evaluates Gao on the exact same returned PAFO model, isolating certificate tightness;
- `subject="own_model"`: evaluates Gao on each method's model for end-to-end comparisons.

Because the theorem is uniform over `Theta`, applying it to the data-dependent PAFO model is allowed when all assumptions hold.

---

## 11. Shared ramp transformation

Implement one ramp and use it everywhere:

```math
phi_{tau,gamma}(s) =
0,                         s <= tau-gamma,
(s-(tau-gamma))/gamma,     tau-gamma < s < tau,
1,                         s >= tau.
```

Properties to test exactly:

```math
0 <= phi <= 1,
1{s>tau} <= phi(s),
Lip(phi)=1/gamma.
```

Configuration rules:

- `gamma>0`;
- fixed using pilot data or a priori;
- same `tau`, `gamma`, score, model, and population for PAFO, MRO-ramp, and Gao-ramp;
- no per-row optimization of `gamma` on `D_cert` unless simultaneous confidence correction is applied.

Return the empirical test counterparts:

```math
hat R_test = mean(1{a_theta(z)>tau}),
hat Phi_test = mean(phi(a_theta(z))).
```

These are evaluations, not certificates.

---

## 12. Confidence accounting and hyperparameter grids

Implement a central confidence allocator.

```python
ConfidencePlan(
    total_delta=0.05,
    mode="marginal" | "bonferroni",
    num_claims=M,
)
```

### Marginal mode

Each row is a separate statement at confidence `1-delta`. The paper must not say that all rows hold simultaneously.

### Bonferroni mode

Use `delta_eff=delta/M` for PAFO, MRO, and Gao where applicable. DUALCORE's construction confidence is fixed by its theorem at `1-1/n`; if a simultaneous statement over multiple independent coreset constructions is desired, explicitly union-bound their failure probabilities.

Hyperparameters chosen using `D_pilot` do not consume certificate confidence. Hyperparameters selected by looking at `D_cert` do.

---

## 13. Result schema and tables

Each run should write one JSON record and one flat CSV row. Include at least:

```text
track
task
seed
n_pilot
n_cert
n_test
rho
transport_geometry
support_diameter
parameter_radius
lambda_cap
tau_nominal
tau_certificate
ramp_width
model_subject

pafo_valid
pafo_selected_size
pafo_bound
pafo_confidence
pafo_bundle_gap
pafo_oracle_residual

canonical_dualcore_size
canonical_dualcore_empirical_full_objective
certified_dualcore_valid
certified_dualcore_epsilon
certified_dualcore_confidence
certified_dualcore_required_size
certified_dualcore_factor
certified_dualcore_failure_reason

mro_valid
mro_K
mro_eta
mro_cluster_radius
mro_base_radius
mro_total_radius
mro_mean_bound
mro_ramp_bound
mro_ramp_method
mro_confidence
mro_failure_reason

gao_valid
gao_t1_constant
gao_log_cover
gao_t
gao_radius
gao_residual
gao_mean_bound
gao_ramp_bound
gao_confidence
gao_failure_reason

test_mean_loss
test_tail_frequency
test_ramp_mean
test_accuracy_or_rmse
certificate_compute_time
```

Do not place quantities with different meanings in one column named `bound`.

Produce two main figures:

1. **Same-model certificate comparison** on the PAFO model:
   - empirical test tail frequency;
   - PAFO P2L bound;
   - MRO ramp bound;
   - Gao ramp bound.

2. **Native guarantee comparison**:
   - DUALCORE `epsilon` and induced objective factor;
   - MRO mean-loss bound and radius components;
   - Gao expected-loss bound and radius/residual components;
   - PAFO tail bound and optimization residuals.

The second figure should use panels or separate axes. Never compare the heights of raw DUALCORE `epsilon`, a Wasserstein radius, and a probability as if they were the same unit.

---

## 14. Task capability matrix enforced by code

Create an explicit capability registry. Initial expected status:

| Task | DUALCORE theorem | MRO finite-sample theorem | Gao original/comparable |
|---|---|---|---|
| MNIST SVM, finite label cost | Supported if all DUALCORE constants certify | Unsupported under original MRO centroid assumptions | Unsupported unless separate label-preserving certificate objective is run |
| LETTER logistic, finite label cost | Supported if all DUALCORE constants certify | Unsupported under original MRO centroid assumptions | Unsupported unless separate label-preserving certificate objective is run |
| Superconductivity epsilon-insensitive | Empirical only until exact DUALCORE envelope specialization is derived | Supported | Supported via bounded-support Corollary 2 |
| Appliances Huber | Supported by paper specialization | Supported for radius/population guarantee; not MRO `D(K)` value theorem | Supported via bounded-support Corollary 2 |

The primary common tail-bound comparison should be Superconductivity epsilon-insensitive regression. Huber is the secondary MRO/Gao comparison. Classification may retain DUALCORE certification and PAFO certification but must not force MRO/Gao numbers through unsupported transformations.

---

## 15. Tests

### 15.1 Data tests

- `D_pilot`, `D_cert`, and `D_test` are disjoint.
- transform fitting fails when passed certificate/test provenance.
- every transformed point lies inside the declared support box.
- support diameter equals the analytic box diameter.
- certificate track rejects adaptive corruption.

### 15.2 Parameter-domain tests

- every solver returns a point satisfying all caps.
- projected updates preserve the full domain.
- full and weighted solvers have identical domain constraints.
- domain configuration is unchanged across methods.

### 15.3 PAFO tests

- exact maximum remaining score is at most `tau_certificate` on certified return.
- quantile stopping cannot set `certified_run=True`.
- any post-return optimization sets the PAFO certificate invalid.
- deterministic reruns give identical selected prefixes.
- P2L numerical root agrees with high-precision reference values on small `n`.

### 15.4 DUALCORE tests

- grid cells are disjoint and cover every observation.
- weights sum to one.
- theorem sample count is monotone decreasing in `epsilon`.
- inverse-epsilon bisection is consistent with forward construction.
- no truncation or fallback occurs in certified mode.
- `H_lower<=0` produces an invalid certificate.
- `K=n`/whole-data construction gives exact empirical objective agreement.

### 15.5 MRO tests

- `K=n` with singleton clusters gives `eta=0`.
- `K=1` gives the explicitly computed mean-center distortion.
- permutation of observations does not change centroids/weights after canonical cluster ordering.
- total radius equals base plus cluster radius exactly.
- missing base-radius provider produces no population certificate.
- classification with discrete labels is rejected by the original-MRO theorem checker.

### 15.6 Gao tests

- bounded-support `T1` constant is `2D^2`.
- confidence conversion satisfies `1-1/n-exp(-t)=1-delta_eff` numerically.
- `delta_eff<=1/n` is rejected.
- covering bound uses parameter dimension and radius from the manifest.
- analytic Lipschitz/sensitivity bounds dominate numerical random checks.
- bound grows as confidence is strengthened and as support/domain radii increase.

### 15.7 Ramp tests

- exact indicator domination at values below, at, and above `tau`.
- exact slope `1/gamma` in the transition region.
- MRO/Gao comparable bounds are clipped only at the final probability level, not internally.

---

## 16. Forbidden shortcuts

The following are explicitly prohibited in theorem-valid mode:

- fitting preprocessing on all training data;
- adaptive boundary corruption;
- using a quantile as the final PAFO stopping condition;
- polishing the certified PAFO model;
- choosing parameter caps from certificate solutions;
- using test data to choose `rho`, `tau`, `K`, `gamma`, or caps;
- treating a fixed DUALCORE ratio as a certified `epsilon`;
- truncating a certified DUALCORE coreset;
- replacing an unknown positive `H` by a small numerical floor;
- shifting the loss by a constant merely to make a multiplicative coreset theorem nonvacuous;
- using a practical MRO cross-validation radius as `epsilon_n(beta)`;
- using Gao's loss-specific radius as an MRO distribution-containment radius;
- estimating Gao's `T1` constant from `D_cert`;
- claiming Gao's WDRO form when only the Lipschitz-regularization form has been established;
- classwise MRO clustering while citing the unmodified original theorem;
- presenting an empirical grid maximum as a uniform theorem guarantee;
- suppressing vacuous values or failed assumptions from tables.

---

## 17. Implementation order

1. Extract task losses/scores and common domain constraints from `svm.py` and the other task files.
2. Build pilot/certificate/test data infrastructure and support manifests.
3. Add compact domains to every solver and optimizer.
4. Add PAFO certificate mode and exact final checks.
5. Implement ramp and shared confidence accounting.
6. Implement Gao covering-number bound for epsilon-insensitive and Huber regression.
7. Add Gao ramp bound on the same PAFO event.
8. Audit MRO clustering; implement exact `eta_n(K)` and the base-radius provider interface.
9. Add MRO mean and ramp bounds, but only when the base-radius provider is valid.
10. Split current DUALCORE into empirical and certified implementations.
11. Implement DUALCORE proof-constant instantiation, `H_lower` certification, and epsilon inversion.
12. Add JSON/CSV output, figures, and assumption tables.
13. Run unit tests and small synthetic coverage sanity checks.
14. Only then run the full real-data certificate experiments.

---

## 18. Completion criteria

The handover is complete only when:

- the original attacked performance results still run;
- the certificate track uses a clean i.i.d. certificate sample and independent preprocessing;
- every method uses the same fixed compact parameter domain;
- PAFO certification uses exact stopping and no polishing;
- DUALCORE returns a theorem-valid `epsilon` only for a coreset sampled by its certified allocation;
- MRO reports an original population bound only with a valid base-radius certificate;
- Gao reports an explicit expected-loss bound with every constant recorded;
- MRO-ramp and Gao-ramp bound the exact same event as PAFO;
- unsupported tasks are marked unsupported rather than forced through a heuristic;
- every result row contains an auditable assumption manifest and failure reason;
- all plots distinguish probabilities, expected losses, objective factors, and Wasserstein radii.

The likely empirical outcome is that several benchmark certificates are extremely conservative or unavailable because a required positive lower bound or concentration constant cannot be certified. That is not an implementation failure. It is a substantive and publishable comparison of practical certificate computability, and the code must preserve it honestly.
