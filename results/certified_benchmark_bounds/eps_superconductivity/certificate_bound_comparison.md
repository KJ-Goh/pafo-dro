# Certificate bound comparison

Lower is better within each panel. Each row is a marginal certificate, not a simultaneous statement over all rho values.

## Panel A: Tail probability

Target: P(pafo_score(theta,Z)>tau). Values are capped probability bounds in [0,1]; uncapped Gao/MRO diagnostics are in the CSV.

| rho | PAFO/P2L on PAFO model | Gao ramp on Full-CVXPy model | MRO ramp on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.2981 | 1 | 1 |
| 0.000316 | 0.2981 | 1 | 1 |
| 0.001 | 0.2964 | 1 | 1 |
| 0.00316 | 0.2981 | 1 | 1 |
| 0.01 | 0.552 | 1 | 1 |
| 0.0316 | 0.2877 | 1 | 1 |
| 0.1 |  | 1 | 1 |

## Panel B: Original task-loss mean

Target: E[task loss]. PAFO is the deterministic conversion from its P2L tail event; Gao/MRO columns are original mean-loss bounds support-capped over the declared transformed support.

| rho | PAFO converted mean on PAFO model | Gao task mean on Full-CVXPy model | MRO task mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 1.726 | 27.39 | 1.146 |
| 0.000316 | 1.728 | 16.82 | 1.146 |
| 0.001 | 1.696 | 11.73 | 1.146 |
| 0.00316 | 1.714 | 7.667 | 1.146 |
| 0.01 | 1.976 | 5.097 | 1.146 |
| 0.0316 | 1.382 | 4.025 | 1.146 |
| 0.1 |  | 3.142 | 1.146 |

## Panel C: PAFO active-score mean

Target: E[pafo active score]. For regression this equals the task-loss panel; for classification it uses Gao's active-score family without the ramp factor.

| rho | PAFO converted score mean | Gao score mean on Full-CVXPy model | MRO score mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 1.726 | 27.39 | 1.146 |
| 0.000316 | 1.728 | 16.82 | 1.146 |
| 0.001 | 1.696 | 11.73 | 1.146 |
| 0.00316 | 1.714 | 7.667 | 1.146 |
| 0.01 | 1.976 | 5.097 | 1.146 |
| 0.0316 | 1.382 | 4.025 | 1.146 |
| 0.1 |  | 3.142 | 1.146 |
