# Certificate bound comparison

Lower is better within each panel. Each row is a marginal certificate, not a simultaneous statement over all rho values.

## Panel A: Tail probability

Target: P(pafo_score(theta,Z)>tau). Values are capped probability bounds in [0,1]; uncapped Gao/MRO diagnostics are in the CSV.

| rho | PAFO/P2L on PAFO model | Gao ramp on Full-CVXPy model | MRO ramp on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.3196 | 1 |  |
| 0.000316 | 0.3197 | 1 |  |
| 0.001 | 0.3299 | 1 |  |
| 0.00316 | 0.3301 | 1 |  |
| 0.01 | 0.3295 | 1 |  |
| 0.0316 | 0.1165 | 1 |  |
| 0.1 | 0.1577 | 1 |  |

## Panel B: Original task-loss mean

Target: E[task loss]. PAFO is the deterministic conversion from its P2L tail event; Gao/MRO columns are original mean-loss bounds support-capped over the declared transformed support.

| rho | PAFO converted mean on PAFO model | Gao task mean on Full-CVXPy model | MRO task mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 3.025 | 34.15 |  |
| 0.000316 | 3.026 | 34.16 |  |
| 0.001 | 3.177 | 34.06 |  |
| 0.00316 | 3.172 | 32.17 |  |
| 0.01 | 3.166 | 19.56 |  |
| 0.0316 | 2.049 | 13.24 |  |
| 0.1 | 1.715 | 9.755 |  |

## Panel C: PAFO active-score mean

Target: E[pafo active score]. For regression this equals the task-loss panel; for classification it uses Gao's active-score family without the ramp factor.

| rho | PAFO converted score mean | Gao score mean on Full-CVXPy model | MRO score mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 3.025 | 34.15 |  |
| 0.000316 | 3.026 | 34.16 |  |
| 0.001 | 3.177 | 34.06 |  |
| 0.00316 | 3.172 | 32.17 |  |
| 0.01 | 3.166 | 19.56 |  |
| 0.0316 | 2.049 | 13.24 |  |
| 0.1 | 1.715 | 9.755 |  |
