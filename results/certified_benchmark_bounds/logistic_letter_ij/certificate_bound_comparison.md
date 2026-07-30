# Certificate bound comparison

Lower is better within each panel. Each row is a marginal certificate, not a simultaneous statement over all rho values.

## Panel A: Tail probability

Target: P(pafo_score(theta,Z)>tau). Values are capped probability bounds in [0,1]; uncapped Gao/MRO diagnostics are in the CSV.

| rho | PAFO/P2L on PAFO model | Gao ramp on Full-CVXPy model | MRO ramp on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.4072 | 1 |  |
| 0.000316 | 0.3995 | 1 |  |
| 0.001 | 0.4033 | 1 |  |
| 0.00316 | 0.4014 | 1 |  |
| 0.01 | 0.4053 | 1 |  |
| 0.0316 | 0.411 | 1 |  |
| 0.1 | 0.4809 | 1 |  |

## Panel B: Original task-loss mean

Target: E[task loss]. PAFO is the deterministic conversion from its P2L tail event; Gao/MRO columns are original mean-loss bounds support-capped over the declared transformed support.

| rho | PAFO converted mean on PAFO model | Gao task mean on Full-CVXPy model | MRO task mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 3.712 | 37.4 |  |
| 0.000316 | 3.595 | 36.33 |  |
| 0.001 | 3.633 | 33.6 |  |
| 0.00316 | 3.69 | 27.85 |  |
| 0.01 | 3.356 | 21.28 |  |
| 0.0316 | 2.851 | 13.18 |  |
| 0.1 | 1.333 | 4.14 |  |

## Panel C: PAFO active-score mean

Target: E[pafo active score]. For regression this equals the task-loss panel; for classification it uses Gao's active-score family without the ramp factor.

| rho | PAFO converted score mean | Gao score mean on Full-CVXPy model | MRO score mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 3.712 | 37.4 |  |
| 0.000316 | 3.595 | 36.33 |  |
| 0.001 | 3.633 | 33.6 |  |
| 0.00316 | 3.69 | 27.85 |  |
| 0.01 | 3.356 | 21.28 |  |
| 0.0316 | 2.851 | 13.18 |  |
| 0.1 | 1.333 | 4.14 |  |
