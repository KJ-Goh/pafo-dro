# Certificate bound comparison

Lower is better within each panel. Each row is a marginal certificate, not a simultaneous statement over all rho values.

## Panel A: Tail probability

Target: P(pafo_score(theta,Z)>tau). Values are capped probability bounds in [0,1]; uncapped Gao/MRO diagnostics are in the CSV.

| rho | PAFO/P2L on PAFO model | Gao ramp on Full-CVXPy model | MRO ramp on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.3585 | 1 | 1 |
| 0.000316 | 0.2584 | 1 | 1 |
| 0.001 | 0.3101 | 1 | 1 |
| 0.00316 | 0.2601 | 1 | 1 |
| 0.01 | 0.2527 | 1 | 1 |
| 0.0316 | 0.2631 | 1 | 1 |
| 0.1 | 0.264 | 1 | 1 |

## Panel B: Original task-loss mean

Target: E[task loss]. PAFO is the deterministic conversion from its P2L tail event; Gao/MRO columns are original mean-loss bounds support-capped over the declared transformed support.

| rho | PAFO converted mean on PAFO model | Gao task mean on Full-CVXPy model | MRO task mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.2494 | 0.5871 | 0.3567 |
| 0.000316 | 0.2037 | 0.5829 | 0.3567 |
| 0.001 | 0.2282 | 0.572 | 0.3567 |
| 0.00316 | 0.1837 | 0.5521 | 0.3567 |
| 0.01 | 0.1813 | 0.5304 | 0.3567 |
| 0.0316 | 0.175 | 0.5136 | 0.3567 |
| 0.1 | 0.1636 | 0.4511 | 0.3567 |

## Panel C: PAFO active-score mean

Target: E[pafo active score]. For regression this equals the task-loss panel; for classification it uses Gao's active-score family without the ramp factor.

| rho | PAFO converted score mean | Gao score mean on Full-CVXPy model | MRO score mean on MRO model |
|---:|---:|---:|---:|
| 0.0001 | 0.2494 | 0.5871 | 0.3567 |
| 0.000316 | 0.2037 | 0.5829 | 0.3567 |
| 0.001 | 0.2282 | 0.572 | 0.3567 |
| 0.00316 | 0.1837 | 0.5521 | 0.3567 |
| 0.01 | 0.1813 | 0.5304 | 0.3567 |
| 0.0316 | 0.175 | 0.5136 | 0.3567 |
| 0.1 | 0.1636 | 0.4511 | 0.3567 |
