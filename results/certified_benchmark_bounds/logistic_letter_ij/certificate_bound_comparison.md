# DRLR-LPADMM certificate comparison

Clean theorem-valid logistic track. DRLR native paper status refers only to the fixed-penalty averaged inner LP-ADMM run; population bounds are Gao bounds applied to the returned DRLR model.

| rho | pafo_bound | gao_mean_bound | gao_ramp_bound | drlr_objective_lower | drlr_objective_upper | drlr_certified_full_gap | drlr_full_empirical_gap_certificate_valid | drlr_paper_native_inner_theorem_valid | drlr_gao_mean_bound | drlr_gao_ramp_bound | drlr_test_accuracy | drlr_time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0001 | 0.407181 | 749.881 | 1 | 0 | 0.561852 | 0.561852 | True | True | 749.88 | 1 | 0.929712 | 0.377133 |
| 0.000316228 | 0.399452 | 749.881 | 1 | 0 | 0.561852 | 0.561852 | True | True | 749.88 | 1 | 0.929712 | 0.375063 |
| 0.001 | 0.403318 | 749.881 | 1 | 0 | 0.561852 | 0.561852 | True | True | 749.88 | 1 | 0.929712 | 0.371254 |
| 0.00316228 | 0.401386 | 749.885 | 1 | 0 | 0.561852 | 0.561852 | True | True | 749.88 | 1 | 0.929712 | 0.371596 |
| 0.01 | 0.40525 | 749.912 | 1 | 0 | 0.561852 | 0.561852 | True | True | 749.88 | 1 | 0.929712 | 0.372511 |
| 0.0316228 | 0.41104 | 749.982 | 1 | 0 | 0.587052 | 0.587052 | True | True | 749.902 | 1 | 0.926518 | 0.275747 |
| 0.1 | 0.48089 | 750.187 | 1 | 0 | 0.667394 | 0.667394 | True | True | 750.143 | 1 | 0.900958 | 0.485807 |