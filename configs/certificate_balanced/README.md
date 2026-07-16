# Balanced theorem-valid certificate configs

These configs record the temporary theorem-valid parameter choices that preserved useful empirical behavior for logistic, SVM, and Huber while keeping PAFO bounds valid and tighter than the available benchmarks.

Epsilon regression is intentionally excluded because the attempted balanced settings either restored empirical RMSE but failed certificate validity, or restored certificate validity but reintroduced the high-rho RMSE collapse.

Run individual configs with:

```bash
python3 scripts/run_certificate_experiment.py --config configs/certificate_balanced/svm_mnist.yaml
```

The suite file lists the retained configs:

```bash
cat configs/certificate_balanced/main_suite.yaml
```
