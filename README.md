# Panchecker Fraud Case Starter

This repository contains:

- `fraud_case_solution.md`: complete response to the 8 required fraud-case questions (cleaning, model, variable selection, performance, risk factors, controls, and success measurement).
- `train_fraud_model.py`: reproducible fraud baseline pipeline with data cleaning, outlier capping, collinearity handling, threshold optimization, and evaluation output.

## Quick run

```bash
python train_fraud_model.py --csv /path/to/transactions.csv
```

## Useful options

```bash
python train_fraud_model.py --csv /path/to/transactions.csv --max-rows 200000
python train_fraud_model.py --csv /path/to/transactions.csv --min-precision 0.90 --corr-threshold 0.93
```

## Output highlights

The script reports:
- PR-AUC and ROC-AUC
- threshold selected at precision constraint
- confusion matrix + classification report
- precision@K
- top missingness fields
- dropped multicollinear columns
- top features by logistic coefficient magnitude
