# Fraud Detection Case Execution Plan (6.36M rows, 10 columns)

This document answers the eight required questions and defines a practical, production-oriented fraud analytics workflow.

## 1) Data cleaning: missing values, outliers, and multicollinearity

### 1.1 Missing values
Process:
1. Compute missing-rate per column.
2. For numeric fields (`amount`, balances), impute with median.
3. For categorical fields (`type`), impute with mode.
4. Add missing-indicator flags where missingness is business-informative (optional but recommended).

Rationale:
- Median/mode are robust and scale well to 6.3M rows.
- Missing indicators can improve fraud detection if data sparsity itself is suspicious.

### 1.2 Outliers
Process:
1. Do not remove high-value transactions blindly (many frauds are naturally extreme).
2. Apply **winsorization/capping** (e.g., 0.1th to 99.9th percentile) to stabilize model training.
3. Keep raw value-derived features and capped variants when needed.

Rationale:
- In fraud, outliers can be signal, not noise.
- Capping controls numerical instability without discarding potentially important cases.

### 1.3 Multicollinearity
Process:
1. Build a correlation matrix for numeric features.
2. Drop one feature from highly correlated pairs (|corr| > 0.95), preserving the more interpretable feature.
3. Re-check variance inflation factor (VIF) only for linear baselines.

Rationale:
- Reduces instability in linear models and coefficient inflation.
- Tree models are less sensitive but still benefit from reduced redundancy.

---

## 2) Fraud detection model (detailed)

### 2.1 Problem framing
- Binary classification (`isFraud` = 1 vs 0).
- Severe class imbalance.
- Objective is not raw accuracy; objective is fraud capture at operationally acceptable false positives.

### 2.2 Feature set
Core fields:
- Time: `step`
- Category: `type`
- Monetary/balance fields: `amount`, old/new origin and destination balances

Engineered features:
- `error_balance_orig = oldbalanceOrg - newbalanceOrig - amount`
- `error_balance_dest = newbalanceDest - oldbalanceDest - amount`
- `is_orig_empty`, `is_dest_empty`

These features capture balance inconsistencies often associated with suspicious transaction behavior.

### 2.3 Candidate model stack
1. **Baseline**: Class-weighted Logistic Regression
   - Fast, interpretable, good benchmark.
2. **Champion candidate**: Gradient-boosted trees (XGBoost/LightGBM or sklearn HistGradientBoosting)
   - Captures non-linearity and feature interactions.
   - Typically better recall at high precision in fraud use-cases.

### 2.4 Data split strategy
- Prefer **time-aware split** to simulate production (train on earlier `step`, validate on later `step`).
- If unavailable, use stratified split.

### 2.5 Decision policy
Use score thresholds tied to action:
- High risk: block + manual review
- Medium risk: step-up authentication
- Low risk: approve + monitor

---

## 3) Variable selection approach
Variable selection was done using three layers:

1. **Business/domain filter**
   - Keep transaction mechanics and balance-change variables known to correlate with fraudulent behavior.

2. **Data-quality filter**
   - Remove leakage-prone direct identifiers (e.g., raw account IDs in baseline).
   - Remove highly collinear numeric duplicates.

3. **Model-based relevance filter**
   - Evaluate importance using coefficient magnitude (logistic baseline) and/or permutation importance.
   - Retain features that consistently improve PR-AUC/recall@precision.

This hybrid method balances interpretability and predictive power.

---

## 4) Model performance demonstration (best toolset)
For imbalanced fraud data, use:

1. **Primary metric: PR-AUC**
2. **Operational metric: Recall at Precision >= target** (e.g., 0.85)
3. **Threshold diagnostics**
   - Confusion matrix at selected threshold
   - Precision, recall, F1 for fraud class
4. **Ranking diagnostics**
   - Precision@K (top alerts by score)
5. **Optional**
   - ROC-AUC (secondary only)
   - Cost-based evaluation:
     \[
     Net\ Benefit = Fraud\ Loss\ Prevented - Investigation\ Cost - Customer\ Friction\ Cost
     \]

---

## 5) Key factors predicting fraudulent customers/transactions
Typical high-impact predictors in this case:
- Transaction type (especially `TRANSFER`, `CASH_OUT`)
- Large `amount`
- Balance inconsistencies (`error_balance_orig`, `error_balance_dest`)
- Zero/near-zero origin or destination balances in suspicious contexts
- Time-pattern anomalies by `step`

---

## 6) Do these factors make sense?
Yes, largely.

Why they make sense:
- Fraud often uses transfer/cash-out pathways to move funds quickly.
- Abnormal balance arithmetic indicates potential manipulation or atypical transaction sequencing.
- Large amounts and unusual balance states align with known fraud modus operandi.

When they may not:
- Legitimate high-value customers can mimic fraud-like amount behavior.
- Infrastructure or data-pipeline issues can create artificial balance inconsistencies.

Therefore, features should be validated with:
- data lineage checks,
- analyst case review,
- stability monitoring over time.

---

## 7) Prevention controls during infrastructure updates
Adopt a defense-in-depth approach:

1. **Transaction risk engine** integrated in real-time pipeline.
2. **Tiered controls** by score (block/challenge/allow).
3. **Velocity rules** (per account/device/IP/time window).
4. **Strong authentication upgrades** for medium-risk cases.
5. **Change-management guardrails**
   - Canary rollout for new fraud models/rules
   - Rollback switch and incident runbook
6. **Data governance**
   - Schema contracts
   - Monitoring for missing fields/drift
7. **Human-in-the-loop review** for top-risk transactions.

---

## 8) How to know if interventions work
Use a post-implementation measurement framework:

### 8.1 KPI tracking (weekly/monthly)
- Fraud capture rate
- False positive rate
- Precision and recall at operational thresholds
- PR-AUC drift
- Analyst throughput and SLA
- Customer friction metrics (challenge rate, abandonment)

### 8.2 Experimental validation
- Champion-challenger testing
- A/B test thresholds/rules when feasible
- Compare cohorts pre-vs-post deployment

### 8.3 Financial impact
- Fraud losses prevented (absolute and %)
- Net savings after ops cost and customer-friction cost

### 8.4 Model risk controls
- Concept/data drift monitoring
- Monthly threshold recalibration
- Periodic retraining with confirmed-label feedback loop

---

## Recommended delivery artifacts
1. Reproducible training script
2. Model card (data, assumptions, limits, thresholds)
3. Monitoring dashboard spec
4. Rollout + rollback playbook
