"""Train and evaluate a fraud detection baseline on a large transaction CSV.

Usage:
    python train_fraud_model.py --csv /path/to/transactions.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_NUM_COLS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
ENGINEERED_NUM_COLS = [
    "error_balance_orig",
    "error_balance_dest",
    "is_orig_empty",
    "is_dest_empty",
]
CAT_COLS = ["type"]
TARGET_COL = "isFraud"


@dataclass
class ThresholdResult:
    threshold: float
    precision: float
    recall: float


def load_data(csv_path: str, max_rows: int | None = None) -> pd.DataFrame:
    dtype_map = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
    }
    df = pd.read_csv(csv_path, dtype=dtype_map, nrows=max_rows)

    df["error_balance_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
    df["error_balance_dest"] = df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
    df["is_orig_empty"] = (df["oldbalanceOrg"] == 0).astype("int8")
    df["is_dest_empty"] = (df["oldbalanceDest"] == 0).astype("int8")

    return df


def missingness_report(df: pd.DataFrame) -> pd.Series:
    return (df.isna().mean() * 100.0).sort_values(ascending=False)


def cap_outliers(df: pd.DataFrame, numeric_cols: list[str], lower_q: float = 0.001, upper_q: float = 0.999) -> pd.DataFrame:
    clipped = df.copy()
    for col in numeric_cols:
        lower = clipped[col].quantile(lower_q)
        upper = clipped[col].quantile(upper_q)
        clipped[col] = clipped[col].clip(lower=lower, upper=upper)
    return clipped


def drop_high_correlation(df: pd.DataFrame, numeric_cols: list[str], threshold: float = 0.95) -> list[str]:
    corr = df[numeric_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return [col for col in numeric_cols if col not in to_drop]


def build_pipeline(num_cols: list[str]) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, CAT_COLS),
        ]
    )

    model = LogisticRegression(max_iter=200, class_weight="balanced", n_jobs=-1)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def select_threshold_at_precision(y_true: np.ndarray, y_score: np.ndarray, min_precision: float = 0.85) -> ThresholdResult:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    valid_idx = np.where(precision[:-1] >= min_precision)[0]

    if len(valid_idx) == 0:
        best = int(np.argmax(precision[:-1]))
    else:
        best = int(valid_idx[np.argmax(recall[valid_idx])])

    return ThresholdResult(
        threshold=float(thresholds[best]),
        precision=float(precision[best]),
        recall=float(recall[best]),
    )


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    k = min(k, len(y_true))
    idx = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[idx]))


def top_coefficients(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model: LogisticRegression = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    coefs = model.coef_[0]

    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    return coef_df.sort_values("abs_coef", ascending=False).head(top_n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a fraud detection baseline model")
    parser.add_argument("--csv", required=True, help="Path to CSV dataset")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick experiments")
    parser.add_argument("--min-precision", type=float, default=0.85, help="Minimum precision constraint for threshold selection")
    parser.add_argument("--corr-threshold", type=float, default=0.95, help="Correlation threshold for dropping collinear numeric features")
    args = parser.parse_args()

    df = load_data(args.csv, args.max_rows)
    all_num_cols = BASE_NUM_COLS + ENGINEERED_NUM_COLS

    miss = missingness_report(df[all_num_cols + CAT_COLS + [TARGET_COL]])
    df = cap_outliers(df, all_num_cols)

    selected_num_cols = drop_high_correlation(df, all_num_cols, threshold=args.corr_threshold)
    dropped_num_cols = sorted(set(all_num_cols) - set(selected_num_cols))

    X = df[selected_num_cols + CAT_COLS]
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(selected_num_cols)
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)

    threshold_info = select_threshold_at_precision(y_test, y_proba, min_precision=args.min_precision)
    y_pred = (y_proba >= threshold_info.threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)

    print(f"Rows used: {len(df):,}")
    print(f"Fraud rate: {np.mean(y):.6f}")
    print(f"PR-AUC: {pr_auc:.5f}")
    print(f"ROC-AUC: {roc_auc:.5f}")
    print(
        f"Selected threshold @ precision>={args.min_precision:.2f}: {threshold_info.threshold:.5f} "
        f"(precision={threshold_info.precision:.4f}, recall={threshold_info.recall:.4f})"
    )
    print("\nConfusion matrix at selected threshold [tn fp; fn tp]:")
    print(cm)
    print("\nClassification report at selected threshold:")
    print(classification_report(y_test, y_pred, digits=4))

    print("\nPrecision@K:")
    for k in [100, 1000, 5000]:
        print(f"  P@{k}: {precision_at_k(y_test, y_proba, k):.4f}")

    print("\nMissingness report (% top 10):")
    print(miss.head(10).to_string())

    print("\nDropped numeric columns due to high correlation:")
    print(dropped_num_cols if dropped_num_cols else "None")

    print("\nTop features by absolute logistic coefficient:")
    print(top_coefficients(pipeline, top_n=12).to_string(index=False))


if __name__ == "__main__":
    main()
