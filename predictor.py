"""Lightweight forecasting helpers using only the Python standard library."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


def linear_regression_coefficients(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Return slope and intercept for y = slope * x + intercept."""
    if len(points) < 2:
        raise ValueError("At least two points are required for regression.")

    n = float(len(points))
    sum_x = sum(x for x, _ in points)
    sum_y = sum(y for _, y in points)
    sum_xy = sum(x * y for x, y in points)
    sum_x2 = sum(x * x for x, _ in points)

    denominator = (n * sum_x2) - (sum_x * sum_x)
    if denominator == 0:
        raise ValueError("Cannot fit regression when all x values are identical.")

    slope = ((n * sum_xy) - (sum_x * sum_y)) / denominator
    intercept = (sum_y - (slope * sum_x)) / n
    return slope, intercept


def predict_next_price(prices: Sequence[float]) -> float:
    """Predict next value using simple linear regression over index/time."""
    if len(prices) < 5:
        raise ValueError("Need at least 5 prices for a stable prediction.")

    points = [(float(i), float(price)) for i, price in enumerate(prices)]
    slope, intercept = linear_regression_coefficients(points)
    next_x = float(len(prices))
    return (slope * next_x) + intercept


def mean_absolute_error(actual: Iterable[float], predicted: Iterable[float]) -> float:
    actual_list: List[float] = [float(v) for v in actual]
    pred_list: List[float] = [float(v) for v in predicted]
    if not actual_list or len(actual_list) != len(pred_list):
        raise ValueError("Actual and predicted must be non-empty and same length.")

    total = sum(abs(a - p) for a, p in zip(actual_list, pred_list))
    return total / len(actual_list)


def backtest_mae(prices: Sequence[float], train_ratio: float = 0.8) -> float:
    """Backtest one-step-ahead forecast on holdout period."""
    if len(prices) < 10:
        raise ValueError("Need at least 10 points for backtesting.")

    split_index = int(len(prices) * train_ratio)
    if split_index < 5 or split_index >= len(prices):
        raise ValueError("Invalid split; adjust train_ratio or provide more data.")

    preds = []
    actuals = []
    for i in range(split_index, len(prices)):
        history = prices[:i]
        preds.append(predict_next_price(history))
        actuals.append(prices[i])

    return mean_absolute_error(actuals, preds)
