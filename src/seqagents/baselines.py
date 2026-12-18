"""Forecasting baselines for the electricity series.

``arima_one_step`` is the lab's ARIMA(1,1,1)(0,1,1)12: fitted on the first 64% of months,
then run over the whole series with those parameters fixed, giving one-step-ahead
forecasts. ``persistence`` and ``seasonal_naive`` (extensions) need no fitting at all:
next month = this month, and next month = the same month last year. They show how much
of any model's R² is just the series' strong annual cycle.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ArimaResult:
    one_step: pd.Series  # one-step-ahead prediction for every month
    n_params: int
    next_month: float  # forecast for the month after the series ends


def arima_one_step(
    series: pd.Series,
    n_fit: int,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal: tuple[int, int, int, int] = (0, 1, 1, 12),
) -> ArimaResult:
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = series.copy()
        y.index = pd.DatetimeIndex(y.index, freq="MS")
        fitted = ARIMA(y.iloc[:n_fit], order=order, seasonal_order=seasonal).fit()
        applied = fitted.apply(y)
        one_step = applied.predict()
        next_month = float(np.asarray(applied.forecast(1))[0])
    return ArimaResult(one_step=one_step, n_params=len(fitted.params), next_month=next_month)


def persistence(X: np.ndarray) -> np.ndarray:
    """Next value = the last value of the window."""
    return np.asarray(X)[:, -1].ravel()


def seasonal_naive(X: np.ndarray, period: int = 12) -> np.ndarray:
    """Next value = the value one ``period`` earlier (needs windows of at least ``period``)."""
    X = np.asarray(X)
    if X.shape[1] < period:
        raise ValueError(f"window of {X.shape[1]} is shorter than the period {period}")
    return X[:, -period].ravel()
