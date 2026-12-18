import numpy as np
import pandas as pd
import pytest

from seqagents import baselines, data


def test_naive_forecasts_read_the_right_lag():
    X, y = data.make_windows(np.arange(30.0), look_back=12)
    assert np.array_equal(baselines.persistence(X), y - 1)
    assert np.array_equal(baselines.seasonal_naive(X), y - 12)
    with pytest.raises(ValueError):
        baselines.seasonal_naive(X[:, :6])


def test_seasonal_naive_is_exact_on_a_pure_cycle():
    t = np.arange(60)
    X, y = data.make_windows(np.sin(2 * np.pi * t / 12), 12)
    assert np.allclose(baselines.seasonal_naive(X), y)


def test_arima_tracks_a_seasonal_series(series_csv):
    s = data.load_series(series_csv, "2000-01-01", "2009-12-01")
    res = baselines.arima_one_step(s, n_fit=76)
    assert res.n_params == 4
    assert len(res.one_step) == len(s)
    tail = slice(76, None)
    err = np.mean((res.one_step.iloc[tail].to_numpy() - s.iloc[tail].to_numpy()) ** 2)
    assert err < np.var(s.iloc[tail].to_numpy())  # better than the mean
    assert np.isfinite(res.next_month)
    assert isinstance(res.one_step.index, pd.DatetimeIndex)
