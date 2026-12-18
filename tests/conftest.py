import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def imdb_npz(tmp_path):
    """A raw imdb.npz in Keras' on-disk format: ragged word ids (1 = most frequent word)."""
    rng = np.random.default_rng(0)

    def make(n):
        y = np.tile([0, 1], n // 2)
        x = np.empty(n, dtype=object)
        for i in range(n):
            # positive reviews lean on word 5, negative on word 6, so a model can learn something
            ids = list(rng.integers(1, 40, size=rng.integers(5, 30)))
            ids += [5 if y[i] else 6] * 3
            x[i] = ids
        return x, y

    x_train, y_train = make(60)
    x_test, y_test = make(20)
    path = tmp_path / "imdb.npz"
    np.savez(path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return path


@pytest.fixture
def word_index():
    return {"the": 1, "movie": 17, "terrible": 300, "great": 80, "boring": 4000, "awesome": 9000}


@pytest.fixture
def series_csv(tmp_path):
    """Ten years of a seasonal monthly series in FRED's CSV layout."""
    dates = pd.date_range("2000-01-01", periods=120, freq="MS")
    t = np.arange(120)
    values = (
        100
        + 0.05 * t
        + 10 * np.sin(2 * np.pi * t / 12)
        + np.random.default_rng(1).normal(0, 1, 120)
    )
    path = tmp_path / "SERIES.csv"
    pd.DataFrame({"observation_date": dates.strftime("%Y-%m-%d"), "SERIES": values}).to_csv(
        path, index=False
    )
    return path
