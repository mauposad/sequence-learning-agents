import numpy as np
import pytest

from seqagents.metrics import binary_metrics, paired_difference, regression_metrics, summarize


def test_binary_metrics_threshold_and_unbounded_scores():
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, np.array([-3.0, 0.4, 0.6, 7.0]))
    assert m == {"accuracy": 1.0, "auc": 1.0}
    assert binary_metrics(y, np.array([0.5, 0.5, 0.5, 0.5]))["accuracy"] == 0.5
    assert binary_metrics(np.ones(3), np.ones(3))["auc"] is None


def test_regression_metrics():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert m["mse"] == pytest.approx(4 / 3) and m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(4 / 3)) and m["r2"] == pytest.approx(-1.0)


def test_summarize_uses_sample_sd_and_skips_none():
    s = summarize([1.0, None, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(np.sqrt(2)) and s["values"] == [1, 3]
    assert summarize([None])["mean"] is None
    assert summarize([5.0])["std"] == 0.0


def test_paired_difference_counts_wins():
    d = paired_difference([0.9, 0.8, 0.7], [0.85, 0.85, 0.6])
    assert d["a_wins"] == 2 and d["n"] == 3 and d["mean"] == pytest.approx(1 / 30)
