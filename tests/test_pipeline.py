import json

import numpy as np
import pytest

from seqagents import cli
from seqagents.config import load_config

CONFIG = """
seed = 7
[paths]
imdb_npz = "data/raw/imdb.npz"
word_index = "data/raw/imdb_word_index.json"
series_csv = "data/fred/SERIES.csv"
cache_dir = "models/cache"
reports_dir = "reports"
site_dir = "docs"
[text]
vocab_size = 50
maxlen = 16
val_size = 0.2
epochs = 1
batch_size = 16
models = ["rnn", "lstm", "lstm_l2"]
[series]
series_id = "SERIES"
start = "2000-01-01"
end = "2009-11-01"
look_back = 12
train_frac = 0.64
val_frac = 0.80
epochs = 2
batch_size = 16
models = ["rnn", "lstm"]
arima_order = [1, 1, 1]
arima_seasonal = [0, 1, 1, 12]
[extended]
text_models = ["rnn_sigmoid"]
text_seeds = 2
l2_grid = [0.0, 1e-3, 1e-2]
l2_seeds = 2
text_long_epochs = 2
series_seeds = 2
[quick]
text_n_train = 40
"""


@pytest.fixture
def project(tmp_path, imdb_npz, series_csv, word_index):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    imdb_npz.rename(raw / "imdb.npz")
    (raw / "imdb_word_index.json").write_text(json.dumps(word_index))
    (tmp_path / "data" / "fred").mkdir()
    series_csv.rename(tmp_path / "data" / "fred" / "SERIES.csv")
    cfg_path = tmp_path / "pipeline.toml"
    cfg_path.write_text(CONFIG)
    return tmp_path, cfg_path


def test_pipeline_end_to_end(project, monkeypatch):
    root, cfg_path = project
    monkeypatch.setattr("seqagents.cli.load_config", lambda p: load_config(p, root=root))
    cli.main(["ingest", "eda", "train", "-c", str(cfg_path), "--quick"])

    eda = json.loads((root / "reports" / "eda.json").read_text())
    assert eda["text"]["n_train_reviews"] == 60 and eda["text"]["positive_share_train"] == 0.5
    assert 0 <= eda["text"]["oov_token_share"] <= 1
    assert len(eda["series"]["seasonal_profile_pct"]) == 12 and len(eda["series"]["acf_diff"]) == 24
    for name in ("review_lengths", "vocab_coverage", "polar_words", "series_overview",
                 "seasonal_profile", "autocorrelation"):  # fmt: skip
        assert (root / "reports" / "figures" / "eda" / f"{name}.png").stat().st_size > 0

    r = json.loads((root / "reports" / "results.json").read_text())
    assert r["meta"]["quick"] is True and r["meta"]["n_text_train"] == 40
    t = r["text"]
    assert set(t["models"]) == {"rnn", "lstm", "lstm_l2", "rnn_sigmoid"}
    assert t["models"]["lstm"]["params"] == 50 * 36 + 4 * 26 * (36 + 26 + 1) + 27
    assert t["models"]["rnn_sigmoid"]["extension"] is True
    assert len(t["models"]["rnn"]["history"]["val_loss"]) == 1
    assert 0 <= t["bow"]["val"]["auc"] <= 1
    assert t["bow"]["val"] == t["bow"]["val_shuffled"]  # order-free by construction
    assert t["seeds"]["lstm"]["n"] == 2 and len(t["seeds"]["lstm"]["val_auc"]["values"]) == 2
    assert t["paired"]["lstm_vs_lstm_l2"]["auc"]["n"] == 2
    assert [row["l2"] for row in t["l2_sweep"]] == [0.0, 1e-3, 1e-2]
    # seed 0 of the sweep at l2 = 0 is the lab's LSTM fit
    assert t["l2_sweep"][0]["val_auc"]["values"][0] == t["models"]["lstm"]["val"]["auc"]
    assert len(t["long"]["lstm"]["history"]["val_auc"]) == 2

    s = r["series"]
    assert s["arima"]["params"] == 4
    assert set(s["baselines"]) == {"persistence", "seasonal_naive"}
    assert s["models"]["rnn"]["params"] == 755 and s["models"]["lstm"]["params"] == 2_939
    assert len(s["models"]["lstm"]["history"]["val_loss"]) == 2
    assert s["seeds"]["rnn"]["n"] == 2 and 0 <= s["seeds"]["rnn"]["beats_arima_test"] <= 2
    assert len(s["forecasts"]["dates"]) == len(s["forecasts"]["actual"]) == s["sizes"]["test"]
    assert s["next_month"]["month"] == "2009-12" and s["next_month"]["actual"] is not None
    assert s["next_month"]["lstm"] is not None
    assert set(r["shuffle"]["text_val_auc"]) == {"rnn", "lstm", "lstm_l2", "rnn_sigmoid", "bow"}
    assert r["notebook"]["text"]["models"]["lstm"]["auc"] == pytest.approx(0.9377)

    from seqagents.pipeline.figures import FIGURES

    for name in FIGURES:
        assert (root / "reports" / "figures" / f"{name}.png").stat().st_size > 0

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cli.main(["agent", "-c", str(cfg_path)])
    ag = json.loads((root / "reports" / "agent.json").read_text())
    assert ag["meta"]["quick"] is True and ag["transcripts"] is None
    assert "GEMINI_API_KEY" in ag["transcripts_skipped"]
    assert ag["forecast"]["month"] == "2009-12"
    assert ag["forecast"]["lstm"] == pytest.approx(s["next_month"]["lstm"], rel=1e-4)
    assert all(0 <= row["fixed"]["p_positive"] <= 1 for row in ag["tool_checks"])

    cli.main(["report", "-c", str(cfg_path)])
    html = (root / "docs" / "index.html").read_text()
    assert "Key findings" in html and "report-data" in html and "Replication check" in html
    assert (root / "docs" / ".nojekyll").exists()
    assert (root / "docs" / "assets" / "series_overview.png").exists()
    assert "{{" not in html and "{%" not in html

    # a second run is served from the cache and reproduces the same numbers
    cli.main(["train", "-c", str(cfg_path), "--quick"])
    again = json.loads((root / "reports" / "results.json").read_text())
    assert again["text"]["seeds"] == t["seeds"] and again["series"]["seeds"] == s["seeds"]
    assert np.isfinite(again["meta"]["runtime_seconds"])


def test_cli_rejects_unknown_stage():
    with pytest.raises(SystemExit):
        cli.main(["deploy"])


def test_report_filters():
    from seqagents.pipeline.report import make_env

    f = make_env().filters
    assert f["s3"](-0.0004) == "+0.000" and f["s3"](0.0123) == "+0.012"
    assert f["pct"](None) == "—" and f["pct"](0.123) == "12.3%"
    assert f["sci"](0.0) == "0" and f["sci"](1e-3) == "0.001"


def test_replication_flags_values_outside_the_seed_range():
    from seqagents.pipeline.report import replication_rows

    def seeds(lo, hi):
        return {"values": [lo, hi], "min": lo, "max": hi}

    metric = {"auc": 0.9, "accuracy": 0.8}
    r2 = {"r2": 0.8}
    nb = {
        "text": {"models": {k: metric for k in ("rnn", "lstm", "lstm_l2")}},
        "series": {"arima_after_fit_cut": r2,
                   "models": {k: {"val": r2, "test": r2} for k in ("arima", "rnn", "lstm")}},
        "shuffle": {"text_lstm_val_auc": {"shuffled": 0.9},
                    "series_lstm_test_r2": {"shuffled": 0.8}},
    }  # fmt: skip
    text_one = {"val_auc": seeds(0.85, 0.95), "val_accuracy": seeds(0.7, 0.797),
                "val_shuffled_auc": seeds(0.85, 0.95)}  # fmt: skip
    series_one = {"val_r2": seeds(0.5, 0.6), "test_r2": seeds(0.797, 0.81),
                  "test_shuffled_r2": seeds(0.5, 0.6)}  # fmt: skip
    text_seeds = {k: text_one for k in ("rnn", "lstm", "lstm_l2")}
    series_seeds = {k: series_one for k in ("rnn", "lstm")}
    r = {
        "notebook": nb,
        "text": {"models": {k: {"label": k, "val": metric} for k in ("rnn", "lstm", "lstm_l2")},
                 "seeds": text_seeds},
        "series": {"arima": {"after_fit_cut": r2, "val": r2, "test": r2},
                   "models": {k: {"val": r2, "test": r2} for k in ("rnn", "lstm")},
                   "seeds": series_seeds},
        "shuffle": {"text_val_auc": {"lstm": {"shuffled": 0.9}},
                    "series_r2": {"lstm": {"test": {"shuffled": 0.8}}}},
    }  # fmt: skip
    rows = {row["metric"]: row for row in replication_rows(r)}
    assert not rows["rnn: validation AUC"]["outside"]  # inside the range
    assert not rows["lstm: validation accuracy"]["outside"]  # 0.003 past the max: tolerated
    assert rows["B2 · LSTM: validation R²"]["outside"]  # 0.8 vs 0.5-0.6
    assert not rows["B2 · LSTM: test R²"]["outside"]  # 0.8 vs 0.797-0.81
    assert not rows["ARIMA: test R²"]["outside"]  # no seeds: never flagged
