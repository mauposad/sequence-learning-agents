import pytest

from seqagents.config import DEFAULT_CONFIG, load_config


def test_default_config_matches_the_lab_protocol():
    cfg = load_config(DEFAULT_CONFIG)
    s = cfg.study
    assert cfg.seed == 2027
    assert (s.vocab_size, s.maxlen, s.text_epochs, s.text_batch_size) == (5000, 200, 5, 128)
    assert s.text_models == ("rnn", "lstm", "lstm_l2")
    assert (s.look_back, s.series_epochs, s.series_batch_size) == (12, 200, 32)
    assert s.arima_order == (1, 1, 1) and s.arima_seasonal == (0, 1, 1, 12)
    assert 0.0 in s.l2_grid and 1e-3 in s.l2_grid
    assert cfg.agent.provider == "google_genai"


def test_quick_overrides_only_budgets(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    q = cfg.for_run(quick=True).study
    assert q.text_epochs < cfg.study.text_epochs and q.text_n_train is not None
    assert q.text_models == cfg.study.text_models and q.look_back == cfg.study.look_back
    assert cfg.for_run(quick=False) is cfg
    assert cfg.with_cache_dir(tmp_path).paths.cache_dir == tmp_path


def test_unknown_quick_key_is_rejected(tmp_path):
    text = DEFAULT_CONFIG.read_text().replace("[quick]", "[quick]\nepochz = 1")
    path = tmp_path / "c.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="epochz"):
        load_config(path)
