import numpy as np

from seqagents import experiments as ex


def test_l2_sweep_reuses_the_lab_specs():
    specs = ex.text_specs()
    assert ex.lstm_l2_spec(0.0).kwargs == specs["lstm"].kwargs
    assert ex.lstm_l2_spec(1e-3).kwargs == specs["lstm_l2"].kwargs
    assert specs["rnn"].kwargs["sigmoid"] is False and specs["rnn_sigmoid"].extension


def test_fingerprint_changes_with_content_and_dtype():
    a = np.arange(6)
    assert ex.fingerprint(a) == ex.fingerprint(a.copy())
    assert ex.fingerprint(a) != ex.fingerprint(a[::-1])
    assert ex.fingerprint(a) != ex.fingerprint(a.astype(np.int32))


def _fit(cache, x, y, **kw):
    spec = ex.series_specs(look_back=4)["rnn"]
    return ex.fit_keras(
        spec, x, y, {"val": x[:5], "train": x}, validation=(x[:5], y[:5]),
        epochs=2, batch_size=8, seed=1, cache=cache, tag="t", **kw,
    )  # fmt: skip


def test_cache_serves_the_second_call(tmp_path):
    rng = np.random.default_rng(0)
    x, y = rng.random((24, 4, 1)), rng.random(24)
    cache = ex.Cache(tmp_path)
    first = _fit(cache, x, y, save_weights=True)
    assert not first.cached and first.preds["val"].shape == (5,)
    assert len(first.meta["history"]["val_loss"]) == 2
    second = _fit(cache, x, y, save_weights=True)
    assert second.cached and np.array_equal(first.preds["train"], second.preds["train"])
    model = ex.load_model(ex.series_specs(4)["rnn"], cache.weights_path(first.key))
    assert np.allclose(model.predict(x, verbose=0).ravel(), first.preds["train"], atol=1e-5)
    # different data -> different key
    assert not _fit(cache, x + 1, y).cached


def test_epoch_auc_is_recorded():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 50, size=(32, 10))
    y = np.tile([0, 1], 16)
    spec = ex.text_specs(maxlen=10)["rnn"]
    fit = ex.fit_keras(spec, x, y, {}, validation=(x, y), epochs=2, batch_size=16, seed=0,
                       cache=ex.Cache(None), tag="t", epoch_auc=True)  # fmt: skip
    assert len(fit.meta["history"]["val_auc"]) == 2


def test_shuffle_tokens_keeps_padding_and_multiset():
    x = np.array([[0, 0, 1, 5, 6, 7], [0, 0, 0, 0, 0, 9]])
    out = ex.shuffle_tokens(x, np.random.default_rng(0))
    assert (out[:, :2] == 0).all() and out[1].tolist() == x[1].tolist()
    assert sorted(out[0, 2:]) == [1, 5, 6, 7]


def test_lab_shuffles_are_deterministic_and_permute_within_rows():
    rng = np.random.default_rng(1)
    text = rng.integers(1, 9, size=(4, 6))
    ts_val, ts_test = rng.random((3, 12)), rng.random((2, 12))
    a, b = (
        ex.lab_shuffles(text, ts_val, ts_test, 2027),
        ex.lab_shuffles(text, ts_val, ts_test, 2027),
    )
    assert all(np.array_equal(p, q) for p, q in zip(a, b, strict=True))
    assert np.allclose(np.sort(a[1], axis=1), np.sort(ts_val, axis=1))
    assert not np.allclose(a[2], ts_test)
