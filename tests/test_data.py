import numpy as np
import pytest

from seqagents import data


def test_load_imdb_offsets_ids_and_maps_rare_words_to_oov(imdb_npz):
    x, y, tx, ty = data.load_imdb(imdb_npz, vocab_size=20)
    assert len(x) == 60 and len(tx) == 20
    assert all(r[0] == data.START for r in x)
    allids = np.concatenate(x)
    assert allids.max() < 20 and data.OOV in allids
    raw, _, _, _ = data.load_imdb(imdb_npz, vocab_size=None)
    assert np.concatenate(raw).max() == 39 + data.INDEX_FROM


def test_load_imdb_shuffle_is_deterministic(imdb_npz):
    a = data.load_imdb(imdb_npz)
    b = data.load_imdb(imdb_npz)
    assert all(np.array_equal(p, q) for p, q in zip(a[0], b[0], strict=True))
    assert np.array_equal(a[1], b[1])


def test_pad_pre_pads_and_keeps_the_last_tokens():
    seqs = [np.array([1, 2, 3]), np.arange(1, 8)]
    out = data.pad(seqs, 5)
    assert out.tolist() == [[0, 0, 1, 2, 3], [3, 4, 5, 6, 7]]
    assert out.dtype == np.int32


def test_text_split_is_stratified_80_20(imdb_npz):
    s = data.text_split(imdb_npz, vocab_size=50, maxlen=16, val_size=0.2, seed=7)
    assert s.x_train.shape == (48, 16) and s.x_val.shape == (12, 16) and s.x_test.shape == (20, 16)
    assert s.y_val.mean() == pytest.approx(0.5)
    assert len(s.lengths_train) == 48


def test_tokenize_lab_mode_keeps_punctuation():
    text = "This movie was terrible. Would NEVER watch again!"
    assert "terrible." in data.tokenize(text, strip_punctuation=False)
    assert data.tokenize(text) == ["this", "movie", "was", "terrible", "would", "never", "watch",
                                   "again"]  # fmt: skip
    assert data.tokenize("it's great") == ["it's", "great"]


def test_encode_review_matches_training_encoding(word_index):
    row = data.encode_review("The terrible movie", word_index, vocab_size=5000, maxlen=6)
    assert row.tolist() == [[0, 0, 1, 4, 303, 20]]
    # beyond the vocabulary, and unknown, both become OOV
    row = data.encode_review("awesome zzz", word_index, vocab_size=5000, maxlen=3)
    assert row.tolist() == [[1, 2, 2]]


def test_punctuation_turns_known_words_into_oov(word_index):
    text = "terrible. great!"
    assert data.oov_rate(text, word_index, strip_punctuation=False) == 1.0
    assert data.oov_rate(text, word_index) == 0.0


def test_make_windows_mirrors_the_lab_off_by_one():
    X, y = data.make_windows(np.arange(20.0), look_back=12)
    assert X.shape == (7, 12)
    assert X[0].tolist() == list(range(12)) and y[0] == 12
    assert y[-1] == 18  # the final value (19) is never a target, as in the lab
    with pytest.raises(ValueError):
        data.make_windows(np.arange(5.0), look_back=12)


def test_series_split_scales_on_training_months_only(series_csv):
    s = data.load_series(series_csv, "2000-01-01", "2009-12-01")
    sp = data.series_split(s, look_back=12)
    assert len(s) == 120 and sp.n_fit == 76
    assert sp.scaled[: sp.n_fit].min() == pytest.approx(0) and sp.scaled[
        : sp.n_fit
    ].max() == pytest.approx(1)
    n = len(sp.y_train) + len(sp.y_val) + len(sp.y_test)
    assert n == 120 - 12 - 1 and len(sp.y_train) == int(0.64 * n)
    # targets line up with the rows they are taken from
    assert np.allclose(sp.inverse(sp.y_val), s.iloc[sp.val_rows].to_numpy())
    assert np.allclose(sp.inverse(sp.y_test), s.iloc[sp.test_rows].to_numpy())


def test_load_series_rejects_empty_range(series_csv):
    with pytest.raises(ValueError):
        data.load_series(series_csv, "1980-01-01", "1981-01-01")
