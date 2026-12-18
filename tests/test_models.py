import numpy as np
import pytest

from seqagents import models


@pytest.mark.parametrize(
    ("kwargs", "params"),
    [
        ({"cell": "rnn", "sigmoid": False}, 181_665),  # Model A1
        ({"cell": "lstm"}, 186_579),  # Model A2
        ({"cell": "lstm", "l2": 1e-3}, 186_579),  # Model A3
        ({"cell": "rnn", "sigmoid": True}, 181_665),  # A1 with the sigmoid fix (ext.)
    ],
)
def test_text_models_match_the_lab_parameter_counts(kwargs, params):
    assert models.build_text(**kwargs).count_params() == params


@pytest.mark.parametrize(("cell", "params"), [("rnn", 755), ("lstm", 2_939)])
def test_series_models_match_the_lab_parameter_counts(cell, params):
    assert models.build_series(cell).count_params() == params


def test_lab_rnn_has_a_linear_output():
    a1 = models.build_text("rnn", sigmoid=False)
    assert a1.layers[-1].activation.__name__ == "linear"
    assert models.build_text("rnn").layers[-1].activation.__name__ == "sigmoid"


def test_l2_is_on_kernel_and_recurrent_weights():
    cell = models.build_text("lstm", l2=1e-3).layers[1]
    assert cell.kernel_regularizer is not None and cell.recurrent_regularizer is not None
    assert models.build_text("lstm").layers[1].kernel_regularizer is None


def test_unknown_names_raise():
    with pytest.raises(ValueError):
        models.build_model("gru", (12, 1))
    with pytest.raises(ValueError):
        models.build("transformer")


def test_one_training_step_is_finite_and_seeding_reproduces():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5000, size=(16, 200))
    y = rng.integers(0, 2, size=16)

    def train():
        models.set_seed(3)
        m = models.build_text("lstm")
        h = m.fit(x, y, epochs=1, batch_size=8, verbose=0)
        return h.history["loss"][0], m.predict(x, verbose=0)

    (loss1, p1), (loss2, p2) = train(), train()
    assert np.isfinite(loss1) and loss1 == pytest.approx(loss2)
    assert np.allclose(p1, p2)


def test_series_model_trains_on_windows():
    models.set_seed(0)
    m = models.build_series("rnn")
    x = np.random.default_rng(0).random((20, 12, 1))
    h = m.fit(x, x[:, -1, 0], epochs=2, batch_size=8, verbose=0)
    assert np.all(np.isfinite(h.history["loss"]))


def test_bow_features_are_binary_presence_without_padding_or_start():
    x = np.array([[0, 0, 1, 5, 5, 7], [1, 2, 3, 4, 9, 9]])
    f = models.bow_features(x, vocab_size=10).toarray()
    assert f.shape == (2, 10)
    assert f[0].tolist() == [0, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    assert f[1, 2] == 1 and f[1, 9] == 1 and f[1, 1] == 0


def test_bow_is_order_free():
    rng = np.random.default_rng(1)
    x = rng.integers(2, 50, size=(40, 20))
    y = (x == 5).any(axis=1).astype(int)
    clf = models.fit_bow(x, y, seed=0)
    shuffled = rng.permuted(x, axis=1)
    feats = models.bow_features
    assert np.allclose(clf.predict_proba(feats(x)), clf.predict_proba(feats(shuffled)))
