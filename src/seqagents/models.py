"""Model builders.

``build_model`` is the lab's single builder, layer for layer: an optional
``Embedding(5000, 36)``, one 26-unit ``SimpleRNN`` or ``LSTM`` and a one-unit ``Dense``.
``build_text`` and ``build_series`` fix its arguments the way the lab called it.

Note the lab's text RNN (Model A1) was built *without* a sigmoid output yet trained with
binary cross-entropy, which expects probabilities: Keras clips its raw outputs to
(0, 1) inside the loss, so every output outside that range gets no gradient.
``build_text(cell="rnn", sigmoid=False)`` reproduces that; ``sigmoid=True`` is the fix,
run as an extension.

``bow_features`` / ``fit_bow`` are an order-free baseline (extension): logistic regression
on which of the 5,000 words occur in the same 200-token window the networks see.
"""

from __future__ import annotations

import keras
import numpy as np
from keras import layers, regularizers
from scipy import sparse
from sklearn.linear_model import LogisticRegression

VOCAB_SIZE = 5000
EMBED_DIM = 36
UNITS = 26


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow, and reset Keras' global state."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)


def build_model(
    cell: str,
    input_shape: tuple[int, ...],
    use_embedding: bool = False,
    dropout: float = 0.0,
    l2: float = 0.0,
    output_activation: str | None = None,
    loss: str = "mean_squared_error",
    metrics: list | None = None,
    vocab_size: int = VOCAB_SIZE,
) -> keras.Model:
    """The lab's ``build_model``: [Embedding] -> SimpleRNN/LSTM(26) -> Dense(1), Adam."""
    if cell not in ("rnn", "lstm"):
        raise ValueError(f"unknown cell {cell!r}; expected 'rnn' or 'lstm'")
    reg = regularizers.l2(l2) if l2 > 0 else None
    stack: list[layers.Layer] = []
    if use_embedding:
        stack += [layers.Input(shape=(input_shape[0],)), layers.Embedding(vocab_size, EMBED_DIM)]
    else:
        stack.append(layers.Input(shape=input_shape))
    rnn = layers.SimpleRNN if cell == "rnn" else layers.LSTM
    stack.append(rnn(UNITS, dropout=dropout, kernel_regularizer=reg, recurrent_regularizer=reg))
    stack.append(layers.Dense(1, activation=output_activation))
    model = keras.Sequential(stack, name=f"{cell}_{'text' if use_embedding else 'series'}")
    model.compile(optimizer="adam", loss=loss, metrics=metrics)
    return model


def build_text(
    cell: str = "lstm",
    l2: float = 0.0,
    sigmoid: bool = True,
    maxlen: int = 200,
    vocab_size: int = VOCAB_SIZE,
) -> keras.Model:
    """Models A1-A3: embedding + recurrent layer, dropout 0.1, binary cross-entropy."""
    return build_model(
        cell,
        (maxlen,),
        use_embedding=True,
        dropout=0.1,
        l2=l2,
        output_activation="sigmoid" if sigmoid else None,
        loss="binary_crossentropy",
        metrics=["accuracy"],
        vocab_size=vocab_size,
    )


def build_series(cell: str = "lstm", look_back: int = 12) -> keras.Model:
    """Models B1-B2: recurrent layer on (look_back, 1) windows, linear output, MSE."""
    return build_model(cell, (look_back, 1))


BUILDERS = {"text": build_text, "series": build_series}


def build(name: str, **kwargs) -> keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"unknown builder {name!r}; expected one of {sorted(BUILDERS)}")
    return BUILDERS[name](**kwargs)


# ---- order-free baseline (extension) -----------------------------------------


def bow_features(x: np.ndarray, vocab_size: int = VOCAB_SIZE) -> sparse.csr_matrix:
    """Binary bag of words over padded index rows; padding (0) and the start token (1) dropped."""
    rows, cols = np.nonzero(x > 1)
    m = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, x[rows, cols])),
        shape=(len(x), vocab_size),
    )
    m.data[:] = 1.0  # duplicates summed by the constructor -> presence
    return m


def fit_bow(x: np.ndarray, y: np.ndarray, seed: int) -> LogisticRegression:
    """L2-regularized logistic regression with scikit-learn's default strength."""
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    return clf.fit(bow_features(x), y)
