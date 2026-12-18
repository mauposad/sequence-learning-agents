"""Model registry, the on-disk fit cache, cached Keras fits and the lab's shuffles.

Every individual fit (one model x one seed x one data split) is cached under
``models/cache`` keyed by everything that changes its outcome, including a fingerprint
of the arrays it trains and predicts on. Predictions for each named eval set are kept,
so every metric can be recomputed without retraining, an interrupted run resumes where
it stopped, and adding an experiment only trains the new fits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import roc_auc_score

from . import models

log = logging.getLogger("seqagents")


@dataclass(frozen=True)
class ModelSpec:
    """A named model configuration."""

    key: str
    label: str
    builder: str
    kwargs: dict = field(default_factory=dict)
    extension: bool = False

    def build(self) -> keras.Model:
        return models.build(self.builder, **self.kwargs)


def text_specs(maxlen: int = 200, vocab_size: int = 5000) -> dict[str, ModelSpec]:
    """The lab's three review classifiers plus the RNN with its missing sigmoid restored."""
    m = {"maxlen": maxlen, "vocab_size": vocab_size}
    return {
        "rnn": ModelSpec("rnn", "A1 · SimpleRNN", "text", {"cell": "rnn", "sigmoid": False, **m}),
        "lstm": ModelSpec("lstm", "A2 · LSTM", "text", {"cell": "lstm", **m}),
        "lstm_l2": ModelSpec(
            "lstm_l2", "A3 · LSTM + L2", "text", {"cell": "lstm", "l2": 1e-3, **m}
        ),
        "rnn_sigmoid": ModelSpec(
            "rnn_sigmoid",
            "SimpleRNN + sigmoid",
            "text",
            {"cell": "rnn", "sigmoid": True, **m},
            extension=True,
        ),
    }


def lstm_l2_spec(l2: float, maxlen: int = 200, vocab_size: int = 5000) -> ModelSpec:
    """An LSTM for the L2 sweep. Its kwargs match ``lstm`` / ``lstm_l2`` for l2 = 0 / 1e-3,
    so those fits come from the cache."""
    kwargs = {"cell": "lstm", "maxlen": maxlen, "vocab_size": vocab_size}
    kwargs |= {"l2": l2} if l2 else {}
    return ModelSpec(f"lstm_l2_{l2:g}", f"LSTM, L2 = {l2:g}", "text", kwargs, extension=True)


def series_specs(look_back: int = 12) -> dict[str, ModelSpec]:
    m = {"look_back": look_back}
    return {
        "rnn": ModelSpec("rnn", "B1 · SimpleRNN", "series", {"cell": "rnn", **m}),
        "lstm": ModelSpec("lstm", "B2 · LSTM", "series", {"cell": "lstm", **m}),
    }


# ---- cache -----------------------------------------------------------------------


def fingerprint(*arrays: np.ndarray) -> str:
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:12]


class Cache:
    """``<key>.json`` (metadata, history) + ``<key>.npz`` (predictions) [+ weights];
    a no-op when ``root`` is None."""

    def __init__(self, root: Path | None):
        self.root = root

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def weights_path(self, key: str) -> Path | None:
        return None if self.root is None else self.root / f"{key}.weights.h5"

    def get(self, key: str) -> tuple[dict, dict[str, np.ndarray]] | None:
        if self.root is None or not (self.root / f"{key}.json").exists():
            return None
        meta = json.loads((self.root / f"{key}.json").read_text())
        with np.load(self.root / f"{key}.npz") as f:
            preds = {k: f[k] for k in f.files}
        return meta, preds

    def put(self, key: str, meta: dict, preds: dict[str, np.ndarray]) -> None:
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.root / f"{key}.npz", **preds)
        (self.root / f"{key}.json").write_text(json.dumps(meta))  # written last = complete


class EpochAUC(keras.callbacks.Callback):
    """Validation ROC AUC after each epoch, from scikit-learn (works for unbounded outputs)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int):
        super().__init__()
        self.x, self.y, self.batch_size = x, y, batch_size

    def on_epoch_end(self, epoch, logs=None):
        scores = self.model.predict(self.x, batch_size=self.batch_size, verbose=0).ravel()
        if logs is not None:
            logs["val_auc"] = float(roc_auc_score(self.y, scores))


@dataclass
class Fit:
    meta: dict  # seconds, history (per-epoch train / val loss, ...)
    preds: dict[str, np.ndarray]  # eval-set name -> raw model outputs, shape (n,)
    key: str
    cached: bool


def fit_keras(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    evals: dict[str, np.ndarray],
    *,
    validation: tuple[np.ndarray, np.ndarray] | None,
    epochs: int,
    batch_size: int,
    seed: int,
    cache: Cache,
    tag: str,
    epoch_auc: bool = False,
    save_weights: bool = False,
) -> Fit:
    """Train ``spec`` once and predict on every array in ``evals`` (cached).

    ``validation`` is passed to ``fit`` as in the lab: it is only monitored, never trained on.
    ``epoch_auc`` adds the validation AUC to the per-epoch history (learning curves).
    """
    key = Cache.key(
        tag=tag,
        builder=spec.builder,
        kwargs=spec.kwargs,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        train=fingerprint(x_train, y_train),
        validation=None if validation is None else fingerprint(*validation),
        evals={k: fingerprint(v) for k, v in sorted(evals.items())},
        epoch_auc=epoch_auc,
    )
    wpath = cache.weights_path(key)
    hit = cache.get(key)
    if hit is not None and (not save_weights or (wpath is not None and wpath.exists())):
        log.info("   %-24s %-10s seed %-5d cached", spec.label, tag, seed)
        return Fit(hit[0], hit[1], key, cached=True)

    models.set_seed(seed)
    model = spec.build()
    callbacks = [EpochAUC(*validation, batch_size)] if epoch_auc and validation else []
    start = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation,
        callbacks=callbacks,
        verbose=0,
    )
    seconds = time.perf_counter() - start
    preds = {
        name: model.predict(x, batch_size=max(batch_size, 128), verbose=0).ravel()
        for name, x in evals.items()
    }
    meta = {
        "seconds": seconds,
        "epochs": epochs,
        "seed": seed,
        "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
    }
    if save_weights and wpath is not None:
        wpath.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(wpath)
    cache.put(key, meta, preds)
    log.info("   %-24s %-10s seed %-5d %5.0fs", spec.label, tag, seed, seconds)
    return Fit(meta, preds, key, cached=False)


def load_model(spec: ModelSpec, weights: Path) -> keras.Model:
    """Rebuild ``spec`` and load weights a cached fit saved."""
    model = spec.build()
    with warnings.catch_warnings():  # optimizer slots are not restored; inference only
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        model.load_weights(weights)
    return model


# ---- the lab's order-shuffling test (Part 4) ------------------------------------------


def shuffle_tokens(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute each review's non-padding tokens in place of each other (the lab's loop)."""
    out = x.copy()
    for i in range(len(out)):
        nz = np.flatnonzero(out[i] != 0)
        if len(nz) > 1:
            out[i, nz] = rng.permutation(out[i, nz])
    return out


def lab_shuffles(
    x_val_text: np.ndarray, X_val_ts: np.ndarray, X_test_ts: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lab's shuffled copies, drawn from one generator in the lab's order."""
    rng = np.random.default_rng(seed)
    text = shuffle_tokens(x_val_text, rng)
    return text, rng.permuted(X_val_ts, axis=1), rng.permuted(X_test_ts, axis=1)
