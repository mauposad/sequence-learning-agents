"""Data: IMDB reviews (word-index sequences) and the FRED electricity-output series.

Everything here is plain NumPy / pandas so it can be tested on synthetic arrays without
TensorFlow or the network. ``load_imdb`` reproduces ``keras.datasets.imdb.load_data``
(same shuffle, start token, index offset and out-of-vocabulary mapping) from the raw
``imdb.npz`` file; ``series_split`` reproduces the lab's scaling, windowing and
chronological 64 / 16 / 20 split.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

IMDB_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"
WORD_INDEX_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb_word_index.json"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

PAD, START, OOV, INDEX_FROM = 0, 1, 2, 3
SHUFFLE_SEED = 113  # keras.datasets.imdb's default


# ---- IMDB ------------------------------------------------------------------


@dataclass(frozen=True)
class TextSplit:
    """Padded reviews: the lab's 80/20 train/validation split plus the official test set."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    lengths_train: np.ndarray  # token counts before padding/truncation


def download(url: str, dest: Path) -> Path:
    """Fetch ``url`` to ``dest`` unless it is already there."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        fh.write(resp.read())
    tmp.rename(dest)
    return dest


def load_imdb(
    npz: Path, vocab_size: int | None = 5000
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray], np.ndarray]:
    """Train and test reviews as ragged index arrays, exactly as ``imdb.load_data`` builds them.

    Word ids are shifted by 3 and prefixed with the start token 1. Ids ``>= vocab_size`` become
    the out-of-vocabulary token 2 (``num_words=vocab_size``); ``vocab_size=None`` keeps them all.
    """
    with np.load(npz, allow_pickle=True) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]
    rng = np.random.RandomState(SHUFFLE_SEED)
    order = np.arange(len(x_train))
    rng.shuffle(order)
    x_train, y_train = x_train[order], y_train[order]
    order = np.arange(len(x_test))
    rng.shuffle(order)
    x_test, y_test = x_test[order], y_test[order]

    def encode(seqs):
        out = []
        for s in seqs:
            ids = np.concatenate([[START], np.asarray(s, dtype=np.int64) + INDEX_FROM])
            if vocab_size:
                ids[ids >= vocab_size] = OOV
            out.append(ids.astype(np.int32))
        return out

    return encode(x_train), np.asarray(y_train), encode(x_test), np.asarray(y_test)


def pad(seqs: list[np.ndarray], maxlen: int) -> np.ndarray:
    """``keras.utils.pad_sequences(seqs, maxlen, padding='pre', truncating='pre')``."""
    out = np.zeros((len(seqs), maxlen), dtype=np.int32)
    for i, s in enumerate(seqs):
        s = s[-maxlen:]
        if len(s):
            out[i, -len(s) :] = s
    return out


def text_split(npz: Path, vocab_size: int, maxlen: int, val_size: float, seed: int) -> TextSplit:
    """The lab's split: stratified 80/20 of the 25k training reviews, padded to ``maxlen``."""
    x_full, y_full, x_test, y_test = load_imdb(npz, vocab_size)
    idx = np.arange(len(y_full))
    tr, va = train_test_split(idx, test_size=val_size, stratify=y_full, random_state=seed)
    return TextSplit(
        x_train=pad([x_full[i] for i in tr], maxlen),
        y_train=y_full[tr],
        x_val=pad([x_full[i] for i in va], maxlen),
        y_val=y_full[va],
        x_test=pad(x_test, maxlen),
        y_test=y_test,
        lengths_train=np.array([len(x_full[i]) for i in tr]),
    )


def load_word_index(path: Path) -> dict[str, int]:
    return json.loads(Path(path).read_text())


_WORD = re.compile(r"[a-z0-9']+")


def tokenize(text: str, strip_punctuation: bool = True) -> list[str]:
    """Lower-case words. ``strip_punctuation=False`` is the lab tool's ``text.lower().split()``,
    which keeps "terrible." as one token: a word the IMDB index (built without punctuation)
    does not contain."""
    text = text.lower()
    if not strip_punctuation:
        return text.split()
    return [w.strip("'") for w in _WORD.findall(text) if w.strip("'")]


def encode_review(
    text: str,
    word_index: dict[str, int],
    vocab_size: int = 5000,
    maxlen: int = 200,
    strip_punctuation: bool = True,
) -> np.ndarray:
    """Raw text -> one padded index row in the training encoding (id + 3, OOV 2, start 1)."""
    ids = [START]
    for w in tokenize(text, strip_punctuation):
        i = word_index.get(w)
        ids.append(i + INDEX_FROM if i is not None and i + INDEX_FROM < vocab_size else OOV)
    return pad([np.asarray(ids, dtype=np.int32)], maxlen)


def oov_rate(text: str, word_index: dict[str, int], vocab_size: int = 5000, **kw) -> float:
    """Share of the review's words that map to the out-of-vocabulary token."""
    row = encode_review(text, word_index, vocab_size, maxlen=10_000, **kw)[0]
    words = row[row > START]
    return float((words == OOV).mean()) if len(words) else 0.0


# ---- FRED series -------------------------------------------------------------


@dataclass(frozen=True)
class SeriesSplit:
    """Scaled 12-month windows -> next month, split chronologically 64 / 16 / 20."""

    series: pd.Series  # raw values, the lab's date range
    scaler: MinMaxScaler
    scaled: np.ndarray  # (n, 1)
    look_back: int
    n_fit: int  # rows the scaler and ARIMA are fitted on (first 64% of months)
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    a: int  # window index where validation starts
    b: int  # window index where test starts

    @property
    def val_rows(self) -> slice:
        """Rows of ``series`` the validation targets fall on."""
        return slice(self.a + self.look_back, self.b + self.look_back)

    @property
    def test_rows(self) -> slice:
        return slice(self.b + self.look_back, self.b + self.look_back + len(self.y_test))

    def inverse(self, scaled: np.ndarray) -> np.ndarray:
        """Back to index units."""
        return self.scaler.inverse_transform(np.asarray(scaled).reshape(-1, 1)).ravel()


def read_fred_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    s = df.iloc[:, 0].astype(float).dropna()
    s.index.name = "date"
    return s


def load_series(path: Path, start: str, end: str) -> pd.Series:
    """The lab's date range of the saved FRED snapshot."""
    s = read_fred_csv(path)
    out = s.loc[start:end]
    if out.empty:
        raise ValueError(f"no observations between {start} and {end} in {path}")
    return out


def make_windows(values: np.ndarray, look_back: int) -> tuple[np.ndarray, np.ndarray]:
    """``look_back`` consecutive values -> the next one.

    Mirrors the lab's ``range(len(values) - look_back - 1)``, which leaves the final month
    unused as a target.
    """
    v = np.asarray(values, dtype=float).ravel()
    n = len(v) - look_back - 1
    if n <= 0:
        raise ValueError(f"series of length {len(v)} is too short for look_back={look_back}")
    X = np.stack([v[i : i + look_back] for i in range(n)])
    y = v[look_back : look_back + n]
    return X, y


def series_split(
    series: pd.Series, look_back: int = 12, train_frac: float = 0.64, val_frac: float = 0.80
) -> SeriesSplit:
    """Min-max scale on the first ``train_frac`` of months, window, split windows 64/16/20."""
    n_fit = int(len(series) * train_frac)
    scaler = MinMaxScaler(feature_range=(0, 1))
    frame = series.to_frame()
    scaler.fit(frame.iloc[:n_fit])
    scaled = scaler.transform(frame)
    X, y = make_windows(scaled[:, 0], look_back)
    a, b = int(train_frac * len(X)), int(val_frac * len(X))
    return SeriesSplit(
        series=series,
        scaler=scaler,
        scaled=scaled,
        look_back=look_back,
        n_fit=n_fit,
        X_train=X[:a],
        y_train=y[:a],
        X_val=X[a:b],
        y_val=y[a:b],
        X_test=X[b:],
        y_test=y[b:],
        a=a,
        b=b,
    )
