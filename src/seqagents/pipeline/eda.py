"""Stage: exploratory analysis of both datasets.

reports/eda.json, reports/figures/eda/*.png
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .. import data, plots
from ..config import PipelineConfig

log = logging.getLogger("seqagents")


def run(cfg: PipelineConfig) -> dict:
    s, p = cfg.study, cfg.paths
    figs = p.figures_dir / "eda"
    x_full, y_full, _, y_test = data.load_imdb(p.imdb_npz, vocab_size=None)
    lengths = np.array([len(r) for r in x_full])
    text = {
        "n_train_reviews": int(len(y_full)),
        "n_test_reviews": int(len(y_test)),
        "positive_share_train": float(np.mean(y_full)),
        "positive_share_test": float(np.mean(y_test)),
        "length_median": float(np.median(lengths)),
        "length_p90": float(np.percentile(lengths, 90)),
        "share_longer_than_maxlen": float((lengths > s.maxlen).mean()),
        **vocabulary_stats(x_full, s.vocab_size),
        "polar_words": polar_words(
            x_full, y_full, data.load_word_index(p.word_index), s.vocab_size
        ),  # fmt: skip
    }
    plots.review_lengths(lengths, s.maxlen, figs / "review_lengths.png")
    sizes, coverage = coverage_curve(x_full)
    plots.vocab_coverage(sizes, coverage, s.vocab_size, figs / "vocab_coverage.png")
    plots.polar_words(text["polar_words"], figs / "polar_words.png")

    series = data.load_series(p.series_csv, s.start, s.end)
    sp = data.series_split(series, s.look_back, s.train_frac, s.val_frac)
    idx = series.index
    spans = {
        "train": (idx[0], idx[sp.val_rows][0]),
        "validation": (idx[sp.val_rows][0], idx[sp.test_rows][0]),
        "test": (idx[sp.test_rows][0], idx[-1]),
    }
    profile = seasonal_profile(series)
    acf = autocorrelation(series.diff().dropna().to_numpy(), 24)
    ser = {
        "series_id": s.series_id,
        "n_months": int(len(series)),
        "start": idx[0].strftime("%Y-%m"),
        "end": idx[-1].strftime("%Y-%m"),
        "min": float(series.min()),
        "max": float(series.max()),
        "spans": {k: [a.strftime("%Y-%m"), b.strftime("%Y-%m")] for k, (a, b) in spans.items()},
        "seasonal_profile_pct": profile,
        "seasonal_amplitude_pct": float(max(profile) - min(profile)),
        "acf_diff": acf,
        "trend_pct_per_decade": trend_per_decade(series),
    }
    plots.series_overview(idx, series.to_numpy(), spans, figs / "series_overview.png")
    plots.seasonal_profile(profile, figs / "seasonal_profile.png")
    plots.autocorrelation(acf, figs / "autocorrelation.png")

    eda = {"text": text, "series": ser}
    p.eda_json.parent.mkdir(parents=True, exist_ok=True)
    p.eda_json.write_text(json.dumps(eda, indent=2))
    log.info("   %d reviews, median %d tokens, %.1f%% tokens outside the %d-word vocabulary",
             len(y_full), text["length_median"], 100 * text["oov_token_share"],
             s.vocab_size)  # fmt: skip
    log.info("   %d months; seasonal swing %.1f%% of trend", len(series),
             ser["seasonal_amplitude_pct"])  # fmt: skip
    return eda


def vocabulary_stats(seqs: list[np.ndarray], vocab_size: int) -> dict:
    words = np.concatenate([r[1:] for r in seqs])  # drop the start token
    return {
        "n_tokens": int(len(words)),
        "n_distinct_words": int(len(np.unique(words))),
        "oov_token_share": float((words >= vocab_size).mean()),
    }


def coverage_curve(seqs: list[np.ndarray], points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative token share covered by the k most frequent words, k on a log grid."""
    words = np.concatenate([r[1:] for r in seqs])
    counts = np.sort(np.bincount(words))[::-1]
    counts = counts[counts > 0]
    cum = np.cumsum(counts) / counts.sum()
    sizes = np.unique(np.geomspace(1, len(counts), points).astype(int))
    return sizes, cum[sizes - 1]


def polar_words(
    seqs: list[np.ndarray],
    y: np.ndarray,
    word_index: dict[str, int],
    vocab_size: int,
    min_docs: int | None = None,
    k: int = 15,
) -> list[dict]:
    """Smoothed log-odds of a word appearing in a positive vs a negative review (in-vocab only).

    Only words in at least ``min_docs`` reviews (default: 0.4% of them, 100 for IMDB's 25k).
    """
    min_docs = min_docs or max(1, len(y) // 250)
    pos = np.zeros(vocab_size)
    neg = np.zeros(vocab_size)
    for r, label in zip(seqs, y, strict=True):
        ids = np.unique(r[(r > data.OOV) & (r < vocab_size)])
        (pos if label else neg)[ids] += 1
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    lo = np.log((pos + 1) / (n_pos + 2)) - np.log((neg + 1) / (n_neg + 2))
    ok = np.flatnonzero(pos + neg >= min_docs)
    order = ok[np.argsort(lo[ok])]
    chosen = np.concatenate([order[:k], order[-k:]])
    inv = {i + data.INDEX_FROM: w for w, i in word_index.items()}
    return [
        {"word": inv.get(int(i), "?"), "log_odds": float(lo[i]), "docs": int(pos[i] + neg[i])}
        for i in chosen
    ]


def seasonal_profile(series: pd.Series) -> list[float]:
    """Mean % deviation from a centred 12-month moving average, by calendar month."""
    trend = series.rolling(12, center=True).mean()
    dev = (series / trend - 1).dropna() * 100
    return [float(v) for v in dev.groupby(dev.index.month).mean().reindex(range(1, 13))]


def autocorrelation(x: np.ndarray, max_lag: int) -> list[float]:
    x = np.asarray(x, dtype=float) - np.mean(x)
    denom = float(np.dot(x, x))
    return [float(np.dot(x[:-k], x[k:]) / denom) for k in range(1, max_lag + 1)]


def trend_per_decade(series: pd.Series) -> float:
    """Linear trend of the 12-month average, as % of the mean level per decade."""
    annual = series.rolling(12).mean().dropna()
    t = np.arange(len(annual)) / 120
    slope = np.polyfit(t, annual.to_numpy(), 1)[0]
    return float(100 * slope / annual.mean())
