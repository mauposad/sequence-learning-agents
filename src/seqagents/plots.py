"""Matplotlib figures for the EDA and results stages (static PNGs, light theme).

Colors follow the entity, never its rank, and are the same in every figure:
RNN family orange, LSTM family blue, non-neural models (bag of words, ARIMA) aqua,
naive baselines grey. Text stays in neutral inks; series are direct-labelled because
the orange and aqua slots sit below 3:1 contrast on white.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9c9c9c"
RED = "#ec4647"  # negative pole of the blue <-> red diverging pair (polarity, not a model)
BAND = "#f2f2f2"

#: one hue per model family, used in every figure
COLORS = {
    "rnn": ORANGE,
    "rnn_sigmoid": ORANGE,
    "lstm": BLUE,
    "lstm_l2": BLUE,
    "bow": AQUA,
    "arima": AQUA,
    "seasonal_naive": NEUTRAL,
    "persistence": NEUTRAL,
    "actual": TEXT,
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.size": 10,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def color(key: str) -> str:
    return COLORS.get(key, NEUTRAL)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- EDA: reviews -------------------------------------------------------------


def review_lengths(lengths: np.ndarray, maxlen: int, path: Path) -> Path:
    """Histogram of review length in tokens, with the 200-token cut the models see."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    cap = int(np.percentile(lengths, 99))
    ax.hist(np.minimum(lengths, cap), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(maxlen, color=TEXT, lw=1.2, ls="--")
    share = (lengths > maxlen).mean()
    ax.text(maxlen, ax.get_ylim()[1] * 0.95, f"  cut at {maxlen} tokens: {share:.0%} of reviews"
            " lose their opening", va="top", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xlabel(f"tokens per review (training set; capped at the 99th percentile, {cap})")
    ax.set_ylabel("reviews")
    ax.set_title(f"Review length: median {np.median(lengths):.0f} tokens")
    return _save(fig, path)


def vocab_coverage(sizes: np.ndarray, coverage: np.ndarray, vocab: int, path: Path) -> Path:
    """Share of all training tokens covered by the k most frequent words."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(sizes, coverage, color=BLUE, lw=2)
    at = float(np.interp(vocab, sizes, coverage))
    ax.scatter([vocab], [at], s=60, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.annotate(f"top {vocab:,} words cover {at:.1%} of tokens", (vocab, at), xytext=(12, -16),
                textcoords="offset points", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("vocabulary size (most frequent words first, log scale)")
    ax.set_ylabel("share of training tokens")
    ax.set_title("How much text survives a 5,000-word vocabulary?")
    return _save(fig, path)


def polar_words(words: list[dict], path: Path, k: int = 12) -> Path:
    """Words most over-represented in positive vs negative reviews (smoothed log-odds)."""
    pos = sorted(words, key=lambda w: w["log_odds"])[-k:]
    neg = sorted(words, key=lambda w: w["log_odds"])[:k][::-1]
    rows = neg + pos
    if not rows:
        rows = [{"word": "(none)", "log_odds": 0.0}]
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(rows) + 1.2))
    y = np.arange(len(rows))
    vals = [w["log_odds"] for w in rows]
    ax.barh(y, vals, color=[RED if v < 0 else BLUE for v in vals], height=0.7)
    ax.set_yticks(y, [w["word"] for w in rows], fontsize=8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("log-odds of appearing in a positive vs a negative review")
    ax.text(min(vals), len(rows) - 0.5, "negative ←", fontsize=8, color=MUTED, va="bottom")
    ax.text(max(vals), len(rows) - 0.5, "→ positive", fontsize=8, color=MUTED, va="bottom",
            ha="right")  # fmt: skip
    ax.set_title("The most one-sided words in the training reviews")
    return _save(fig, path)


# ---- EDA: series ----------------------------------------------------------------


def series_overview(dates, values, spans: dict[str, tuple], path: Path) -> Path:
    """The whole series with the lab's chronological splits shaded."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    shades = {"train": "#ffffff", "validation": BAND, "test": "#e4e4e4"}
    for name, (a, b) in spans.items():
        ax.axvspan(a, b, color=shades.get(name, BAND), zorder=0, lw=0)
        ax.text(a, 1.0, f" {name}", transform=ax.get_xaxis_transform(), fontsize=8,
                color=MUTED, va="bottom")  # fmt: skip
    ax.plot(dates, values, color=TEXT, lw=1.2)
    ax.set_ylabel("index (FRED IPG2211A2N)")
    ax.set_title("US electric & gas utility output, monthly, 1990-2023", pad=16)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def seasonal_profile(month_means: list[float], path: Path) -> Path:
    """Average level by calendar month (detrended): the annual cycle every model must learn."""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(range(12), month_means, color=TEXT, lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5)  # fmt: skip
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(12), months)
    hi, lo = int(np.argmax(month_means)), int(np.argmin(month_means))
    ax.set_ylabel("% above the 12-month trend")
    m = np.asarray(month_means)
    peaks = int(((m > np.roll(m, 1)) & (m > np.roll(m, -1))).sum())
    ax.set_title(f"Annual cycle with {peaks} peak{'s' * (peaks != 1)}: "
                 f"{months[hi]} highest, {months[lo]} lowest")  # fmt: skip
    return _save(fig, path)


def autocorrelation(acf: list[float], path: Path) -> Path:
    """Autocorrelation of month-on-month changes, lags 1-24."""
    lags = np.arange(1, len(acf) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.vlines(lags, 0, acf, color=[BLUE if lag % 12 == 0 else NEUTRAL for lag in lags], lw=3)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlabel("lag (months)")
    ax.set_ylabel("autocorrelation")
    top = int(np.argmax(np.abs(acf))) + 1
    ax.set_title(f"Month-on-month changes: strongest autocorrelation at lag {top} "
                 f"(r = {acf[top - 1]:.2f})")  # fmt: skip
    return _save(fig, path)
