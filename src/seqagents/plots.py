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


# ---- results: text ----------------------------------------------------------------


def _ext(m: dict) -> str:
    return " (ext.)" if m.get("extension") else ""


def text_models(models: dict, bow: dict, seeds: dict, notebook: dict, path: Path) -> Path:
    """Validation AUC per model: main seed (dot), other seeds (grey), the notebook (ring)."""
    rows = {**models, "bow": bow}
    keys = sorted(rows, key=lambda k: rows[k]["val"]["auc"])
    fig, ax = plt.subplots(figsize=(7.8, 0.62 * len(keys) + 1.4))
    for row, key in enumerate(keys):
        auc = rows[key]["val"]["auc"]
        if key in seeds and len(v := seeds[key]["val_auc"]["values"]) > 1:
            ax.plot([min(v), max(v)], [row, row], color=GRID, lw=6, solid_capstyle="round")
            ax.scatter(v, [row] * len(v), s=16, color=MUTED, zorder=3)
        if key in notebook:
            ax.scatter([notebook[key]["auc"]], [row], s=120, facecolor="none", edgecolor=TEXT,
                       linewidth=1.5, zorder=4)  # fmt: skip
        ax.scatter([auc], [row], s=64, color=color(key), edgecolor=SURFACE, linewidth=1.5,
                   zorder=5)  # fmt: skip
        ax.text(auc, row + 0.3, f"{auc:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_yticks(range(len(keys)), [rows[k]["label"] + _ext(rows[k]) for k in keys])
    ax.set_ylim(-0.6, len(keys) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("validation ROC AUC (5,000 held-out training reviews)")
    ax.set_title("Review sentiment · dot = seed 2027 · grey = other seeds · ring = notebook")
    return _save(fig, path)


def text_learning_curves(long: dict, lab_epochs: int, path: Path) -> Path:
    """Validation AUC and loss per epoch, side by side (two scales, two panels)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for key, run in long.items():
        h = run["history"]
        ep = np.arange(1, len(h["val_auc"]) + 1)
        ls = "--" if key in ("lstm_l2", "rnn_sigmoid") else "-"
        a1.plot(ep, h["val_auc"], color=color(key), lw=2, ls=ls, label=run["label"])
        a2.plot(ep, h["val_loss"], color=color(key), lw=2, ls=ls)
    for ax in (a1, a2):
        ax.axvline(lab_epochs, color=NEUTRAL, ls=":", lw=1)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.text(lab_epochs, 1.0, " lab stopped", transform=ax.get_xaxis_transform(), fontsize=8,
                color=MUTED, va="bottom")  # fmt: skip
    a1.set_ylabel("validation AUC")
    a2.set_ylabel("validation loss (binary cross-entropy)")
    a1.set_title("Validation AUC by epoch", pad=16)
    a2.set_title("Validation loss by epoch", pad=16)
    fig.legend(loc="lower center", ncols=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0.28, bottom=0.22)
    return _save(fig, path)


def l2_sweep(sweep: list[dict], path: Path) -> Path:
    """Mean validation AUC +- 1 SD over seeds for each L2 strength (categorical x)."""
    x = np.arange(len(sweep))
    mean = np.array([r["val_auc"]["mean"] for r in sweep])
    sd = np.array([r["val_auc"]["std"] for r in sweep])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, r in enumerate(sweep):
        v = r["val_auc"]["values"]
        ax.scatter([i] * len(v), v, s=14, color=MUTED, zorder=2)
    ax.errorbar(x, mean, yerr=sd, color=BLUE, lw=2, marker="o", ms=7, capsize=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)  # fmt: skip
    ax.set_xticks(x, ["0 (A2)" if r["l2"] == 0 else f"{r['l2']:g}" + (" (A3)" if r["l2"] == 1e-3
                      else "") for r in sweep])  # fmt: skip
    ax.set_xlabel("L2 strength on the LSTM's kernel and recurrent weights")
    ax.set_ylabel("validation AUC")
    n = sweep[0]["n"] if sweep else 0
    ax.set_title(f"L2 sweep: mean ± 1 SD over {n} seed{'s' * (n != 1)} (grey = each seed)")
    return _save(fig, path)


# ---- results: shuffling ---------------------------------------------------------------


def shuffle_effect(text: dict, series: dict, path: Path) -> Path:
    """Original -> shuffled score per model: AUC for reviews, R² for the series (two panels)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1]})

    def dumbbell(ax, rows, labels, keys):
        for i, (k, (o, s)) in enumerate(zip(keys, rows, strict=True)):
            ax.plot([s, o], [i, i], color=GRID, lw=3, zorder=1)
            ax.scatter([o], [i], s=60, color=color(k), edgecolor=SURFACE, lw=1.5, zorder=3)
            ax.scatter([s], [i], s=60, facecolor=SURFACE, edgecolor=color(k), lw=2, zorder=3)
            ax.text(min(o, s), i + 0.22, f"{o:.3f} → {s:.3f}", fontsize=8, va="bottom")
        ax.set_yticks(range(len(keys)), labels)
        ax.set_ylim(-0.6, len(keys) - 0.3)
        ax.grid(axis="y", visible=False)

    tk = sorted(text, key=lambda k: text[k]["original"])
    dumbbell(a1, [(text[k]["original"], text[k]["shuffled"]) for k in tk],
             [text[k].get("label", k) for k in tk], tk)  # fmt: skip
    a1.set_xlabel("validation AUC (filled = original order, hollow = shuffled)")
    a1.set_title("Reviews: words shuffled")
    sk = list(series)
    dumbbell(a2, [(series[k]["test"]["original"], series[k]["test"]["shuffled"]) for k in sk],
             [series[k].get("label", k) for k in sk], sk)  # fmt: skip
    a2.axvline(0, color=MUTED, lw=1)
    a2.set_xlabel("test R² (filled = original order, hollow = shuffled)")
    a2.set_title("Electricity: the 12 months shuffled")
    fig.subplots_adjust(wspace=0.75)
    return _save(fig, path)


# ---- results: series ------------------------------------------------------------------


def series_forecasts(fc: dict, labels: dict, path: Path) -> Path:
    """Test-period actuals and one-step forecasts (index units)."""
    dates = np.array(fc["dates"], dtype="datetime64[M]")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dates, fc["actual"], color=TEXT, lw=2.2, label="Actual")
    for key in ("arima", "rnn", "lstm"):
        if key in fc:
            ax.plot(dates, fc[key], color=color(key), lw=1.6, label=labels.get(key, key))
    ax.legend(loc="upper left", ncols=4, fontsize=8)
    ax.set_ylabel("index (FRED IPG2211A2N)")
    ax.set_title(f"One-month-ahead forecasts on the test period ({fc['dates'][0]} to "
                 f"{fc['dates'][-1]})", pad=10)  # fmt: skip
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def series_models(ser: dict, notebook: dict, path: Path) -> Path:
    """Test R² per model: seed 2027 (dot), other seeds (grey), the notebook (ring)."""
    rows = {
        "arima": ser["arima"],
        "seasonal_naive": ser["baselines"]["seasonal_naive"],
        **ser["models"],
    }
    keys = sorted(rows, key=lambda k: rows[k]["test"]["r2"])
    fig, ax = plt.subplots(figsize=(7.8, 0.62 * len(keys) + 1.4))
    for row, key in enumerate(keys):
        r2 = rows[key]["test"]["r2"]
        if key in ser["seeds"] and len(v := ser["seeds"][key]["test_r2"]["values"]) > 1:
            ax.plot([min(v), max(v)], [row, row], color=GRID, lw=6, solid_capstyle="round")
            ax.scatter(v, [row] * len(v), s=16, color=MUTED, zorder=3)
        if key in notebook:
            ax.scatter([notebook[key]["test"]["r2"]], [row], s=120, facecolor="none",
                       edgecolor=TEXT, linewidth=1.5, zorder=4)  # fmt: skip
        ax.scatter([r2], [row], s=64, color=color(key), edgecolor=SURFACE, linewidth=1.5,
                   zorder=5)  # fmt: skip
        ax.text(r2, row + 0.3, f"{r2:.3f}", ha="center", va="bottom", fontsize=8)
    ext = {"seasonal_naive"}
    ax.set_yticks(range(len(keys)),
                  [rows[k]["label"] + (" (ext.)" if k in ext else "") for k in keys])  # fmt: skip
    ax.set_ylim(-0.6, len(keys) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test R² (index units; higher is better)")
    ax.set_title("Electricity forecasts · dot = seed 2027 · grey = other seeds · ring = notebook")
    return _save(fig, path)


def series_learning_curves(models: dict, path: Path) -> Path:
    """Validation MSE (scaled units, log) per epoch; dot = best epoch."""
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    ends = []
    for key, m in models.items():
        v = np.asarray(m["history"]["val_loss"])
        ep = np.arange(1, len(v) + 1)
        ax.plot(ep, v, color=color(key), lw=1.6)
        b = int(np.argmin(v))
        ax.scatter([ep[b]], [v[b]], s=50, color=color(key), edgecolor=SURFACE, lw=1.5, zorder=3)
        ends.append((v[-1], len(v), f"{m['label']}\nbest epoch {b + 1}"))
    # end labels, pushed apart in log space so near-equal final losses don't overlap
    ends.sort()
    ys = [float(np.log10(y)) for y, _, _ in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.22)
    shift = (np.log10([y for y, _, _ in ends]).mean() - np.mean(ys)) if ys else 0.0
    for (_, n, label), y in zip(ends, ys, strict=True):
        ax.text(n * 1.01, 10 ** (y + shift), label, va="center", fontsize=8)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MSE (scaled 0-1 units, log)")
    ax.set_title("Electricity networks: validation error by epoch (dot = lowest)")
    fig.subplots_adjust(right=0.8)
    return _save(fig, path)
