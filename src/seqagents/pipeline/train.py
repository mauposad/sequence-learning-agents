"""Stage: the experiments. Writes reports/results.json; every fit is cached.

Text (Part 2): Models A1-A3 on the lab's split, scored on validation (as the lab did) and on
the untouched 25k test reviews (ext.); the RNN with its sigmoid restored and an order-free
bag-of-words baseline (ext.); seed repeats, an L2 sweep and longer learning curves (ext.).

Series (Part 3): ARIMA and Models B1-B2, plus persistence / seasonal-naive baselines and
seed repeats (ext.).

Shuffling (Part 4): the lab's shuffled validation / test copies are scored by every fit.
"""

from __future__ import annotations

import json
import logging
import platform
import time

import keras
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .. import __version__, baselines, data, models
from ..config import PipelineConfig, StudyConfig
from ..experiments import (
    Cache,
    fit_keras,
    lab_shuffles,
    load_model,
    lstm_l2_spec,
    series_specs,
    text_specs,
)
from ..metrics import binary_metrics, paired_difference, regression_metrics, summarize
from ..reference import NOTEBOOK
from . import figures

log = logging.getLogger("seqagents")


def run(cfg: PipelineConfig, quick: bool = False) -> dict:
    cfg = cfg.for_run(quick)
    s, seed = cfg.study, cfg.seed
    cache = Cache(cfg.paths.cache_dir / ("quick" if quick else "full"))
    start = time.perf_counter()

    text_split = _subsample_text(
        data.text_split(cfg.paths.imdb_npz, s.vocab_size, s.maxlen, s.val_size, seed), s, seed
    )
    series = data.load_series(cfg.paths.series_csv, s.start, s.end)
    sp = data.series_split(series, s.look_back, s.train_frac, s.val_frac)
    x_val_shuf, X_val_shuf, X_test_shuf = lab_shuffles(text_split.x_val, sp.X_val, sp.X_test, seed)

    text = run_text(text_split, x_val_shuf, s, seed, cache)
    ser = run_series(cfg, sp, X_val_shuf, X_test_shuf, seed, cache)

    results = {
        "meta": _meta(cfg, quick, text_split, sp, time.perf_counter() - start),
        "text": text,
        "series": ser,
        "shuffle": _shuffle_summary(text, ser),
        "notebook": NOTEBOOK,
    }
    cfg.paths.results_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.results_json.write_text(json.dumps(results, indent=2))
    figures.render(results, cfg.paths.figures_dir)
    _log_summary(results)
    return results


# ---- text ------------------------------------------------------------------------


def run_text(
    sp: data.TextSplit, x_val_shuf: np.ndarray, s: StudyConfig, seed: int, cache: Cache
) -> dict:
    specs = text_specs(s.maxlen, s.vocab_size)
    keys = [*s.text_models, *s.extra_text_models]
    evals = {"val": sp.x_val, "test": sp.x_test, "val_shuffled": x_val_shuf}
    fit = dict(
        validation=(sp.x_val, sp.y_val),
        epochs=s.text_epochs,
        batch_size=s.text_batch_size,
        cache=cache,
        tag="text",
    )

    def score(preds: dict) -> dict:
        return {
            "val": binary_metrics(sp.y_val, preds["val"]),
            "test": binary_metrics(sp.y_test, preds["test"]),
            "val_shuffled": binary_metrics(sp.y_val, preds["val_shuffled"]),
        }

    # 1. the lab's models (+ the sigmoid fix), one seed, as in the notebook
    log.info("   [text 1/5] %s", ", ".join(keys))
    out: dict = {"models": {}}
    for key in keys:
        spec = specs[key]
        f = fit_keras(spec, sp.x_train, sp.y_train, evals, seed=seed,
                      save_weights=key == "lstm", **fit)  # fmt: skip
        out["models"][key] = {
            "label": spec.label,
            "extension": spec.extension,
            "params": spec.build().count_params(),
            "seconds": f.meta["seconds"],
            "history": f.meta["history"],
            "weights_key": f.key if key == "lstm" else None,
            **score(f.preds),
        }

    # 2. order-free baseline: bag of words over the same 200-token window
    log.info("   [text 2/5] bag-of-words logistic regression")
    t0 = time.perf_counter()
    clf = models.fit_bow(sp.x_train, sp.y_train, seed)
    out["bow"] = {
        "label": "Bag of words + logistic regression",
        "extension": True,
        "params": int(clf.coef_.size + clf.intercept_.size),
        "seconds": time.perf_counter() - t0,
        **score({k: clf.predict_proba(models.bow_features(v))[:, 1] for k, v in evals.items()}),
    }

    # 3. seed repeats: is a difference bigger than run-to-run noise?
    log.info("   [text 3/5] %d seeds per model", s.text_seeds)
    per_seed: dict[str, list[dict]] = {}
    for key in keys:
        per_seed[key] = [
            score(fit_keras(specs[key], sp.x_train, sp.y_train, evals, seed=seed + k, **fit).preds)
            for k in range(s.text_seeds)
        ]
    out["seeds"] = {
        key: {"label": specs[key].label, "n": len(rows), **_seed_summary(rows)}
        for key, rows in per_seed.items()
    }
    out["paired"] = _paired_text(per_seed)

    # 4. the L2 sweep the notebook's write-up proposed
    log.info("   [text 4/5] L2 sweep %s x %d seeds", list(s.l2_grid), s.l2_seeds)
    sweep = []
    for l2 in s.l2_grid:
        spec = lstm_l2_spec(l2, s.maxlen, s.vocab_size)
        rows = [
            score(fit_keras(spec, sp.x_train, sp.y_train, evals, seed=seed + k, **fit).preds)
            for k in range(s.l2_seeds)
        ]
        sweep.append({"l2": l2, "n": len(rows), **_seed_summary(rows)})
    out["l2_sweep"] = sweep

    # 5. learning curves past the lab's 5 epochs, with validation AUC per epoch
    log.info("   [text 5/5] learning curves, %d epochs", s.text_long_epochs)
    long = {}
    if s.text_long_epochs:
        for key in keys:
            f = fit_keras(specs[key], sp.x_train, sp.y_train, {"test": sp.x_test},
                          seed=seed, epoch_auc=True,
                          **(fit | {"epochs": s.text_long_epochs, "tag": "text-long"}))  # fmt: skip
            h = f.meta["history"]
            lab_epoch = min(s.text_epochs, len(h["val_auc"])) - 1
            long[key] = {
                "label": specs[key].label,
                "history": h,
                "best_epoch_auc": int(np.argmax(h["val_auc"])) + 1,
                "best_val_auc": max(h["val_auc"]),
                "best_epoch_loss": int(np.argmin(h["val_loss"])) + 1,
                "val_auc_at_lab_epochs": h["val_auc"][lab_epoch],
                "final_val_auc": h["val_auc"][-1],
                "final_test_auc": binary_metrics(sp.y_test, f.preds["test"])["auc"],
            }
    out["long"] = long
    out["sizes"] = {"train": len(sp.y_train), "val": len(sp.y_val), "test": len(sp.y_test)}
    out["review_tokens"] = {
        "median": float(np.median(sp.lengths_train)),
        "share_truncated": float((sp.lengths_train > s.maxlen).mean()),
    }
    return out


def _seed_summary(rows: list[dict]) -> dict:
    out = {}
    for split in ("val", "test", "val_shuffled"):
        for metric in ("auc", "accuracy"):
            out[f"{split}_{metric}"] = summarize([r[split][metric] for r in rows])
    out["shuffle_auc_drop"] = summarize([r["val"]["auc"] - r["val_shuffled"]["auc"] for r in rows])
    return out


def _paired_text(per_seed: dict[str, list[dict]]) -> dict:
    pairs = {
        "lstm_vs_lstm_l2": ("lstm", "lstm_l2"),
        "lstm_vs_rnn": ("lstm", "rnn"),
        "rnn_sigmoid_vs_rnn": ("rnn_sigmoid", "rnn"),
        "lstm_vs_rnn_sigmoid": ("lstm", "rnn_sigmoid"),
    }
    out = {}
    for name, (a, b) in pairs.items():
        if a in per_seed and b in per_seed:
            out[name] = {
                metric: paired_difference(
                    [r["val"][metric] for r in per_seed[a]],
                    [r["val"][metric] for r in per_seed[b]],
                )
                for metric in ("auc", "accuracy")
            }
    return out


def _subsample_text(sp: data.TextSplit, s: StudyConfig, seed: int) -> data.TextSplit:
    """Stratified subsample for --quick runs; the full study uses every review."""

    def take(x, y, n, extra=None):
        if n is None or n >= len(y):
            return x, y, extra
        idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
        idx = np.sort(idx)
        return x[idx], y[idx], None if extra is None else extra[idx]

    xt, yt, lt = take(sp.x_train, sp.y_train, s.text_n_train, sp.lengths_train)
    xv, yv, _ = take(sp.x_val, sp.y_val, s.text_n_val)
    xs, ys, _ = take(sp.x_test, sp.y_test, s.text_n_test)
    return data.TextSplit(xt, yt, xv, yv, xs, ys, lt)


# ---- series ----------------------------------------------------------------------


def run_series(
    cfg: PipelineConfig,
    sp: data.SeriesSplit,
    X_val_shuf: np.ndarray,
    X_test_shuf: np.ndarray,
    seed: int,
    cache: Cache,
) -> dict:
    s = cfg.study
    y_val, y_test = sp.inverse(sp.y_val), sp.inverse(sp.y_test)

    def score(val_pred, test_pred) -> dict:
        return {
            "val": regression_metrics(y_val, val_pred),
            "test": regression_metrics(y_test, test_pred),
        }

    # 1. ARIMA, as in the lab
    log.info("   [series 1/4] ARIMA%s%s", tuple(s.arima_order), tuple(s.arima_seasonal))
    ar = baselines.arima_one_step(sp.series, sp.n_fit, tuple(s.arima_order),
                                  tuple(s.arima_seasonal))  # fmt: skip
    pred = ar.one_step.to_numpy()
    out: dict = {
        "arima": {
            "label": "ARIMA(1,1,1)(0,1,1)12",
            "params": ar.n_params,
            "after_fit_cut": regression_metrics(
                sp.series.iloc[sp.n_fit :].to_numpy(), pred[sp.n_fit :]
            ),
            **score(pred[sp.val_rows], pred[sp.test_rows]),
        }
    }

    # 2. naive baselines on the same windows (ext.)
    out["baselines"] = {
        "persistence": {
            "label": "Persistence (last month)",
            **score(
                sp.inverse(baselines.persistence(sp.X_val)),
                sp.inverse(baselines.persistence(sp.X_test)),
            ),  # fmt: skip
        },
        "seasonal_naive": {
            "label": "Seasonal naive (same month last year)",
            **score(
                sp.inverse(baselines.seasonal_naive(sp.X_val)),
                sp.inverse(baselines.seasonal_naive(sp.X_test)),
            ),  # fmt: skip
        },
    }

    # 3. the lab's networks, one seed; then seed repeats (ext.)
    log.info("   [series 2/4] %s, %d epochs", ", ".join(s.series_models), s.series_epochs)
    specs = series_specs(s.look_back)
    x3 = lambda X: X[..., None]  # noqa: E731  (n, look_back) -> (n, look_back, 1)
    evals = {
        "val": x3(sp.X_val),
        "test": x3(sp.X_test),
        "val_shuffled": x3(X_val_shuf),
        "test_shuffled": x3(X_test_shuf),
    }
    fit = dict(
        validation=(x3(sp.X_val), sp.y_val),
        epochs=s.series_epochs,
        batch_size=s.series_batch_size,
        cache=cache,
        tag="series",
    )

    def full_score(preds) -> dict:
        inv = {k: sp.inverse(v) for k, v in preds.items()}
        return {
            **score(inv["val"], inv["test"]),
            "val_shuffled": regression_metrics(y_val, inv["val_shuffled"]),
            "test_shuffled": regression_metrics(y_test, inv["test_shuffled"]),
        }

    out["models"], per_seed, test_preds = {}, {}, {}
    log.info("   [series 3/4] %d seeds per model", s.series_seeds)
    for key in s.series_models:
        spec = specs[key]
        rows = []
        for k in range(max(1, s.series_seeds)):
            f = fit_keras(spec, x3(sp.X_train), sp.y_train, evals, seed=seed + k,
                          save_weights=k == 0 and key == "lstm", **fit)  # fmt: skip
            rows.append(full_score(f.preds))
            if k == 0:
                h = f.meta["history"]
                test_preds[key] = sp.inverse(f.preds["test"])
                out["models"][key] = {
                    "label": spec.label,
                    "params": spec.build().count_params(),
                    "seconds": f.meta["seconds"],
                    "history": h,
                    "final_val_mse_scaled": h["val_loss"][-1],
                    "best_epoch": int(np.argmin(h["val_loss"])) + 1,
                    "weights_key": f.key if key == "lstm" else None,
                    **rows[0],
                }
        per_seed[key] = rows
    out["seeds"] = {key: _series_seed_summary(rows, out) for key, rows in per_seed.items()}
    if {"rnn", "lstm"} <= set(per_seed):
        out["paired"] = {
            f"rnn_vs_lstm_{split}_mse": paired_difference(
                [r[split]["mse"] for r in per_seed["lstm"]],
                [r[split]["mse"] for r in per_seed["rnn"]],
            )  # positive mean / "a_wins" = seeds where the RNN has the lower MSE
            for split in ("val", "test")
        }

    # 4. forecasts for the figures, and the month after the data ends (Part 5's tool)
    log.info("   [series 4/4] forecasts")
    out["forecasts"] = {
        "dates": [d.strftime("%Y-%m") for d in sp.series.index[sp.test_rows]],
        "actual": y_test.tolist(),
        "arima": pred[sp.test_rows].tolist(),
        "seasonal_naive": sp.inverse(baselines.seasonal_naive(sp.X_test)).tolist(),
        **{k: v.tolist() for k, v in test_preds.items()},
    }
    out["next_month"] = _next_month(cfg, sp, ar.next_month, cache, out)
    out["sizes"] = {
        "months": len(sp.series),
        "train": len(sp.y_train),
        "val": len(sp.y_val),
        "test": len(sp.y_test),
        "n_fit": sp.n_fit,
        "val_start": sp.series.index[sp.val_rows][0].strftime("%Y-%m"),
        "test_start": sp.series.index[sp.test_rows][0].strftime("%Y-%m"),
        "test_end": sp.series.index[sp.test_rows][-1].strftime("%Y-%m"),
    }
    return out


def _series_seed_summary(rows: list[dict], out: dict) -> dict:
    arima_test = out["arima"]["test"]["mse"]
    naive_test = out["baselines"]["seasonal_naive"]["test"]["mse"]
    res = {"n": len(rows)}
    for split in ("val", "test", "val_shuffled", "test_shuffled"):
        for metric in ("mse", "r2"):
            res[f"{split}_{metric}"] = summarize([r[split][metric] for r in rows])
    res["beats_arima_test"] = int(sum(r["test"]["mse"] < arima_test for r in rows))
    res["beats_seasonal_naive_test"] = int(sum(r["test"]["mse"] < naive_test for r in rows))
    return res


def _next_month(
    cfg: PipelineConfig, sp: data.SeriesSplit, arima_next: float, cache: Cache, out: dict
) -> dict:
    """January 2024 (the month after the lab's data): LSTM, ARIMA and FRED's actual value."""
    spec = series_specs(sp.look_back)["lstm"]
    key = out["models"].get("lstm", {}).get("weights_key")
    lstm = None
    if key and (w := cache.weights_path(key)) is not None and w.exists():
        model = load_model(spec, w)
        window = sp.scaled[-sp.look_back :].reshape(1, sp.look_back, 1)
        lstm = float(sp.inverse(model.predict(window, verbose=0))[0])
    target = (sp.series.index[-1] + pd.DateOffset(months=1)).strftime("%Y-%m")
    full = data.read_fred_csv(cfg.paths.series_csv)
    actual = full[full.index.strftime("%Y-%m") == target]
    return {
        "month": target,
        "lstm": lstm,
        "arima": arima_next,
        "actual": float(actual.iloc[0]) if len(actual) else None,
    }


# ---- summary -----------------------------------------------------------------------


def _shuffle_summary(text: dict, ser: dict) -> dict:
    """The lab's Part 4 table, plus every other model."""
    t = {
        key: {"original": m["val"]["auc"], "shuffled": m["val_shuffled"]["auc"]}
        for key, m in {**text["models"], "bow": text["bow"]}.items()
    }
    s = {
        key: {
            "val": {"original": m["val"]["r2"], "shuffled": m["val_shuffled"]["r2"]},
            "test": {"original": m["test"]["r2"], "shuffled": m["test_shuffled"]["r2"]},
        }
        for key, m in ser["models"].items()
    }
    return {"text_val_auc": t, "series_r2": s}


def _meta(
    cfg: PipelineConfig, quick: bool, t: data.TextSplit, sp: data.SeriesSplit, seconds: float
) -> dict:
    s = cfg.study
    return {
        "package_version": __version__,
        "quick": quick,
        "seed": cfg.seed,
        "text_epochs": s.text_epochs,
        "text_batch_size": s.text_batch_size,
        "vocab_size": s.vocab_size,
        "maxlen": s.maxlen,
        "series_id": s.series_id,
        "series_epochs": s.series_epochs,
        "series_batch_size": s.series_batch_size,
        "look_back": s.look_back,
        "text_seeds": s.text_seeds,
        "series_seeds": s.series_seeds,
        "n_text_train": int(len(t.y_train)),
        "n_text_val": int(len(t.y_val)),
        "n_text_test": int(len(t.y_test)),
        "n_months": int(len(sp.series)),
        "runtime_seconds": seconds,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "python": platform.python_version(),
        "hardware": _hardware(),
    }


def _hardware() -> str:
    """'GPU (<name>)' when TensorFlow sees a GPU, else 'CPU only (<arch>)'."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return f"CPU only ({platform.machine()})"
    name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "unknown")
    return f"GPU ({name})"


def _log_summary(r: dict) -> None:
    for m in [*r["text"]["models"].values(), r["text"]["bow"]]:
        log.info("   %-36s val AUC %.4f · acc %.4f", m["label"], m["val"]["auc"],
                 m["val"]["accuracy"])  # fmt: skip
    ser = r["series"]
    for m in [ser["arima"], *ser["baselines"].values(), *ser["models"].values()]:
        log.info("   %-36s test MSE %7.3f · R² %.4f", m["label"], m["test"]["mse"], m["test"]["r2"])
