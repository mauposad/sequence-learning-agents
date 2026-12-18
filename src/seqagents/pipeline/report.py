"""Stage: render the static HTML report (docs/index.html) for GitHub Pages.

A single page: results are embedded as JSON and drawn client-side with Plotly (from its
CDN); EDA images are copied to docs/assets/. Every number the narrative quotes comes from
``derive``, and every claim is gated on the data supporting it.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__
from ..config import PipelineConfig

log = logging.getLogger("seqagents")
TEMPLATES = Path(__file__).parent / "templates"
ASSETS = (
    "eda/review_lengths.png",
    "eda/vocab_coverage.png",
    "eda/polar_words.png",
    "eda/series_overview.png",
    "eda/seasonal_profile.png",
    "series_learning_curves.png",
)


def _noise(p: dict | None) -> dict | None:
    """A seed-paired difference with a rough 95% interval and a 'within noise' verdict."""
    if not p or p.get("mean") is None:
        return None
    n, sd = p["n"], p["std"] or 0.0
    half = 2 * sd / math.sqrt(n) if n > 1 else None
    return {
        **p,
        "half_width": half,
        "within_noise": half is not None and abs(p["mean"]) < half,
    }


def derive(r: dict, eda: dict, ag: dict | None) -> dict:
    """Comparisons quoted in the narrative, computed so the text can't drift from the data."""
    t, s, nb = r["text"], r["series"], r["notebook"]
    tm, seeds = t["models"], t["seeds"]
    d: dict = {}

    # --- text ------------------------------------------------------------------------
    d["lstm_val_auc"] = tm["lstm"]["val"]["auc"]
    d["rnn_val_auc"] = tm["rnn"]["val"]["auc"]
    d["lstm_minus_rnn"] = d["lstm_val_auc"] - d["rnn_val_auc"]
    d["nb_lstm_minus_rnn"] = (
        nb["text"]["models"]["lstm"]["auc"] - nb["text"]["models"]["rnn"]["auc"]
    )
    paired = t.get("paired", {})
    d["l2_pair"] = _noise(paired.get("lstm_vs_lstm_l2", {}).get("auc"))
    d["sigmoid_pair"] = _noise(paired.get("rnn_sigmoid_vs_rnn", {}).get("auc"))
    d["lstm_vs_sig_pair"] = _noise(paired.get("lstm_vs_rnn_sigmoid", {}).get("auc"))
    if "rnn_sigmoid" in tm:
        d["sigmoid_gain"] = tm["rnn_sigmoid"]["val"]["auc"] - d["rnn_val_auc"]
        gap = d["lstm_minus_rnn"]
        d["sigmoid_share_of_gap"] = d["sigmoid_gain"] / gap if gap > 0 else None
    d["seed_sd"] = {k: v["val_auc"]["std"] for k, v in seeds.items()}
    d["bow_val_auc"] = t["bow"]["val"]["auc"]
    lstm_seed_mean = seeds.get("lstm", {}).get("val_auc", {}).get("mean")
    d["bow_minus_lstm"] = d["bow_val_auc"] - (lstm_seed_mean or d["lstm_val_auc"])
    d["bow_test_auc"] = t["bow"]["test"]["auc"]
    d["best_neural_text"] = max(
        tm, key=lambda k: seeds.get(k, {}).get("val_auc", {}).get("mean") or tm[k]["val"]["auc"]
    )
    sweep = t.get("l2_sweep", [])
    if sweep:
        means = [row["val_auc"]["mean"] for row in sweep]
        best = max(sweep, key=lambda row: row["val_auc"]["mean"])
        d["l2_best"] = best["l2"]
        d["l2_range"] = max(means) - min(means)
        sds = [row["val_auc"]["std"] for row in sweep if row["n"] > 1]
        d["l2_mean_sd"] = sum(sds) / len(sds) if sds else None
        d["l2_zero_auc"] = next((row["val_auc"]["mean"] for row in sweep if row["l2"] == 0), None)
    long = t.get("long", {})
    if "lstm" in long:
        d["lstm_best_epoch"] = long["lstm"]["best_epoch_auc"]
        d["lstm_best_loss_epoch"] = long["lstm"]["best_epoch_loss"]
        d["lstm_long_final_auc"] = long["lstm"]["final_val_auc"]
        d["lstm_long_best_auc"] = long["lstm"]["best_val_auc"]
    if "rnn" in long and "rnn_sigmoid" in long:
        d["rnn_long_final"] = long["rnn"]["final_val_auc"]
        d["rnn_sig_long_final"] = long["rnn_sigmoid"]["final_val_auc"]
    d["lstm_shuffle_drop"] = seeds.get("lstm", {}).get("shuffle_auc_drop", {}).get("mean")
    d["text_shuffle"] = r["shuffle"]["text_val_auc"]

    # --- series ------------------------------------------------------------------------
    ar, sn, sm, ss = s["arima"], s["baselines"]["seasonal_naive"], s["models"], s["seeds"]
    d["arima_test_r2"] = ar["test"]["r2"]
    d["naive_test_r2"] = sn["test"]["r2"]
    d["arima_test_mse"] = ar["test"]["mse"]
    d["naive_test_mse"] = sn["test"]["mse"]
    d["nn_beats_arima"] = {k: v["beats_arima_test"] for k, v in ss.items()}
    d["nn_beats_naive"] = {k: v["beats_seasonal_naive_test"] for k, v in ss.items()}
    d["nn_seeds"] = max((v["n"] for v in ss.values()), default=0)
    d["nn_test_r2_mean"] = {k: v["test_r2"]["mean"] for k, v in ss.items()}
    d["nn_test_r2_range"] = {k: (v["test_r2"]["min"], v["test_r2"]["max"]) for k, v in ss.items()}
    d["any_nn_beats_arima"] = any(v > 0 for v in d["nn_beats_arima"].values())
    d["any_nn_beats_naive"] = any(v > 0 for v in d["nn_beats_naive"].values())
    rp = s.get("paired", {})
    if rp:
        d["rnn_wins_test"] = rp["rnn_vs_lstm_test_mse"]["a_wins"]
        d["rnn_wins_val"] = rp["rnn_vs_lstm_val_mse"]["a_wins"]
        d["rnn_lstm_n"] = rp["rnn_vs_lstm_test_mse"]["n"]
    d["series_best_epoch"] = {k: v["best_epoch"] for k, v in sm.items()}
    nbs = nb["series"]["models"]["arima"]
    d["vintage_ratio"] = nbs["test"]["mse"] / ar["test"]["mse"] if ar["test"]["mse"] else None
    d["vintage_scale"] = math.sqrt(d["vintage_ratio"]) if d["vintage_ratio"] else None
    d["arima_r2_diff"] = ar["test"]["r2"] - nbs["test"]["r2"]
    d["series_shuffle"] = r["shuffle"]["series_r2"]
    d["lstm_series_shuffled_r2"] = ss.get("lstm", {}).get("test_shuffled_r2", {}).get("mean")
    d["rnn_series_shuffled_r2"] = ss.get("rnn", {}).get("test_shuffled_r2", {}).get("mean")
    nm = s["next_month"]
    d["next"] = nm
    if nm.get("actual") is not None:
        d["next_err"] = {
            k: nm[k] - nm["actual"] for k in ("lstm", "arima") if nm.get(k) is not None
        }
    d["seasonal_amplitude"] = eda["series"]["seasonal_amplitude_pct"]

    # --- agent -------------------------------------------------------------------------
    if ag:
        checks = {row["review"]: row for row in ag["tool_checks"]}
        prompt_review = "This movie was terrible. Would never watch again"
        if prompt_review in checks:
            c = checks[prompt_review]
            d["punct"] = {
                "lab": c["lab"]["p_positive"],
                "fixed": c["fixed"]["p_positive"],
                "lab_oov": c["lab"]["oov_share"],
                "fixed_oov": c["fixed"]["oov_share"],
            }
        d["tool_rows_changed"] = sum(
            abs(row["lab"]["p_positive"] - row["fixed"]["p_positive"]) > 0.01
            for row in ag["tool_checks"]
        )
    return d


def replication_rows(r: dict) -> list[dict]:
    """The notebook's headline numbers next to this run's (R², not MSE: see the FRED note)."""
    nb, t, s, sh = r["notebook"], r["text"]["models"], r["series"], r["shuffle"]
    ts, ss = r["text"]["seeds"], s["seeds"]
    rows = []
    for key in ("rnn", "lstm", "lstm_l2"):
        rows.append({"metric": f"{t[key]['label']}: validation AUC",
                     "notebook": nb["text"]["models"][key]["auc"],
                     "run": t[key]["val"]["auc"],
                     "seeds": ts.get(key, {}).get("val_auc")})  # fmt: skip
    for key in ("rnn", "lstm", "lstm_l2"):
        rows.append({"metric": f"{t[key]['label']}: validation accuracy",
                     "notebook": nb["text"]["models"][key]["accuracy"],
                     "run": t[key]["val"]["accuracy"],
                     "seeds": ts.get(key, {}).get("val_accuracy")})  # fmt: skip
    rows.append({"metric": "ARIMA: R² after the fitting cut",
                 "notebook": nb["series"]["arima_after_fit_cut"]["r2"],
                 "run": s["arima"]["after_fit_cut"]["r2"]})  # fmt: skip
    for key, label in (("arima", "ARIMA"), ("rnn", "B1 · SimpleRNN"), ("lstm", "B2 · LSTM")):
        m = s["arima"] if key == "arima" else s["models"][key]
        for split in ("val", "test"):
            rows.append({"metric": f"{label}: {'validation' if split == 'val' else 'test'} R²",
                         "notebook": nb["series"]["models"][key][split]["r2"],
                         "run": m[split]["r2"],
                         "seeds": ss.get(key, {}).get(f"{split}_r2")})  # fmt: skip
    rows.append({"metric": "A2 · LSTM: validation AUC, words shuffled",
                 "notebook": nb["shuffle"]["text_lstm_val_auc"]["shuffled"],
                 "run": sh["text_val_auc"]["lstm"]["shuffled"],
                 "seeds": ts.get("lstm", {}).get("val_shuffled_auc")})  # fmt: skip
    rows.append({"metric": "B2 · LSTM: test R², months shuffled",
                 "notebook": nb["shuffle"]["series_lstm_test_r2"]["shuffled"],
                 "run": sh["series_r2"]["lstm"]["test"]["shuffled"],
                 "seeds": ss.get("lstm", {}).get("test_shuffled_r2")})  # fmt: skip
    # "outside" = the notebook's value is beyond this run's seed range by more than the
    # table's display precision allows (so 0.8664 vs a max of 0.8658 is not flagged)
    tol = 0.005
    for row in rows:
        sd = row.setdefault("seeds", None)
        has_range = bool(sd and sd.get("min") is not None and len(sd.get("values", [])) > 1)
        row["outside"] = has_range and not sd["min"] - tol <= row["notebook"] <= sd["max"] + tol
    return rows


def build_context(r: dict, eda: dict, ag: dict | None) -> dict:
    payload = {"results": r, "eda": eda, "agent": ag}
    return {
        "r": r,
        "eda": eda,
        "ag": ag,
        "d": derive(r, eda, ag),
        "nb": r["notebook"],
        "rep_rows": replication_rows(r),
        "data_json": json.dumps(payload, separators=(",", ":")),
        "version": __version__,
        "generated": date.today().isoformat(),
    }


def make_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def num(fmt):
        return lambda v, *a: "—" if v is None else fmt(v, *a)

    env.filters["pct"] = num(lambda v, n=1: f"{100 * v:.{n}f}%")
    env.filters["f2"] = num(lambda v: f"{v:.2f}")
    env.filters["f3"] = num(lambda v: f"{v:.3f}")
    env.filters["f1"] = num(lambda v: f"{v:.1f}")
    env.filters["s3"] = num(lambda v: f"{round(v, 3) + 0.0:+.3f}")  # no "-0.000"
    env.filters["s2"] = num(lambda v: f"{round(v, 2) + 0.0:+.2f}")
    env.filters["sci"] = num(lambda v: "0" if v == 0 else f"{v:g}")
    env.filters["int"] = num(lambda v: f"{v:,.0f}")
    env.filters["mins"] = num(lambda s: f"{s / 60:.0f} min" if s >= 60 else f"{s:.0f} s")
    return env


def render(context: dict) -> str:
    return make_env().get_template("report.html.j2").render(**context)


def run(cfg: PipelineConfig) -> Path:
    p = cfg.paths
    for f in (p.eda_json, p.results_json):
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run the 'eda' and 'train' stages first.")
    ag = json.loads(p.agent_json.read_text()) if p.agent_json.exists() else None
    context = build_context(
        json.loads(p.results_json.read_text()), json.loads(p.eda_json.read_text()), ag
    )
    site = p.site_dir
    (site / "assets").mkdir(parents=True, exist_ok=True)
    for rel in ASSETS:
        src = p.figures_dir / rel
        if src.exists():
            shutil.copyfile(src, site / "assets" / Path(rel).name)
    out = site / "index.html"
    out.write_text(render(context))
    (site / ".nojekyll").touch()
    log.info("   wrote %s (%.0f KB)", out, out.stat().st_size / 1024)
    return out
