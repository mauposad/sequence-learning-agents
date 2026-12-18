"""Results figures, rendered from results.json at the end of the train stage."""

from __future__ import annotations

from pathlib import Path

from .. import plots

FIGURES = (
    "text_models",
    "text_learning_curves",
    "l2_sweep",
    "shuffle_effect",
    "series_forecasts",
    "series_models",
    "series_learning_curves",
)


def render(r: dict, out: Path) -> list[Path]:
    t, s, nb = r["text"], r["series"], r["notebook"]
    paths = [plots.text_models(t["models"], t["bow"], t["seeds"], nb["text"]["models"],
                               out / "text_models.png")]  # fmt: skip
    if t["long"]:
        paths.append(plots.text_learning_curves(t["long"], r["meta"]["text_epochs"],
                                                out / "text_learning_curves.png"))  # fmt: skip
    if t["l2_sweep"]:
        paths.append(plots.l2_sweep(t["l2_sweep"], out / "l2_sweep.png"))
    labels = {k: m["label"] for k, m in {**t["models"], "bow": t["bow"]}.items()}
    text_shuffle = {k: {**v, "label": labels[k]} for k, v in r["shuffle"]["text_val_auc"].items()}
    series_shuffle = {
        k: {**v, "label": s["models"][k]["label"]} for k, v in r["shuffle"]["series_r2"].items()
    }
    paths.append(plots.shuffle_effect(text_shuffle, series_shuffle, out / "shuffle_effect.png"))
    series_labels = {"arima": "ARIMA", **{k: m["label"] for k, m in s["models"].items()}}
    paths.append(plots.series_forecasts(s["forecasts"], series_labels,
                                        out / "series_forecasts.png"))  # fmt: skip
    paths.append(plots.series_models(s, nb["series"]["models"], out / "series_models.png"))
    paths.append(plots.series_learning_curves(s["models"], out / "series_learning_curves.png"))
    return paths
