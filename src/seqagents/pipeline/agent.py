"""Optional stage: Part 5, the LangChain agent over the trained models.

reports/agent.json. Loads the text LSTM (A2) and series LSTM (B2) weights that the train
stage cached, so run it with the same --cache-dir. Tool checks need no API key; the agent
transcripts need the [agent] extra and the key named in [agent] api_key_env.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date

from .. import agent, data
from ..config import PipelineConfig
from ..experiments import Cache, load_model, series_specs, text_specs

log = logging.getLogger("seqagents")


def run(cfg: PipelineConfig) -> dict:
    p = cfg.paths
    if not p.results_json.exists():
        raise FileNotFoundError(f"{p.results_json} not found: run the 'train' stage first.")
    r = json.loads(p.results_json.read_text())
    quick = r["meta"]["quick"]
    s = cfg.for_run(quick).study
    cache = Cache(p.cache_dir / ("quick" if quick else "full"))

    def weights(key: str | None, what: str):
        w = cache.weights_path(key) if key else None
        if w is None or not w.exists():
            raise FileNotFoundError(
                f"cached {what} weights not found under {cache.root}: run 'train' with the same "
                "--cache-dir first."
            )
        return w

    text_w = weights(r["text"]["models"]["lstm"]["weights_key"], "text LSTM")
    series_w = weights(r["series"]["models"]["lstm"]["weights_key"], "series LSTM")
    text_model = load_model(text_specs(s.maxlen, s.vocab_size)["lstm"], text_w)
    sp = data.series_split(data.load_series(p.series_csv, s.start, s.end), s.look_back,
                           s.train_frac, s.val_frac)  # fmt: skip
    series_model = load_model(series_specs(s.look_back)["lstm"], series_w)
    forecaster = agent.Forecaster(series_model, sp)
    word_index = data.load_word_index(p.word_index)

    nm = r["series"]["next_month"]
    out: dict = {
        "meta": {
            "quick": quick,
            "generated": date.today().isoformat(),
            "provider": cfg.agent.provider,
            "model": cfg.agent.model,
            "temperature": cfg.agent.temperature,
        },  # fmt: skip
        "tool_checks": agent.tool_checks(text_model, word_index, s.vocab_size, s.maxlen),
        "forecast": {
            "month": forecaster.month,
            "lstm": forecaster.next_month(),
            "arima": nm["arima"],
            "actual": nm["actual"],
        },  # fmt: skip
        "transcripts": None,
    }

    key = os.environ.get(cfg.agent.api_key_env)
    if not key:
        out["transcripts_skipped"] = f"${cfg.agent.api_key_env} is not set"
        log.info("   %s not set: recorded tool checks only", cfg.agent.api_key_env)
    else:
        tools = {
            v: agent.make_tools(v, text_model, word_index, forecaster, s.vocab_size, s.maxlen)
            for v in ("lab", "fixed")
        }
        a = cfg.agent
        out["transcripts"] = agent.run_transcripts(
            lambda: agent.init_llm(a.provider, a.model, a.temperature), tools
        )
        for variant, rows in out["transcripts"].items():
            for row in rows:
                log.info("   [%s] %s -> %s", variant, row["prompt"][:40], row["reply"][:80])

    p.agent_json.parent.mkdir(parents=True, exist_ok=True)
    p.agent_json.write_text(json.dumps(out, indent=2))
    for row in out["tool_checks"]:
        log.info("   %-52s lab %.3f · fixed %.3f", row["review"][:52], row["lab"]["p_positive"],
                 row["fixed"]["p_positive"])  # fmt: skip
    return out
