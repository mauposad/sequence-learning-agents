"""The study as a sequence of stages, each reading the previous stage's artifacts.

ingest  -> data/raw/imdb.npz, data/raw/imdb_word_index.json
eda     -> reports/eda.json, reports/figures/eda/*.png
train   -> reports/results.json, reports/figures/*.png (fits cached in models/cache)
report  -> docs/index.html (+ docs/assets/*.png)
agent   -> reports/agent.json (optional: LangChain agent over the cached models)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ..config import PipelineConfig
from . import agent, eda, ingest, report, train

log = logging.getLogger("seqagents")

STAGES: dict[str, Callable[..., object]] = {
    "ingest": ingest.run,
    "eda": eda.run,
    "train": train.run,
    "report": report.run,
}

#: stages that only run when named explicitly (optional dependencies)
EXTRA_STAGES: dict[str, Callable[..., object]] = {"agent": agent.run}

#: stages whose work depends on --quick
QUICK_AWARE = {"train"}


def run(cfg: PipelineConfig, stages: list[str] | None = None, quick: bool = False) -> None:
    for name in stages or list(STAGES):
        log.info("── stage: %s", name)
        start = time.perf_counter()
        fn = STAGES.get(name) or EXTRA_STAGES[name]
        if name in QUICK_AWARE:
            fn(cfg, quick=quick)
        else:
            fn(cfg)
        log.info("   done in %.1fs", time.perf_counter() - start)
