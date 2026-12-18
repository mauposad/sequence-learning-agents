"""Stage 1: fetch the IMDB arrays and word index; check the committed FRED snapshot.

data/raw/imdb.npz, data/raw/imdb_word_index.json  (downloaded, git-ignored)
data/fred/<series>.csv                              (committed; fetched only if missing)
"""

from __future__ import annotations

import logging

from .. import data
from ..config import PipelineConfig

log = logging.getLogger("seqagents")


def run(cfg: PipelineConfig) -> None:
    p, s = cfg.paths, cfg.study
    data.download(data.IMDB_URL, p.imdb_npz)
    data.download(data.WORD_INDEX_URL, p.word_index)
    log.info("   IMDB: %s (%.1f MB)", p.imdb_npz, p.imdb_npz.stat().st_size / 1e6)
    if not p.series_csv.exists():
        log.info("   %s missing: fetching the current FRED vintage", p.series_csv)
        data.download(data.FRED_URL.format(series_id=s.series_id), p.series_csv)
    series = data.load_series(p.series_csv, s.start, s.end)
    if str(series.index[-1].date()) != s.end:
        raise ValueError(f"{p.series_csv} ends {series.index[-1].date()}, expected {s.end}")
    log.info("   %s: %d months, %s to %s", s.series_id, len(series), s.start, s.end)
