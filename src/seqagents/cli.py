"""Command-line entry point.

seqagents                  # run every stage
seqagents ingest train     # run selected stages
seqagents all --quick      # smoke run: subsampled reviews, a few epochs
seqagents train --cache-dir /content/drive/MyDrive/seqagents/cache   # resumable on Colab
seqagents agent            # optional: LangChain agent (needs the [agent] extra + API key)
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from .config import DEFAULT_CONFIG, load_config  # noqa: E402
from .pipeline import EXTRA_STAGES, STAGES, run  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="seqagents", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help=f"stages to run, in order: all, {', '.join(STAGES)} (default: all)"
        + (f"; optional: {', '.join(EXTRA_STAGES)}" if EXTRA_STAGES else ""),
    )
    p.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--quick", action="store_true", help="smoke run: small data, few epochs")
    p.add_argument(
        "--cache-dir",
        type=Path,
        help="where finished fits are cached (e.g. a mounted Google Drive folder on Colab)",
    )
    args = p.parse_args(argv)
    unknown = set(args.stages) - {"all", *STAGES, *EXTRA_STAGES}
    if unknown:
        p.error(f"unknown stage(s): {', '.join(sorted(unknown))}")

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("seqagents").setLevel(logging.INFO)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)  # tf.function retracing notes
    if not args.stages or "all" in args.stages:
        stages = [*STAGES, *(s for s in args.stages if s in EXTRA_STAGES)]
    else:
        stages = args.stages
    cfg = load_config(args.config)
    if args.cache_dir:
        cfg = cfg.with_cache_dir(args.cache_dir)
    run(cfg, stages, quick=args.quick)


if __name__ == "__main__":
    main()
