"""Load the pipeline configuration from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from . import SEED

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.toml"


@dataclass(frozen=True)
class Paths:
    imdb_npz: Path
    word_index: Path
    series_csv: Path
    cache_dir: Path
    reports_dir: Path
    site_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def results_json(self) -> Path:
        return self.reports_dir / "results.json"

    @property
    def eda_json(self) -> Path:
        return self.reports_dir / "eda.json"

    @property
    def agent_json(self) -> Path:
        return self.reports_dir / "agent.json"


@dataclass(frozen=True)
class StudyConfig:
    # Part 2: text
    vocab_size: int = 5000
    maxlen: int = 200
    val_size: float = 0.2
    text_epochs: int = 5
    text_batch_size: int = 128
    text_models: tuple[str, ...] = ("rnn", "lstm", "lstm_l2")
    # Part 3: series
    series_id: str = "IPG2211A2N"
    start: str = "1990-01-01"
    end: str = "2023-12-01"
    look_back: int = 12
    train_frac: float = 0.64
    val_frac: float = 0.80
    series_epochs: int = 200
    series_batch_size: int = 32
    series_models: tuple[str, ...] = ("rnn", "lstm")
    arima_order: tuple[int, ...] = (1, 1, 1)
    arima_seasonal: tuple[int, ...] = (0, 1, 1, 12)
    # extensions
    extra_text_models: tuple[str, ...] = ()
    text_seeds: int = 1
    l2_grid: tuple[float, ...] = ()
    l2_seeds: int = 1
    text_long_epochs: int = 0
    series_seeds: int = 1
    # quick-mode subsample sizes; None = everything
    text_n_train: int | None = None
    text_n_val: int | None = None
    text_n_test: int | None = None


@dataclass(frozen=True)
class AgentConfig:
    provider: str = "google_genai"
    model: str = "gemini-3.8-flash"
    temperature: float = 0.0
    api_key_env: str = "GEMINI_API_KEY"


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    paths: Paths
    study: StudyConfig
    quick_study: StudyConfig
    agent: AgentConfig = field(default_factory=AgentConfig)

    def with_cache_dir(self, cache_dir: Path | str) -> PipelineConfig:
        """Redirect the fit cache, e.g. to persistent storage on a hosted notebook."""
        return replace(self, paths=replace(self.paths, cache_dir=Path(cache_dir)))

    def for_run(self, quick: bool) -> PipelineConfig:
        """The config to execute: the full study, or its --quick smoke-test variant."""
        return replace(self, study=self.quick_study) if quick else self


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path = ROOT) -> PipelineConfig:
    raw = tomllib.loads(Path(path).read_text())
    paths = Paths(**{k: root / v for k, v in raw["paths"].items()})
    text, series, ext = raw["text"], raw["series"], raw.get("extended", {})
    study = StudyConfig(
        **_tuples(
            {
                "vocab_size": text["vocab_size"],
                "maxlen": text["maxlen"],
                "val_size": text["val_size"],
                "text_epochs": text["epochs"],
                "text_batch_size": text["batch_size"],
                "text_models": text["models"],
                **{k: v for k, v in series.items() if k not in ("epochs", "batch_size", "models")},
                "series_epochs": series["epochs"],
                "series_batch_size": series["batch_size"],
                "series_models": series["models"],
                "extra_text_models": ext.get("text_models", []),
                **{k: v for k, v in ext.items() if k != "text_models"},
            }
        )
    )
    known = {f.name for f in fields(StudyConfig)}
    quick = _tuples(raw.get("quick", {}))
    if unknown := set(quick) - known:
        raise ValueError(f"unknown [quick] keys: {sorted(unknown)}")
    return PipelineConfig(
        seed=raw.get("seed", SEED),
        paths=paths,
        study=study,
        quick_study=replace(study, **quick),
        agent=AgentConfig(**raw.get("agent", {})),
    )
