.PHONY: install install-agent pipeline ingest eda train report agent quick test lint format clean

install:          ## create .venv and install the package with dev extras
	uv venv --python 3.12
	uv pip install -e ".[dev]"

install-agent:    ## add the optional agent stage's dependencies (LangChain + Gemini)
	uv pip install -e ".[dev,agent]"

pipeline:         ## run every stage (GPU: ~30 min; fits are cached and resumable)
	uv run --no-sync seqagents all

ingest eda train report:
	uv run --no-sync seqagents $@

agent:            ## LangChain agent over the trained models (needs install-agent + an API key)
	uv run --no-sync seqagents agent

quick:            ## smoke run of the whole pipeline: subsampled reviews, few epochs
	uv run --no-sync seqagents all --quick

test:             ## run the test suite
	uv run --no-sync pytest -q

lint:             ## ruff lint + format check
	uv run --no-sync ruff check src tests
	uv run --no-sync ruff format --check src tests

format:           ## auto-format and fix lint issues
	uv run --no-sync ruff format src tests
	uv run --no-sync ruff check --fix src tests

clean:            ## remove downloaded data, models and caches (keeps committed reports and docs)
	rm -rf data/raw models .pytest_cache .ruff_cache
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
