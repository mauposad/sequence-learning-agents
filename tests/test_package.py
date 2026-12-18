import tomllib
from pathlib import Path

import seqagents

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject():
    with PYPROJECT.open("rb") as fh:
        meta = tomllib.load(fh)
    assert seqagents.__version__ == meta["project"]["version"]


def test_package_has_docstring():
    assert seqagents.__doc__
