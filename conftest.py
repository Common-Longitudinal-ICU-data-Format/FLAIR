"""Test setup shared by the whole suite."""

from pathlib import Path


def pytest_configure(config):
    # pyproject.toml sets --basetemp=output/pytest. pytest creates that folder
    # but not its parent, and output/ is gitignored, so a fresh clone has none.
    basetemp = config.getoption("basetemp", default=None)
    if basetemp:
        Path(basetemp).parent.mkdir(parents=True, exist_ok=True)
