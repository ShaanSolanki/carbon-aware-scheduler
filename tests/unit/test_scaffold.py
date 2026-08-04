"""Scaffold smoke tests (T0.1).

Deliberately minimal: they assert the package is importable and that the module
layout promised in the README actually exists. Their real job is to give
`make check` something to run on an empty codebase, and to fail loudly if a
subpackage is ever deleted or renamed without the docs following.
"""

import importlib

import pytest

import cas

# Every subpackage carries a docstring naming the synopsis module it implements
# (CONVENTIONS §9). If one is added, add it here.
SUBPACKAGES = [
    "cas.core",
    "cas.data",
    "cas.data.sources",
    "cas.forecast",
    "cas.schedule",
    "cas.attribution",
    "cas.k8s",
    "cas.api",
    "cas.api.routers",
    "cas.cli",
]


def test_version_is_set():
    assert cas.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_documented(name):
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} has no module docstring (CONVENTIONS §9)"


def test_cli_app_exposes_version():
    from typer.testing import CliRunner

    from cas.cli.main import app

    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert cas.__version__ in result.stdout
