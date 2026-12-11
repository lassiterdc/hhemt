"""Review probe for chunk 1g.1: under pytest-xdist the record's exclusion set must still be
the universe minus the selection.

The main gate (`.github/workflows/test.yml`) runs `pytest tests -n auto --dist loadgroup`, so a record that can only
report "unavailable" there records nothing about what the gate left out.
"""

import json
import os
from pathlib import Path

pytest_plugins = ["pytester"]

_REPO = Path(__file__).resolve().parents[1]
_CONFTEST = """
from tests import _result_record


def pytest_addoption(parser):
    _result_record.add_options(parser)


def pytest_configure(config):
    _result_record.register(config)
"""
_TESTS = """
import pytest


def test_passes():
    pass


@pytest.mark.slow
def test_slow_one():
    pass
"""


def test_the_exclusion_set_survives_an_xdist_run(pytester, monkeypatch):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_child=_TESTS)
    pytester.makeini("[pytest]\nmarkers =\n    slow: slow\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(_REPO), os.environ.get("PYTHONPATH", "")]))
    pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--result-record=result_record.json", "-n", "2", "-m", "not slow"
    )
    record = json.loads((pytester.path / "result_record.json").read_text(encoding="utf-8"))

    assert record["exclusion_set"]["universe_count"] == 2, record["harness_findings"]
    assert record["exclusion_set"]["excluded"] == ["test_child.py::test_slow_one"]
    assert record["exclusion_set"]["selected"] == ["test_child.py::test_passes"]
