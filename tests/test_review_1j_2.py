"""Reviewer probes for chunk 1j.2 (DR-12 sink declarations; the provision population on the seam double)."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from hhemt.adapters import registry

ROOT = Path(__file__).resolve().parents[1]


def _configured() -> list[str]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest-admission"]["sinks"]


def _declared_sink_pairs():
    registry.keys()
    return [(k, v) for k, v in registry.ADAPTER_SINKS.items() if v != registry.NO_SINKS]


@pytest.mark.parametrize(("key", "sinks"), _declared_sink_pairs())
def test_every_declared_sink_resolves_to_a_real_attribute(key, sinks):
    for sink in sinks:
        module, qualname = sink.split(":")
        obj = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        assert callable(obj), (key, sink)


#: The adapters whose provision is a compile of the system; ``hecras2d``'s provision runs an image stage through
#: ``run_image_stage`` and its sink is read in tests/test_hecras2d_adapter.py.
_COMPILE_SINK_PAIRS = [(k, v) for k, v in _declared_sink_pairs() if all(s.startswith("hhemt.system:") for s in v)]


@pytest.mark.parametrize(("key", "sinks"), _COMPILE_SINK_PAIRS)
def test_the_declared_sink_is_the_compile_call_the_adapters_provision_makes(key, sinks):
    """Probe: a declaration naming a configured but different sink would pass the shipped check."""
    called: list[str] = []

    class System:
        requested_builds = frozenset({key})
        recompile_if_already_done = False
        gpu_compilation_backend = None
        available_backends = ("cpu",)

        def __getattr__(self, name):
            if name.startswith("compile_"):
                return lambda **_k: called.append(name)
            if name.startswith("compilation_"):
                return True
            raise AttributeError(name)

    registry.get(key).provision(System())
    assert called, key
    assert {f"hhemt.system:TRITONSWMM_system.{n}" for n in called} == set(sinks)


def test_a_real_collection_of_the_check_module_errors_naming_an_undeclared_adapter():
    """Probe: pytest's own collection (not an importlib re-exec) reports the offending adapter and fails."""
    code = (
        "import sys, pytest\n"
        "from hhemt.adapters import registry\n"
        "_k = registry.keys\n"
        "registry.keys = lambda: (*_k(), 'ghostmodel')\n"
        "sys.exit(pytest.main(['--collect-only','-q','-p','no:cacheprovider',"
        "'tests/test_adapter_sink_declarations.py']))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode != 0
    assert "ghostmodel" in done.stdout + done.stderr


def test_the_check_refuses_a_declared_sink_missing_from_the_configured_list():
    from tests import test_adapter_sink_declarations as mod

    problems = mod.declaration_problems(
        ("x",), {"x": ("hhemt.system:TRITONSWMM_system.nope",)}, frozenset(_configured())
    )
    assert problems
    assert "'x'" in problems[0]


def test_the_removed_predecessor_is_off_the_list_and_the_record_matches_the_list():
    listed = (ROOT / "tests" / "simulation_list.txt").read_text(encoding="utf-8")
    assert "test_setup_workflow_toggle_off_skip" not in listed
    count = sum(1 for line in listed.splitlines() if line.strip() and not line.startswith("#"))
    record = json.loads((ROOT / "tests" / "admission_record.json").read_text(encoding="utf-8"))
    assert record["simulation_listed"] == count
