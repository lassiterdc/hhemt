"""DR-12 / AC-E1-1: every adapter in the seam's registry declares its sinks, or declares that it has none.

ADR-7's wave 3 arms this check so that an adapter that arrives later cannot be admitted with an undeclared
launch-layer sink: TO-1's refusal wraps only declared sinks, so an undeclared one would reach a solver from the
default tier. The check runs at import of this module, which makes it a *collection* error naming each offending
adapter, and not a test failure that a ``-k`` selection could step around. The plugin's code names no adapter
(ASR-11); the declarations live in ``hhemt.adapters.registry.ADAPTER_SINKS``.
"""

from __future__ import annotations

import importlib.util
import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest

from hhemt.adapters import registry
from tests.adapter_double import double_adapter  # the seam's test double, which declares no sinks

pytestmark = [pytest.mark.contract("adapter-sink-declarations"), pytest.mark.usefixtures("registered_double")]

_ROOT = Path(__file__).resolve().parents[1]


def _configured_sinks() -> frozenset[str]:
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return frozenset(pyproject["tool"]["pytest-admission"]["sinks"])


def declaration_problems(
    keys: tuple[str, ...], declarations: Mapping[str, object], configured: frozenset[str]
) -> list[str]:
    """One sentence per adapter whose sink declaration is missing or malformed, in key order."""
    problems = []
    for key in keys:
        if key not in declarations:
            problems.append(f"adapter {key!r} declares neither its sinks nor {registry.NO_SINKS!r}")
            continue
        declared = declarations[key]
        if declared == registry.NO_SINKS:
            continue
        if not isinstance(declared, tuple) or not declared or not all(isinstance(s, str) for s in declared):
            problems.append(
                f"adapter {key!r} declares {declared!r}; expected a non-empty tuple of sinks or {registry.NO_SINKS!r}"
            )
            continue
        problems.extend(
            f"adapter {key!r} declares {sink!r}, which is not in [tool.pytest-admission].sinks"
            for sink in declared
            if sink not in configured
        )
    return problems


def _collection_check() -> None:
    keys = registry.keys()
    if double_adapter.DOUBLE_KEY not in keys:  # registered per test, so absent at collection
        keys = (*keys, double_adapter.DOUBLE_KEY)
    problems = declaration_problems(keys, registry.ADAPTER_SINKS, _configured_sinks())
    if problems:
        raise registry.AdapterRegistrationError("; ".join(problems))


_collection_check()


def _import_this_module_afresh() -> None:
    """Execute this file's top level again, as a collection of it would."""
    spec = importlib.util.spec_from_file_location("_sink_declarations_probe", Path(__file__))
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_the_registry_as_shipped_declares_every_adapter():
    keys = registry.keys()
    assert set(registry.ADAPTER_MODULES) | {double_adapter.DOUBLE_KEY} <= set(keys)
    assert declaration_problems(keys, registry.ADAPTER_SINKS, _configured_sinks()) == []


def test_every_declaration_names_a_registered_adapter():
    """A stale row for an adapter that left the registry would read as a declaration nobody owns."""
    assert set(registry.ADAPTER_SINKS) <= set(registry.keys())


def test_an_adapter_with_no_declaration_fails_collection_naming_it(monkeypatch):
    monkeypatch.setattr(registry, "keys", lambda: (*registry.ADAPTER_MODULES, "ghostmodel"))
    with pytest.raises(registry.AdapterRegistrationError) as excinfo:
        _import_this_module_afresh()
    assert "'ghostmodel'" in str(excinfo.value)
    assert "'triton'" not in str(excinfo.value)


def test_removing_the_doubles_no_sinks_marker_fails_collection_naming_the_double(monkeypatch):
    without_double = {k: v for k, v in registry.ADAPTER_SINKS.items() if k != double_adapter.DOUBLE_KEY}
    monkeypatch.setattr(registry, "ADAPTER_SINKS", without_double)
    with pytest.raises(registry.AdapterRegistrationError, match=f"'{double_adapter.DOUBLE_KEY}'"):
        _import_this_module_afresh()


@pytest.mark.parametrize("declared", [(), "", "triton", ("not.configured:sink",), ("hhemt.system:x", 3)])
def test_a_malformed_or_unconfigured_declaration_is_a_problem(declared):
    problems = declaration_problems(("probe",), {"probe": declared}, _configured_sinks())
    assert len(problems) >= 1
    assert all("'probe'" in problem for problem in problems)


def test_a_configured_sink_declaration_and_the_no_sinks_marker_are_each_accepted():
    configured = _configured_sinks()
    sink = sorted(configured)[0]
    declarations = {"one": (sink,), "two": registry.NO_SINKS}
    assert declaration_problems(("one", "two"), declarations, configured) == []
