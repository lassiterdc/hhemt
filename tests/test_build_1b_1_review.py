"""Reviewer probes for chunk 1b.1 (uncommitted)."""

from __future__ import annotations

import pytest

from hhemt.adapters import registry

_MODULE = """
from hhemt.adapters import base, registry


class A:
    def declare(self):
        return base.Descriptor(
            key="{key}",
            label="L",
            launch_capabilities=base.LaunchCapabilities(frozenset({{base.ParallelForm.SERIAL}})),
        )

    def provision(self, system): pass
    def build_inputs(self, scenario): pass
    def compose_launch(self, run, *, pickup_where_leftoff, debug=False, verbose=True): raise NotImplementedError
    def judge_completion(self, run, stage): raise NotImplementedError
    def consolidate(self, scenario): pass


registry.register(A())
"""


@pytest.fixture
def isolated(monkeypatch):
    for name in ("_ADAPTERS", "_DESCRIPTORS", "_COMPILED_PATTERNS"):
        monkeypatch.setattr(registry, name, dict(getattr(registry, name)))
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", [])
    monkeypatch.setattr(registry, "_IMPORTED_MODULES", set())
    monkeypatch.setattr(registry, "ADAPTER_MODULES", {})


def test_keys_docstring_says_in_tree_keys_precede_test_module_keys(tmp_path, monkeypatch, isolated):
    """keys() documents ADAPTER_MODULES order 'followed by any test module registered later'."""
    (tmp_path / "rv_intree_mod.py").write_text(_MODULE.format(key="intree"))
    (tmp_path / "rv_test_mod.py").write_text(_MODULE.format(key="testmod"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(registry.ADAPTER_MODULES, "intree", "rv_intree_mod")
    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, "rv_test_mod")
    assert registry.keys() == ("intree", "testmod")
