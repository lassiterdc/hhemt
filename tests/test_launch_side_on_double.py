"""Launch-side orchestration on the seam's test double: the compile phase of ``setup_workflow.main``.

ADR-7 wave 3 / ASR-8: launch-side behaviour (workflow, scheduling and launch) is asserted through the seam's test
double, not through a solver adapter. ``setup_workflow`` drives every adapter's ``provision`` act through the
registry and names no solver, so the population below runs over a double whose provision act has the same two
halves a solver adapter's has (build when asked to, assert the tier otherwise) and wraps nothing:

POPULATION: (the double's toggle: listed in the analysis, not listed) x (its compile flag: passed, not passed)
x (its build: present, absent).
DEFECT PREDICATE: ``main`` returns non-zero although the adapter is not listed by the analysis.

This replaces ``tests/test_setup_workflow_toggle_off_skip.py``, whose three populations ran the same arm through
the TRITON-SWMM, TRITON-only and SWMM adapters with the solver's compile calls replaced by a stand-in system. The
per-solver messages those populations pinned belong to each adapter's bounded solver-specific set, which the
conformance suite and the adapters' own tests carry.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import sys
from types import SimpleNamespace

import pytest

from hhemt import setup_workflow as sw
from hhemt.adapters import base, registry
from tests.adapter_double import double_adapter

pytestmark = pytest.mark.contract("launch-side-on-double")

KEY = "doublebuild"
LABEL = "Double Build"
COMPILE_FLAG = "--compile-doublebuild"
COMPILE_REFUSAL = "Double Build has not been compiled"
BUILT_ATTR = "compilation_doublebuild_successful"
COMPILE_FAILURE = "Double Build compilation failed"


class BuildDoubleAdapter(double_adapter.DoubleAdapter):
    """The seam's double with a build lifecycle: a compile flag, a success attribute and a provision act.

    ``setup_workflow`` reads the flag from this module (``COMPILE_FLAG``) and the success attribute from the
    descriptor, as it does for a solver adapter, so nothing in the core names this adapter.
    """

    def declare(self) -> base.Descriptor:
        return dataclasses.replace(
            super().declare(),
            key=KEY,
            label=LABEL,
            compile_refusal=COMPILE_REFUSAL,
            compilation_success_attr=BUILT_ATTR,
            compilation_label=LABEL,
        )

    def provision(self, system) -> None:
        if KEY in getattr(system, "requested_builds", frozenset()):
            system.compile_doublebuild(
                recompile_if_already_done_successfully=getattr(system, "recompile_if_already_done", False),
                verbose=True,
            )
            if not getattr(system, BUILT_ATTR):
                raise ValueError(COMPILE_FAILURE)
            return
        if not getattr(system, BUILT_ATTR):
            raise ValueError(COMPILE_REFUSAL)


@pytest.fixture
def build_double_registered(monkeypatch):
    """Register the build double for one test and restore the registry, the key table and the compile table."""
    registry.keys()  # import the in-tree adapters first, so the copies below hold them
    monkeypatch.setattr(registry, "_ADAPTERS", dict(registry._ADAPTERS))
    monkeypatch.setattr(registry, "_DESCRIPTORS", dict(registry._DESCRIPTORS))
    monkeypatch.setattr(registry, "_REGISTRATION_ORDER", list(registry._REGISTRATION_ORDER))
    monkeypatch.setattr(registry, "_FAMILY_TO_KEY", dict(registry._FAMILY_TO_KEY))
    monkeypatch.setattr(registry, "_IMPORTED_MODULES", {*registry._IMPORTED_MODULES, __name__})
    monkeypatch.setitem(registry.ADAPTER_MODULES, KEY, __name__)
    registry.register(BuildDoubleAdapter())
    monkeypatch.setitem(sw._COMPILE_TARGETS, KEY, (LABEL, COMPILE_FLAG))


_CASES = list(itertools.product((True, False), (True, False), (True, False)))


def _case_id(case: tuple[bool, bool, bool]) -> str:
    listed, flag_passed, build_present = case
    return (
        f"{'listed' if listed else 'not_listed'}"
        f"-flag_{'passed' if flag_passed else 'not_passed'}"
        f"-build_{'present' if build_present else 'absent'}"
    )


class _StandInSystem:
    """Carries only what ``main`` and the double's provision act read."""

    gpu_compilation_backend = None

    def __init__(self, listed: bool, build_present: bool) -> None:
        self.enabled_adapter_keys = (KEY,) if listed else ()
        setattr(self, BUILT_ATTR, build_present)
        self.compiled = 0

    def process_system_level_inputs(self, **_kwargs) -> None:
        pass

    def retrieve_compilation_log(self, _backend: str) -> str:
        return ""

    def compile_doublebuild(self, **_kwargs) -> None:
        self.compiled += 1


def _run_main(monkeypatch, tmp_path, case) -> tuple[int, _StandInSystem]:
    listed, flag_passed, build_present = case
    system = _StandInSystem(listed, build_present)

    import hhemt.analysis
    import hhemt.config.loaders
    import hhemt.system

    monkeypatch.setattr(hhemt.system, "TRITONSWMM_system", lambda *a, **k: system)
    monkeypatch.setattr(
        hhemt.analysis,
        "TRITONSWMM_analysis",
        lambda *a, **k: SimpleNamespace(cfg_analysis=SimpleNamespace(n_gpus=0)),
    )
    monkeypatch.setattr(
        hhemt.config.loaders,
        "load_analysis_config",
        lambda *_a, **_k: SimpleNamespace(execution_environment="native"),
    )
    monkeypatch.setattr(sw, "_emit_runner_flag", lambda _args: None)

    system_yaml = tmp_path / "system.yaml"
    analysis_yaml = tmp_path / "analysis.yaml"
    system_yaml.write_text("")
    analysis_yaml.write_text("")
    argv = [
        "setup_workflow",
        "--system-config",
        str(system_yaml),
        "--analysis-config",
        str(analysis_yaml),
        "--process-system-inputs",
    ]
    if flag_passed:
        argv.append(COMPILE_FLAG)
    monkeypatch.setattr(sys, "argv", argv)
    return sw.main(), system


@pytest.mark.parametrize("case", _CASES, ids=[_case_id(c) for c in _CASES])
def test_a_provision_phase_for_an_unlisted_adapter_never_exits_non_zero(
    build_double_registered, monkeypatch, tmp_path, caplog, case
) -> None:
    """Applies the defect predicate to every member; the listed members pin today's behaviour."""
    listed, flag_passed, build_present = case
    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        exit_code, system = _run_main(monkeypatch, tmp_path, case)

    if not listed:
        assert exit_code == 0, f"{_case_id(case)}: exited {exit_code} although the adapter is not listed"
        assert system.compiled == 0, f"{_case_id(case)}: reached a compile for an unlisted adapter"
        skipped = [
            r.getMessage() for r in caplog.records if f"the analysis does not list the {KEY} adapter" in r.getMessage()
        ]
        assert bool(skipped) == flag_passed, f"{_case_id(case)}: skip notice {skipped!r} with flag_passed={flag_passed}"
        return

    # Listed: a present build succeeds, an absent one fails closed; the flag picks which message explains it.
    assert exit_code == (0 if build_present else 1), f"{_case_id(case)}: exited {exit_code}"
    assert system.compiled == (1 if flag_passed else 0), f"{_case_id(case)}: compiled {system.compiled} time(s)"
    if not build_present:
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        if flag_passed:
            assert any(COMPILE_FAILURE in m for m in errors), (
                f"{_case_id(case)}: expected {COMPILE_FAILURE!r}: {errors}"
            )
        else:
            refusal = sw._compile_tier_message(KEY, refused=True, gpu_target=False, hpc_config_present=False)
            assert refusal in errors, f"{_case_id(case)}: the refusal message changed: {errors}"
            assert COMPILE_FLAG in refusal


def test_the_double_is_registered_only_for_the_test_that_asks_for_it():
    """The population registers a second double key for its own duration, so no other test sees it."""
    assert KEY not in registry.keys()
    assert KEY not in sw._COMPILE_TARGETS
