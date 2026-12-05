"""A serial-only adapter's member is planned under every run mode (change 1205-0042, item 2a).

``required_parallel_forms`` returns ``{run_mode}`` (or ``{mpi, openmp}`` for ``hybrid``) and the standalone SWMM adapter
declares only ``serial``, so ``build_class_table`` used to skip the stock SWMM member under ``openmp``, ``mpi``,
``hybrid`` and ``gpu``. The launch path already treats a serial-only descriptor as run-mode-blind (never
srun-wrapped), so the plan must too. SOLVER-FREE: real SWMM role derivation over a synthetic network, no solver.

POPULATION, DERIVED: every registered adapter x every ``run_mode`` literal of ``analysis_config``.
"""

from __future__ import annotations

import dataclasses
import typing
from pathlib import Path

import pytest

from hhemt.adapters import registry
from hhemt.adapters.base import LaunchCapabilities
from hhemt.config.analysis import analysis_config
from hhemt.sensitivity_classes import build_class_table
from tests.test_sensitivity_multi_adapter import _member, _model

RUN_MODES = typing.get_args(analysis_config.model_fields["run_mode"].annotation)

#: The forms a ``run_mode`` asks the adapter for, written out here independently of ``required_parallel_forms``.
FORMS_ASKED = {
    "serial": {"serial"},
    "openmp": {"openmp"},
    "mpi": {"mpi"},
    "gpu": {"gpu"},
    "hybrid": {"mpi", "openmp"},
}


def _status(tmp_path: Path, key: str, mode: str) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    member = _member(tmp_path, "m", _model(tmp_path, 1), mode=mode)
    member.cfg_analysis = member.cfg_analysis.model_copy(update={"adapter_keys": list(registry.keys())})
    return build_class_table({"m": member}, member.cfg_analysis).pair("m", key).status


def _is_defect(declared: frozenset[str], asked: set[str], status: str) -> str | None:
    """The defect a (declared forms, asked forms, status) triple shows, or ``None``."""
    serial_only = set(declared) == {"serial"}
    if serial_only and status == "skipped":
        return "a serial-only adapter's member is skipped"
    if not serial_only and not asked <= set(declared) and status != "skipped":
        return "a member asking a form the adapter lacks is planned"
    if not serial_only and asked <= set(declared) and status == "skipped":
        return "a member asking only forms the adapter declares is skipped"
    return None


def test_run_mode_table_covers_every_literal() -> None:
    assert set(FORMS_ASKED) == set(RUN_MODES)


def test_no_registered_adapter_is_misplanned_under_any_run_mode(tmp_path: Path) -> None:
    defects = []
    for key in registry.keys():
        declared = registry.descriptor(key).launch_capabilities.parallel_forms
        for mode in RUN_MODES:
            problem = _is_defect(declared, FORMS_ASKED[mode], _status(tmp_path / f"{key}_{mode}", key, mode))
            if problem:
                defects.append(f"{key} x {mode}: {problem}")
    assert not defects, defects


def test_control_the_pre_change_rule_flags_exactly_the_serial_only_adapters_under_the_parallel_modes() -> None:
    """Control that must be flagged: ``required - forms`` with no serial-only exemption (the old rule)."""
    flagged = set()
    for key in registry.keys():
        declared = registry.descriptor(key).launch_capabilities.parallel_forms
        for mode in RUN_MODES:
            old_status = "skipped" if FORMS_ASKED[mode] - set(declared) else "head"
            if _is_defect(declared, FORMS_ASKED[mode], old_status):
                flagged.add((key, mode))
    serial_only = {k for k in registry.keys() if registry.descriptor(k).launch_capabilities.serial_only}
    assert "swmm" in serial_only
    assert flagged == {(key, mode) for key in serial_only for mode in RUN_MODES if mode != "serial"}


def test_an_adapter_declaring_only_openmp_is_skipped_under_mpi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: the cannot-run-a-form skip survives for an adapter that is NOT serial-only."""
    real = registry.descriptor

    def descriptor(key: str):
        d = real(key)
        if key != "triton":
            return d
        return dataclasses.replace(d, launch_capabilities=LaunchCapabilities(frozenset({"openmp"})))

    monkeypatch.setattr("hhemt.sensitivity_classes.registry.descriptor", descriptor)
    assert _status(tmp_path / "mpi", "triton", "mpi") == "skipped"
    assert _status(tmp_path / "openmp", "triton", "openmp") != "skipped"
    assert _status(tmp_path / "hybrid", "triton", "hybrid") == "skipped"


def test_serial_only_is_a_property_of_the_declared_forms() -> None:
    assert LaunchCapabilities(frozenset({"serial"})).serial_only
    assert not LaunchCapabilities(frozenset({"serial", "openmp"})).serial_only
    assert not LaunchCapabilities(frozenset({"openmp"})).serial_only
