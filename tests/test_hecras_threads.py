"""AC-H1-1 (chunk H1): ``hecras_threads`` sets a HEC-RAS solve's thread exports and its rule's CPU request.

Set, the solve stage exports ``OMP_NUM_THREADS``/``MKL_NUM_THREADS`` at the value and the emitted simulation rule
requests that many CPUs (one task, no GPU), whatever the TRITON run mode's own request is. Unset, the solve keeps its
``n_omp_threads``-else-1 fallback and the rule is exactly the run mode's. A TRITON rule never takes the value.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError, create_model

import hhemt.system  # noqa: F401
from hhemt.adapters import registry
from hhemt.config.analysis import analysis_config

_GEN_KWARGS = dict(process_system_level_inputs=True, prepare_scenarios=True, process_timeseries=True)
_HECRAS_KEYS = ["hecras2d", "hecras2dloose", "hecras2dpipe"]


def _solve_exports(tmp_path: Path, key: str, **cfg) -> tuple[str, str]:
    """The ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` values the composed solve stage exports."""
    entry = SimpleNamespace(sha256="b" * 64, engine_dir=None, executable=None)
    run = SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis=SimpleNamespace(
            cfg_analysis=SimpleNamespace(**cfg),
            _system=SimpleNamespace(
                cfg_system=SimpleNamespace(solver_images={key: {"prepare": entry, "solve": entry}})
            ),
        ),
        _analysis_level_model_logfile=lambda k: tmp_path / "model.log",
    )
    _prepare, solve = registry.get(key).compose_launch(run, pickup_where_leftoff=False)  # ty: ignore[invalid-argument-type]  # stand-in run
    body = solve.arguments[1]
    (omp,) = re.findall(r"OMP_NUM_THREADS=(\d+)", body)
    (mkl,) = re.findall(r"MKL_NUM_THREADS=(\d+)", body)
    return omp, mkl


@pytest.mark.parametrize("key", _HECRAS_KEYS)
def test_a_set_value_drives_both_exports_over_n_omp_threads(tmp_path, key):
    assert _solve_exports(tmp_path, key, hecras_threads=8, n_omp_threads=2) == ("8", "8")


@pytest.mark.parametrize("key", _HECRAS_KEYS)
@pytest.mark.parametrize(("n_omp", "expected"), [(2, "2"), (None, "1")])
def test_unset_falls_back_to_n_omp_threads_else_one(tmp_path, key, n_omp, expected):
    assert _solve_exports(tmp_path, key, hecras_threads=None, n_omp_threads=n_omp) == (expected, expected)


def test_the_field_defaults_to_unset_and_refuses_less_than_one():
    field = analysis_config.model_fields["hecras_threads"]
    assert field.default is None
    # A one-field model carrying the real field, so its constraint is the one checked.
    model = create_model("_OneField", hecras_threads=(int | None, field))
    assert model(hecras_threads=1).model_dump() == {"hecras_threads": 1}
    assert model(hecras_threads=None).model_dump() == {"hecras_threads": None}
    with pytest.raises(ValidationError):
        model(hecras_threads=0)


def _sim_rule_block(snakefile: str, key: str) -> str:
    header = re.search(rf"^rule run_{key}:", snakefile, flags=re.MULTILINE)
    assert header, f"no run rule for {key}"
    nxt = re.search(r"^rule ", snakefile[header.end() :], flags=re.MULTILINE)
    return snakefile[header.start() : header.end() + nxt.start()] if nxt else snakefile[header.start() :]


def _snakefile(analysis, monkeypatch, keys, **fields) -> str:
    cfg = analysis.cfg_analysis
    monkeypatch.setattr(cfg, "adapter_keys", list(keys))
    for name, value in fields.items():
        monkeypatch.setattr(cfg, name, value)
    return analysis._workflow_builder.generate_snakefile_content(**_GEN_KWARGS)


def test_a_set_value_is_the_hecras_rules_threads_and_cpu_request_and_leaves_triton_alone(
    synth_multi_sim_builder, monkeypatch
):
    sf = _snakefile(synth_multi_sim_builder, monkeypatch, ["triton", "hecras2d"], hecras_threads=8, n_omp_threads=2)
    hecras = _sim_rule_block(sf, "hecras2d")
    assert re.search(r"^\s*threads:\s*8\s*$", hecras, flags=re.MULTILINE), hecras
    assert "cpus_per_task=8" in hecras.replace(" ", ""), hecras
    triton = _sim_rule_block(sf, "triton")
    assert not re.search(r"^\s*threads:\s*8\s*$", triton, flags=re.MULTILINE), triton


def test_unset_leaves_the_hecras_rule_as_the_run_mode_makes_it(synth_multi_sim_builder, monkeypatch):
    unset = _snakefile(synth_multi_sim_builder, monkeypatch, ["hecras2d"], hecras_threads=None, n_omp_threads=2)
    explicit = _snakefile(synth_multi_sim_builder, monkeypatch, ["hecras2d"], hecras_threads=8, n_omp_threads=2)
    assert not re.search(r"^\s*threads:\s*8\s*$", _sim_rule_block(unset, "hecras2d"), flags=re.MULTILINE)
    assert re.search(r"^\s*threads:\s*8\s*$", _sim_rule_block(explicit, "hecras2d"), flags=re.MULTILINE)


def test_a_sensitivity_members_hecras_rule_takes_that_members_value(synth_sensitivity_builder, monkeypatch):
    analysis = synth_sensitivity_builder
    sensitivity = analysis.sensitivity
    for member in sensitivity.members.values():
        monkeypatch.setattr(member.cfg_analysis, "adapter_keys", ["hecras2d"])
        monkeypatch.setattr(member.cfg_analysis, "hecras_threads", 8)
        monkeypatch.setattr(member.cfg_analysis, "n_omp_threads", 2)
    monkeypatch.setattr(type(sensitivity.class_table), "head_keys", lambda self, member_id: ("hecras2d",))
    sf = sensitivity._workflow_builder.generate_master_snakefile_content(**_GEN_KWARGS)
    blocks = re.findall(r"^rule simulation_hecras2d_member_\w+:.*?(?=^rule )", sf, flags=re.MULTILINE | re.DOTALL)
    assert blocks
    for block in blocks:
        assert re.search(r"^\s*threads:\s*8\s*$", block, flags=re.MULTILINE), block
        assert "cpus_per_task=8" in block.replace(" ", ""), block
        assert "tasks=1," in block.replace(" ", ""), block
