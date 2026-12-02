"""AC-4.3 planning-only acceptance: real SWMM role derivation, no solver or compilation.

The 36-member C17 example is three network-detail versions, four surface
resolutions and three compute configurations (one serial), over three events.
Only CONDUITS/XSECTIONS change between versions, so their hydrology roles agree.
"""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from hhemt.adapters import registry
from hhemt.run_plan import run_plan
from hhemt.sensitivity_classes import (
    FIELD_PRODUCTS,
    GENERATED_MEMBER_IDENTITY_FIELDS,
    build_class_table,
    read_class_table,
)


class Config(BaseModel):
    model_config = ConfigDict(extra="allow")


def _model(tmp_path, diameter):
    path = tmp_path / f"network_{diameter}.inp"
    path.write_text(f"""[OPTIONS]
FLOW_UNITS CMS
FLOW_ROUTING DYNWAVE
[JUNCTIONS]
J1 0 2 0 0 0
[OUTFALLS]
O1 0 FREE NO
[CONDUITS]
C1 J1 O1 10 0.01 0 0 0 0
[XSECTIONS]
C1 CIRCULAR {diameter} 0 0 0 1
[COORDINATES]
J1 0 0
O1 10 0
""")
    return path


def _member(tmp_path, mid, model, resolution=1, mode="serial", **overrides):
    cfg = Config(
        adapter_keys=list(registry.keys()),
        run_mode=mode,
        swmm_threads=1,
        n_mpi_procs=2 if mode == "mpi" else 1,
        n_omp_threads=2 if mode == "openmp" else 1,
        n_gpus=0,
        dem_rim_resolution=None,
        analysis_id=f"member_{mid}",
        analysis_dir=str(tmp_path / "members" / f"member_{mid}"),
        is_experiment_member=True,
    ).model_copy(update=overrides)
    system = Config(
        SWMM_model=str(model),
        system_directory=str(tmp_path),
        target_dem_resolution=resolution,
        toggle_use_swmm_for_hydrology=True,
        swmm_outfalls_to_couple=[],
    )
    return SimpleNamespace(
        cfg_analysis=cfg,
        _system=SimpleNamespace(cfg_system=system),
        analysis_paths=SimpleNamespace(analysis_dir=Path(cfg.analysis_dir)),
        df_sims=[0, 1, 2],
        _retrieve_weather_indexer_using_integer_index=lambda i: {"event_id": str(i)},
    )


@pytest.mark.parametrize("rim", [None, "processed"])
def test_c17_example_has_153_runs_and_57_nonhead_pairs(tmp_path, capsys, rim):
    models = [_model(tmp_path, d) for d in (1, 2, 3)]
    members = {
        str(i): _member(tmp_path, str(i), model, resolution, mode, dem_rim_resolution=rim)
        for i, (model, resolution, mode) in enumerate(product(models, (1, 2, 3, 4), ("serial", "openmp", "mpi")))
    }
    table = build_class_table(members, next(iter(members.values())).cfg_analysis)
    assert len(table.pairs) == 108
    assert sum(p.status == "head" for p in table.pairs) == 51
    assert sum(p.status != "head" for p in table.pairs) == 57
    assert {
        key: sum(p.status == "head" and p.adapter_key == key for p in table.pairs) for key in table.adapter_keys
    } == {"triton": 12, "tritonswmm": 36, "swmm": 3}
    table.print_plan({mid: 3 for mid in members})
    assert "Total: 153 planned runs" in capsys.readouterr().out
    table.write(tmp_path)
    assert read_class_table(tmp_path) == table
    stamp = (tmp_path / "sensitivity_classes.json").stat().st_mtime_ns
    table.write(tmp_path)
    assert (tmp_path / "sensitivity_classes.json").stat().st_mtime_ns == stamp
    for mid, member in members.items():
        assert run_plan(member).adapter_keys == table.head_keys(mid)
    assert sum(len(run_plan(member)) for member in members.values()) == 153


def test_outfall_conversion_separates_the_surface_only_hydrology_role(tmp_path):
    model = _model(tmp_path, 1)
    a = _member(tmp_path, "first", model)
    b = _member(tmp_path, "second", model)
    b._system.cfg_system.swmm_outfalls_to_couple = ["O1"]
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert table.pair("second", "triton").status == "head"
    assert table.pair("second", "tritonswmm").status == "head"
    assert table.pair("second", "swmm").head == "first"


def test_generated_identity_is_the_only_class_comparison_exclusion(tmp_path):
    assert GENERATED_MEMBER_IDENTITY_FIELDS == {"analysis.analysis_id", "analysis.analysis_dir"}
    # Derived from the models: every live field but the two the table leaves out, plus the three layout-34 switches.
    from hhemt.config.analysis import analysis_config
    from hhemt.config.system import system_config

    live = {f"system.{k}" for k in system_config.model_fields} | {f"analysis.{k}" for k in analysis_config.model_fields}
    layout_34_switches = {"system.toggle_triton_model", "system.toggle_tritonswmm_model", "system.toggle_swmm_model"}
    unproduced = {"analysis.adapter_keys", "system.solver_license_acceptance"}
    assert set(FIELD_PRODUCTS) == (live - unproduced) | layout_34_switches
    model = _model(tmp_path, 1)
    a = _member(tmp_path, "first", model)
    b = _member(tmp_path, "second", model)
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert all(table.pair("second", key).head == "first" for key in table.adapter_keys)
    b._system.cfg_system.crs = "a different unmapped field"
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert all(table.pair("second", key).status == "head" for key in table.adapter_keys)


def test_swmm_threads_only_split_the_roles_that_use_them(tmp_path):
    model = _model(tmp_path, 1)
    a = _member(tmp_path, "first", model)
    b = _member(tmp_path, "second", model, swmm_threads=2)
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert table.pair("second", "triton").head == "first"
    assert table.pair("second", "tritonswmm").status == "head"
    assert table.pair("second", "swmm").status == "head"


def test_two_key_workflow_emits_only_heads_with_keyed_rules(synth_sensitivity_analysis_cached):
    analysis = synth_sensitivity_analysis_cached
    sensitivity = analysis.sensitivity
    analysis.cfg_analysis.adapter_keys = ["triton", "tritonswmm"]
    for member in sensitivity.members.values():
        member.cfg_analysis.adapter_keys = analysis.cfg_analysis.adapter_keys
    sensitivity.class_table = build_class_table(sensitivity.members, analysis.cfg_analysis)
    content = sensitivity._workflow_builder.generate_master_snakefile_content()
    for pair in sensitivity.class_table.pairs:
        member_rule = pair.member_id.replace(".", "_").replace("-", "_")
        prefix = f"rule simulation_{pair.adapter_key}_member_{member_rule}_evt_"
        assert (prefix in content) == (pair.status == "head")
    assert "Sensitivity analysis does not support multi-model" not in content
