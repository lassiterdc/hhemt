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

from hhemt.run_plan import run_plan
from hhemt.sensitivity_classes import (
    FIELD_PRODUCTS,
    GENERATED_MEMBER_IDENTITY_FIELDS,
    build_class_table,
    read_class_table,
)


class Config(BaseModel):
    model_config = ConfigDict(extra="allow")


def _model(tmp_path, diameter, links=1):
    path = tmp_path / f"network_{diameter}_{links}.inp"
    conduits = "\n".join(f"C{i} J1 O1 10 0.01 0 0 0 0" for i in range(1, links + 1))
    xsections = "\n".join(f"C{i} CIRCULAR {diameter} 0 0 0 1" for i in range(1, links + 1))
    path.write_text(f"""[OPTIONS]
FLOW_UNITS CMS
FLOW_ROUTING DYNWAVE
[JUNCTIONS]
J1 0 2 0 0 0
[OUTFALLS]
O1 0 FREE NO
[CONDUITS]
{conduits}
[XSECTIONS]
{xsections}
[COORDINATES]
J1 0 0
O1 10 0
""")
    return path


def _member(tmp_path, mid, model, resolution=1, mode="serial", **overrides):
    cfg = Config(
        adapter_keys=["triton", "tritonswmm", "swmm"],
        run_mode=mode,
        swmm_threads=1,
        swmm_standalone_threads=None,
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
def test_c17_example_plans_the_standalone_swmm_member_under_every_run_mode(tmp_path, capsys, rim):
    models = [_model(tmp_path, d) for d in (1, 2, 3)]
    members = {
        str(i): _member(tmp_path, str(i), model, resolution, mode, dem_rim_resolution=rim)
        for i, (model, resolution, mode) in enumerate(product(models, (1, 2, 3, 4), ("serial", "openmp", "mpi")))
    }
    table = build_class_table(members, next(iter(members.values())).cfg_analysis)
    n_networks, n_resolutions, modes, n_events = 3, 4, ("serial", "openmp", "mpi"), 3
    assert len(table.pairs) == len(members) * 3
    # triton splits by resolution and launch config; tritonswmm also by network; the standalone swmm (serial-only, so
    # planned under every run mode) by network and launch config, and not by surface resolution.
    expected_heads = {
        "triton": n_resolutions * len(modes),
        "tritonswmm": n_networks * n_resolutions * len(modes),
        "swmm": n_networks * len(modes),
    }
    assert {
        key: sum(p.status == "head" and p.adapter_key == key for p in table.pairs) for key in table.adapter_keys
    } == expected_heads
    assert sum(p.status == "head" for p in table.pairs) == sum(expected_heads.values())
    assert sum(p.status == "skipped" for p in table.pairs) == 0
    table.print_plan({mid: n_events for mid in members})
    assert f"Total: {sum(expected_heads.values()) * n_events} planned runs" in capsys.readouterr().out
    table.write(tmp_path)
    assert read_class_table(tmp_path) == table
    stamp = (tmp_path / "sensitivity_classes.json").stat().st_mtime_ns
    table.write(tmp_path)
    assert (tmp_path / "sensitivity_classes.json").stat().st_mtime_ns == stamp
    for mid, member in members.items():
        assert run_plan(member).adapter_keys == table.head_keys(mid)
    assert sum(len(run_plan(member)) for member in members.values()) == sum(expected_heads.values()) * n_events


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
    # The four fields of the runoff-source and seam work are read by no product of ``_PRODUCT_FIELDS`` (the code leaves
    # them out of ``FIELD_PRODUCTS``), so they are unproduced as ``adapter_keys`` and ``solver_license_acceptance`` are.
    unproduced = {
        "analysis.adapter_keys",
        "analysis.runoff_source",
        "system.solver_license_acceptance",
        "system.rain_on_grid_outside_rate_mm_per_hr",
        "system.solver_images",
        "system.supplementary_inputs",
    }
    assert set(FIELD_PRODUCTS) == (live - unproduced) | layout_34_switches
    model = _model(tmp_path, 1)
    a = _member(tmp_path, "first", model)
    b = _member(tmp_path, "second", model)
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert all(table.pair("second", key).head == "first" for key in table.adapter_keys)
    b._system.cfg_system.crs = "a different unmapped field"
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert all(table.pair("second", key).status == "head" for key in table.adapter_keys)


def test_swmm_threads_only_split_the_coupled_role(tmp_path):
    """``swmm_threads`` is the coupled SWMM's count: it splits tritonswmm and leaves the standalone swmm shared."""
    model = _model(tmp_path, 1, links=8)
    a = _member(tmp_path, "first", model)
    b = _member(tmp_path, "second", model, swmm_threads=2)
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert table.pair("second", "triton").head == "first"
    assert table.pair("second", "tritonswmm").status == "head"
    assert table.pair("second", "swmm").head == "first"


def test_swmm_standalone_threads_only_split_the_standalone_role_when_the_effective_count_differs(tmp_path):
    model = _model(tmp_path, 1, links=8)
    inherits = _member(tmp_path, "inherits", model, mode="openmp")  # the standalone SWMM takes the 2 OpenMP threads
    same = _member(tmp_path, "same", model, mode="openmp", swmm_standalone_threads=2)
    pinned = _member(tmp_path, "pinned", model, mode="openmp", swmm_standalone_threads=1)
    table = build_class_table({"inherits": inherits, "same": same, "pinned": pinned}, inherits.cfg_analysis)
    assert table.pair("same", "swmm").head == "inherits"  # an explicit count equal to the inherited one writes one text
    assert table.pair("pinned", "swmm").status == "head"
    for key in ("triton", "tritonswmm"):
        assert table.pair("pinned", key).head == "inherits"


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


_FOUR = ["triton", "tritonswmm", "swmm", "tritonloose"]


def _role(member, role):
    from hhemt.swmm_utils import swmm_role_text

    return swmm_role_text(member._system.cfg_system, role, member.cfg_analysis, externalize=False)


def _loose(tmp_path, model_a, model_b, **overrides):
    a = _member(tmp_path, "first", model_a, adapter_keys=_FOUR, **overrides)
    b = _member(tmp_path, "second", model_b, adapter_keys=_FOUR, **overrides)
    return a, b


def test_tritonloose_class_follows_the_full_role_not_the_hydrology_role(tmp_path):
    model = _model(tmp_path, 1, links=8)
    # outfall conversion alone: the hydrology role differs, the full role never converts
    a, b = _loose(tmp_path, model, model)
    b._system.cfg_system.swmm_outfalls_to_couple = ["O1"]
    assert _role(a, "hydrology") != _role(b, "hydrology") and _role(a, "full") == _role(
        b, "full"
    )  # control: the old input
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert table.pair("second", "tritonloose").head == "first"
    assert table.pair("second", "triton").status == "head"
    # an XSECTIONS-only difference: the hydrology role agrees, the full role differs;
    # the toggle does not gate the loose model
    for toggle in (True, False):
        a, b = _loose(tmp_path, _model(tmp_path, 1), _model(tmp_path, 2))
        for m in (a, b):
            m._system.cfg_system.toggle_use_swmm_for_hydrology = toggle
        assert _role(a, "hydrology") == _role(b, "hydrology") and _role(a, "full") != _role(b, "full")  # control
        table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
        assert table.pair("second", "tritonloose").status == "head"
        assert table.pair("second", "swmm").status == "head"
    # a pinned versus an inherited standalone thread count changes only the full role's THREADS line
    a, b = _loose(tmp_path, model, model, run_mode="openmp", n_omp_threads=2)
    a.cfg_analysis = a.cfg_analysis.model_copy(update={"swmm_standalone_threads": 1})
    assert _role(a, "hydrology") == _role(b, "hydrology")
    table = build_class_table({"first": a, "second": b}, a.cfg_analysis)
    assert table.pair("second", "tritonloose").status == "head"
