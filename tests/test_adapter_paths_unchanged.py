"""AC-2.1: every path under a scenario folder is spelled as at the base.

The base (hhemt `76e0fe3f`) spelled these paths in ``TRITONSWMM_scenario.__init__``, each
one gated on a model toggle. Chunk 1b.2 replaces the gates with the adapters' own per-scenario
declarations (DR-6), so this file pins the one thing that must not move: the spellings.

``BASE_PATHS`` is the base's literal spelling of every ``ScenarioPaths`` field, typed from the
pre-split constructor rather than derived from the new code -- a table computed from the
implementation could not fail. The builder is exercised directly, with no analysis, no
solver and no fixture, so the check runs on the local workstation in the AC-2.1 tier.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters import registry
from hhemt.paths import ScenarioPaths
from hhemt.scenario import build_scenario_paths

SIM = Path("/base/analysis/sims/0-event_id.0")
OUT_TYPE = "zarr"
SWMM_EXECUTABLE = Path("/base/system/SWMM_software/swmm_build/bin/runswmm")

#: Every ``ScenarioPaths`` field, spelled as the base spelled it.
BASE_PATHS: dict[str, Path] = {
    "sim_folder": SIM,
    "scenario_prep_log": SIM / "scenario_prep_log.json",
    "weather_timeseries": SIM / "sim_weather.nc",
    "dir_weather_datfiles": SIM / "dats",
    "swmm_hydro_inp": SIM / "swmm" / "hydro.inp",
    "swmm_hydraulics_inp": SIM / "swmm" / "hydraulics.inp",
    "swmm_hydraulics_rpt": SIM / "out_tritonswmm" / "swmm" / "hydraulics.rpt",
    "swmm_full_inp": SIM / "swmm" / "full.inp",
    "swmm_full_rpt_file": SIM / "out_swmm" / "full.rpt",
    "swmm_full_out_file": SIM / "out_swmm" / "full.out",
    "extbc_dir": SIM / "extbc",
    "extbc_loc": SIM / "extbc" / "loc.extbc",
    "hyg_timeseries": SIM / "strmflow" / "tseries.hyg",
    "hyg_locs": SIM / "strmflow" / "loc.txt",
    "triton_swmm_cfg": SIM / "TRITONSWMM.cfg",
    "triton_cfg": SIM / "TRITON.cfg",
    "logs_dir": SIM / "logs",
    "out_triton": SIM / "out_triton",
    "out_tritonswmm": SIM / "out_tritonswmm",
    "sim_tritonswmm_executable": SIM / "build" / "triton.exe",
    "sim_triton_executable": SIM / "build_triton" / "triton.exe",
    "sim_swmm_executable": SWMM_EXECUTABLE,
    "output_tritonswmm_performance_timeseries": SIM / "processed" / f"TRITONSWMM_perf_tseries.{OUT_TYPE}",
    "output_tritonswmm_performance_summary": SIM / "processed" / f"TRITONSWMM_perf_summary.{OUT_TYPE}",
    "output_tritonswmm_triton_timeseries": SIM / "processed" / f"TRITONSWMM_TRITON_tseries.{OUT_TYPE}",
    "output_tritonswmm_triton_summary": SIM / "processed" / f"TRITONSWMM_TRITON_summary.{OUT_TYPE}",
    "output_tritonswmm_link_time_series": SIM / "processed" / f"TRITONSWMM_SWMM_link_tseries.{OUT_TYPE}",
    "output_tritonswmm_link_summary": SIM / "processed" / f"TRITONSWMM_SWMM_link_summary.{OUT_TYPE}",
    "output_tritonswmm_node_time_series": SIM / "processed" / f"TRITONSWMM_SWMM_node_tseries.{OUT_TYPE}",
    "output_tritonswmm_node_summary": SIM / "processed" / f"TRITONSWMM_SWMM_node_summary.{OUT_TYPE}",
    "output_triton_only_performance_timeseries": SIM / "processed" / f"TRITON_only_perf_tseries.{OUT_TYPE}",
    "output_triton_only_performance_summary": SIM / "processed" / f"TRITON_only_perf_summary.{OUT_TYPE}",
    "output_triton_only_timeseries": SIM / "processed" / f"TRITON_only_tseries.{OUT_TYPE}",
    "output_triton_only_summary": SIM / "processed" / f"TRITON_only_summary.{OUT_TYPE}",
    "output_swmm_only_link_time_series": SIM / "processed" / f"SWMM_only_link_tseries.{OUT_TYPE}",
    "output_swmm_only_link_summary": SIM / "processed" / f"SWMM_only_link_summary.{OUT_TYPE}",
    "output_swmm_only_node_time_series": SIM / "processed" / f"SWMM_only_node_tseries.{OUT_TYPE}",
    "output_swmm_only_node_summary": SIM / "processed" / f"SWMM_only_node_summary.{OUT_TYPE}",
    "output_swmm_only_system_time_series": SIM / "processed" / f"SWMM_only_system_tseries.{OUT_TYPE}",
}

#: The twelve fields of the ``tritonloose`` model (DR-5), spelled as ``src/hhemt/paths.py`` declares them: each
#: defaults to ``None``. The base had no such model, and no listed adapter among the three keys this file builds
#: declares one, so every one stays ``None`` here; they are a separate table so that ``BASE_PATHS`` keeps
#: holding only what the base spelled. Seven belong to the ``tritonloose`` adapter and five to the core, which spells
#: them for any listed adapter that declares the flooding runoff source (DR-15; ``FLOODING_FIELDS`` below).
LOOSE_FIELDS: frozenset[str] = frozenset(
    {
        "out_tritonloose",
        "tritonloose_cfg",
        "sim_tritonloose_executable",
        "output_tritonloose_timeseries",
        "output_tritonloose_summary",
        "output_tritonloose_performance_timeseries",
        "output_tritonloose_performance_summary",
        "swmm_loose_inp",
        "swmm_loose_rpt_file",
        "swmm_loose_out_file",
        "hyg_loose_timeseries",
        "hyg_loose_locs",
    }
)

#: The two fields of the ``hecras2dpipe`` adapter (DR-7): its node and link summary stores, ``None`` unless that key is
#: listed, and none of the three keys this file builds is.
HECRAS2DPIPE_FIELDS: frozenset[str] = frozenset(
    {"output_hecras2dpipe_node_summary", "output_hecras2dpipe_link_summary"}
)

#: Every ``ScenarioPaths`` field as the builder spells it for the three base models: the base's spellings, and
#: ``None`` for each ``tritonloose`` and ``hecras2dpipe`` field.
EXPECTED_PATHS: dict[str, Path | None] = {
    **BASE_PATHS,
    **dict.fromkeys(LOOSE_FIELDS),
    **dict.fromkeys(HECRAS2DPIPE_FIELDS),
}

#: The fields ``scenario.py`` still spells itself: every path that is not a model's own.
NEUTRAL_FIELDS: frozenset[str] = frozenset(
    {
        "sim_folder",
        "scenario_prep_log",
        "weather_timeseries",
        "dir_weather_datfiles",
        "swmm_hydro_inp",
        "swmm_hydraulics_inp",
        "swmm_full_inp",
        "extbc_dir",
        "extbc_loc",
        "hyg_timeseries",
        "hyg_locs",
        "logs_dir",
    }
)

#: Model fields the base set whatever the switches said, so no switch combination may leave
#: them ``None`` (base ``scenario.py`` lines 1448 to 1450 and 1460).
BASE_UNGATED_MODEL_FIELDS: frozenset[str] = frozenset({"triton_swmm_cfg", "sim_tritonswmm_executable"})

THREE_KEYS = ("triton", "tritonswmm", "swmm")


class _SystemStub:
    """The system facts a per-scenario path reads: the model selection and the SWMM binary.

    The selection is the analysis's adapter list (ADR-4), which the real system carries as
    ``enabled_adapter_keys``. The boolean arguments are the test's truth triple and are translated
    here, so every case below keeps stating which models run in the one vocabulary it always used.
    """

    def __init__(self, *, triton: bool = True, tritonswmm: bool = True, swmm: bool = True) -> None:
        self.enabled_adapter_keys = tuple(
            key for key, on in (("triton", triton), ("tritonswmm", tritonswmm), ("swmm", swmm)) if on
        )
        self.swmm_executable = SWMM_EXECUTABLE


def _build(**switches):
    return build_scenario_paths(sim_folder=SIM, out_type=OUT_TYPE, system=_SystemStub(**switches))


def _field_owner() -> dict[str, str]:
    """The adapter that declares each model-specific field, read from the all-on declarations."""
    owner: dict[str, str] = {}
    for key in THREE_KEYS:
        declared = registry.scenario_paths(
            key,
            sim_folder=SIM,
            processed_output_folder=SIM / "processed",
            out_type=OUT_TYPE,
            system=_SystemStub(),
        )
        for field in declared.fields:
            owner[field] = key
    return owner


def _switches(**overrides: bool) -> dict[str, bool]:
    switches = {"triton": True, "tritonswmm": True, "swmm": True}
    switches.update(overrides)
    return switches


class _AnalysisStub:
    """The analysis surface ``TRITONSWMM_scenario.__init__`` reads, with no solver and no YAML."""

    def __init__(self, root: Path, **switches: bool) -> None:
        self._system = _SystemStub(**switches)
        self.backend = "cpu"
        # The scenario hands the analysis's list to build_scenario_paths (ADR-4), so the stub states
        # the SAME selection its system carries; a stub that stated none would spell no model path.
        self.cfg_analysis = SimpleNamespace(
            target_processed_output_type=OUT_TYPE,
            adapter_keys=list(self._system.enabled_adapter_keys),
        )
        self.analysis_paths = SimpleNamespace(
            simulation_directory=root / "sims",
            analysis_dir=root,
        )

    def _retrieve_weather_indexer_using_integer_index(self, event_iloc: int) -> dict:
        return {"year": 2020, "month": 1, "day": 1}


def test_the_table_covers_every_scenario_paths_field():
    """A field added to ScenarioPaths without a decision here must fail this file."""
    assert set(EXPECTED_PATHS) == {f.name for f in dataclasses.fields(ScenarioPaths)}


def test_every_scenario_path_is_spelled_as_at_the_base():
    paths, _directories = _build()
    assert paths.as_dict() == EXPECTED_PATHS


def test_the_builder_creates_the_three_adapter_output_directories():
    _paths, directories = _build()
    assert directories == (
        SIM / "out_triton",
        SIM / "out_tritonswmm",
        SIM / "out_swmm",
    )


@pytest.mark.parametrize(("triton_on", "tritonswmm_on", "swmm_on"), list(itertools.product([True, False], repeat=3)))
def test_a_switched_off_model_keeps_the_bases_none_field_for_field(triton_on, tritonswmm_on, swmm_on):
    """The developer's ruling on the review (gate 13): a disabled model's paths stay None.

    The base wrote ``None`` for a disabled model's cfg, executable, report and every
    ``output_*`` path, and readers treat ``None`` as "this model does not run". Each of the
    eight switch combinations must reproduce that, and create only the enabled models'
    ``out_*`` directories.

    Two model fields are the base's own exception: ``triton_swmm_cfg`` and
    ``sim_tritonswmm_executable`` were set whatever the switches said (base ``scenario.py``
    lines 1448 to 1450 and 1460), so they are set in every combination -- which is also what
    ``ScenarioPaths.triton_swmm_cfg``'s non-optional ``Path`` requires.
    """
    system = _SystemStub(triton=triton_on, tritonswmm=tritonswmm_on, swmm=swmm_on)
    paths, directories = build_scenario_paths(sim_folder=SIM, out_type=OUT_TYPE, system=system)
    enabled = {"triton": triton_on, "tritonswmm": tritonswmm_on, "swmm": swmm_on}
    owner = _field_owner()

    assert directories == tuple(SIM / f"out_{key}" for key in THREE_KEYS if enabled[key])
    for field, base_path in BASE_PATHS.items():
        if field in NEUTRAL_FIELDS or field in BASE_UNGATED_MODEL_FIELDS or enabled[owner[field]]:
            assert getattr(paths, field) == base_path, field
        else:
            assert getattr(paths, field) is None, field


def test_the_enabled_keys_override_suppresses_the_switch_lookup():
    """Chunk 3b.1 hands in the analysis's adapter list; the system switches are then not read."""
    paths, directories = build_scenario_paths(
        sim_folder=SIM, out_type=OUT_TYPE, system=_SystemStub(), enabled_keys=("tritonswmm",)
    )
    assert directories == (SIM / "out_tritonswmm",)
    assert paths.triton_cfg is None
    assert paths.swmm_full_out_file is None
    assert paths.triton_swmm_cfg == BASE_PATHS["triton_swmm_cfg"]


#: The three assertions the review cited from `tests/test_multi_model_integration.py`: a
#: single-model scenario leaves the other models' paths None (lines 79 and 133 to 135). That
#: file builds a synthetic system and compiles, so it belongs to the Rivanna gate; these cases
#: reproduce the same fields through a real `TRITONSWMM_scenario` with a stub analysis and no
#: solver.
@pytest.mark.parametrize(
    ("switches", "none_fields", "enabled_field"),
    [
        ({"swmm": False}, ("sim_swmm_executable",), "triton_cfg"),
        ({"triton": False}, ("triton_cfg", "out_triton", "sim_triton_executable"), "swmm_full_out_file"),
    ],
)
def test_a_single_model_scenario_leaves_the_other_models_paths_none(tmp_path, switches, none_fields, enabled_field):
    from hhemt.scenario import TRITONSWMM_scenario

    scenario = TRITONSWMM_scenario(event_iloc=0, analysis=_AnalysisStub(tmp_path, **_switches(**switches)))
    for field in none_fields:
        assert getattr(scenario.scen_paths, field) is None, field
    # The enabled model's own paths are still spelled, so the None is the switch and not a bug.
    assert getattr(scenario.scen_paths, enabled_field) is not None


@pytest.mark.parametrize("key", THREE_KEYS)
def test_each_adapter_declares_only_its_own_fields_and_they_match_the_base(key):
    declared = registry.scenario_paths(
        key,
        sim_folder=SIM,
        processed_output_folder=SIM / "processed",
        out_type=OUT_TYPE,
        system=_SystemStub(),
    )
    assert declared.fields
    assert not set(declared.fields) & NEUTRAL_FIELDS, f"{key} declares a neutral field"
    for field, path in declared.fields.items():
        assert path == BASE_PATHS[field], f"{key} spells {field} differently from the base"


def test_the_three_adapters_together_declare_every_model_specific_field():
    """No model-specific field may lose its declaration in the split (DR-6)."""
    declared: set[str] = set()
    for key in THREE_KEYS:
        declared |= set(
            registry.scenario_paths(
                key,
                sim_folder=SIM,
                processed_output_folder=SIM / "processed",
                out_type=OUT_TYPE,
                system=_SystemStub(),
            ).fields
        )
    assert declared == set(BASE_PATHS) - NEUTRAL_FIELDS


def test_two_adapters_declaring_one_field_is_refused(monkeypatch):
    """One ScenarioPaths field has one adapter; a second claim raises instead of overwriting."""
    original = registry.scenario_paths

    def _clashing(key, **context):
        declared = original(key, **context)
        return dataclasses.replace(declared, fields={**declared.fields, "out_triton": Path("/elsewhere/out_triton")})

    monkeypatch.setattr(registry, "scenario_paths", _clashing)
    with pytest.raises(ValueError, match="one ScenarioPaths field has one adapter"):
        _build()


def test_an_unknown_field_name_is_refused(monkeypatch):
    """A declaration naming a field ScenarioPaths does not carry is a defect, not a typo to ignore."""
    original = registry.scenario_paths

    def _unknown(key, **context):
        declared = original(key, **context)
        if key != "triton":
            return declared
        return dataclasses.replace(declared, fields={**declared.fields, "out_nosuchmodel": SIM / "out_nosuchmodel"})

    monkeypatch.setattr(registry, "scenario_paths", _unknown)
    with pytest.raises(ValueError, match="ScenarioPaths does not carry"):
        _build()


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_a_test_double_that_declares_no_paths_changes_nothing():
    """The seam's double, once registered, declares no paths, so the spellings hold."""
    from tests.adapter_double import double_adapter

    assert double_adapter.DOUBLE_KEY in registry.keys()
    paths, directories = _build()
    assert paths.as_dict() == EXPECTED_PATHS
    assert directories == (SIM / "out_triton", SIM / "out_tritonswmm", SIM / "out_swmm")


def test_the_path_builder_reads_no_model_toggle():
    """DR-6: ``scenario.py`` reads no toggle where it reads 37 today; the path builder is the proof."""
    tree = ast.parse(inspect.getsource(build_scenario_paths))
    toggle_reads = [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr.startswith("toggle_") and node.attr.endswith("_model")
    ]
    assert toggle_reads == []


#: The flooding runoff source's five paths, which the core spells when a listed adapter declares that source.
FLOODING_FIELDS = (
    "swmm_loose_inp",
    "swmm_loose_rpt_file",
    "swmm_loose_out_file",
    "hyg_loose_timeseries",
    "hyg_loose_locs",
)


def _flooding_build(*keys: str):
    system = _SystemStub()
    system.enabled_adapter_keys = keys
    return build_scenario_paths(sim_folder=SIM, out_type=OUT_TYPE, system=system)


@pytest.mark.parametrize("keys", [("tritonloose",), ("hecras2dloose",), ("tritonloose", "hecras2dloose")])
def test_a_listed_flooding_adapter_gets_the_five_flooding_paths_once(keys):
    """DR-15: the core spells the flooding source's paths whichever loose adapter is listed, alone or together."""
    paths, directories = _flooding_build(*keys)
    assert paths.swmm_loose_inp == SIM / "swmm_loose" / "loose.inp"
    assert paths.swmm_loose_rpt_file == SIM / "swmm_loose" / "loose.rpt"
    assert paths.swmm_loose_out_file == SIM / "swmm_loose" / "loose.out"
    assert paths.hyg_loose_timeseries == SIM / "strmflow_loose" / "tseries.hyg"
    assert paths.hyg_loose_locs == SIM / "strmflow_loose" / "loc.txt"
    assert directories.count(SIM / "swmm_loose") == 1


@pytest.mark.parametrize("keys", [("triton",), ("hecras2d",), ("triton", "tritonswmm", "swmm", "hecras2d")])
def test_no_flooding_paths_without_a_listed_flooding_adapter(keys):
    """The five paths stay None, and the swmm_loose directory is not made, unless an adapter reads the source."""
    paths, directories = _flooding_build(*keys)
    for name in FLOODING_FIELDS:
        assert getattr(paths, name) is None, name
    assert SIM / "swmm_loose" not in directories


def test_a_second_owner_of_a_flooding_path_is_refused(monkeypatch):
    """One ScenarioPaths field has one owner: an adapter that declares a core-spelled flooding path is refused."""
    original = registry.scenario_paths

    def _claiming(key, **context):
        declared = original(key, **context)
        if key != "tritonloose":
            return declared
        return dataclasses.replace(declared, fields={**declared.fields, "swmm_loose_inp": Path("/elsewhere/loose.inp")})

    monkeypatch.setattr(registry, "scenario_paths", _claiming)
    with pytest.raises(ValueError, match="one ScenarioPaths field has one owner"):
        _flooding_build("tritonloose")
