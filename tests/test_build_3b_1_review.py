"""Reviewer instruments for chunk 3b.1 (the adapter-list cutover and layout 35).

Each test compares the cutover against the OTHER object it could have been compared with: the
base's behaviour for the same input, a second derivation of the same set, or the shape's own
sentence. Local-workstation-safe: YAML trees under ``tmp_path``, stand-in systems, no solver and no compile.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hhemt.adapters import registry
from hhemt.version_migration import runner
from hhemt.version_migration.constants import LAYOUT_VERSION
from tests.adapter_double import REGISTERED_DOUBLE_MODULE

SRC = Path(__file__).resolve().parent.parent / "src" / "hhemt"
FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "bundles" / "multi_sim"


# ---------------------------------------------------------------------------------------
# V0035
# ---------------------------------------------------------------------------------------


def _tree(root: Path, switches: dict[str, bool]) -> None:
    root.mkdir()
    (root / "_version.json").write_text(
        json.dumps(
            {
                "layout_version": 34,
                "toolkit_version": "0.3.0",
                "created_at": "2026-01-01T00:00:00+00:00",
                "migration_history": [],
            }
        )
    )
    (root / "cfg_analysis.yaml").write_text(yaml.safe_dump({"analysis_id": "rv"}))
    (root / "cfg_system.yaml").write_text(yaml.safe_dump(dict(switches)))


def test_the_migrated_list_is_in_registration_order_whatever_the_switch_order(tmp_path):
    """A non-contiguous selection (triton and swmm) keeps registration order in the written list."""
    root = tmp_path / "a"
    _tree(root, {"toggle_swmm_model": True, "toggle_tritonswmm_model": False, "toggle_triton_model": True})

    runner.run_migration(root, target=LAYOUT_VERSION, apply=True)

    assert yaml.safe_load((root / "cfg_analysis.yaml").read_text())["adapter_keys"] == ["triton", "swmm"]


def test_every_stored_member_analysis_copy_gets_the_list_and_every_switch_leaves(tmp_path):
    """The list is written into each stored analysis copy, and the switches leave the root and the targets."""
    root = tmp_path / "a"
    _tree(root, {"toggle_triton_model": True, "toggle_tritonswmm_model": False, "toggle_swmm_model": False})
    member = root / "members" / "m1"
    member.mkdir(parents=True)
    (member / "m1.yaml").write_text(yaml.safe_dump({"analysis_id": "m1"}))
    target = root / "_generated"
    target.mkdir()
    (target / "target_00.yaml").write_text(
        yaml.safe_dump({"toggle_triton_model": True, "toggle_tritonswmm_model": False, "toggle_swmm_model": False})
    )

    runner.run_migration(root, target=LAYOUT_VERSION, apply=True)

    assert yaml.safe_load((member / "m1.yaml").read_text())["adapter_keys"] == ["triton"]
    for path in (root / "cfg_system.yaml", target / "target_00.yaml"):
        assert not {k for k in yaml.safe_load(path.read_text()) if k.startswith("toggle_") and k.endswith("_model")}


def test_a_queued_sensitivity_token_is_renamed_to_the_keyed_spelling(tmp_path):
    """DR-11: the written token gains the key, ``simulation_{key}_member_{id}_evt-{event}``."""
    root = tmp_path / "a"
    _tree(root, {"toggle_triton_model": False, "toggle_tritonswmm_model": True, "toggle_swmm_model": False})
    queued = root / "_status" / "_queued"
    queued.mkdir(parents=True)
    (queued / "simulation_member_3_evt-7.json").write_text("{}")

    runner.run_migration(root, target=LAYOUT_VERSION, apply=True)

    assert sorted(p.name for p in queued.glob("*.json")) == ["simulation_tritonswmm_member_3_evt-7.json"]


# ---------------------------------------------------------------------------------------
# The bundle refusal
# ---------------------------------------------------------------------------------------


def _bundle_at(tmp_path: Path, layout: int) -> Path:
    bundle = tmp_path / f"bundle{layout}"
    shutil.copytree(FIXTURE_BUNDLE, bundle)
    path = bundle / "bundle_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["layout_version"] = layout
    path.write_text(json.dumps(manifest))
    return bundle


def test_a_layout_34_bundle_is_refused_naming_both_layouts(tmp_path):
    from hhemt.bundle import Bundle
    from hhemt.exceptions import BundleSchemaError

    with pytest.raises(BundleSchemaError) as raised:
        Bundle.from_directory(_bundle_at(tmp_path, 34))

    assert "layout 34" in str(raised.value) and "layout 35" in str(raised.value)


def test_the_refusal_floor_is_layout_35_and_does_not_move_with_the_current_layout(tmp_path, monkeypatch):
    """The shape refuses a layout BELOW 35; a layout-35 bundle carries the list and stays loadable at 36.

    The gate compares against ``LAYOUT_VERSION``, so the next layout bump would refuse every
    layout-35 bundle with a message that says it predates the list.
    """
    import hhemt.version_migration.constants as constants
    from hhemt.bundle import Bundle
    from hhemt.exceptions import BundleSchemaError

    monkeypatch.setattr(constants, "LAYOUT_VERSION", 36)
    try:
        Bundle.from_directory(_bundle_at(tmp_path, 35))
    except BundleSchemaError as exc:
        assert "layout" not in str(exc).lower(), f"a layout-35 bundle was refused on its layout at 36: {exc}"
    except Exception:  # noqa: BLE001 -- any later failure is not this gate's
        pass


# ---------------------------------------------------------------------------------------
# One derivation of the enabled keys
# ---------------------------------------------------------------------------------------


def test_the_derivations_of_the_enabled_keys_agree_on_one_order():
    """Five derivations became one: the listed keys must come out in one order from every reader."""
    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.config.analysis import system_adapter_keys
    from hhemt.scenario import TRITONSWMM_scenario

    listed = ["swmm", "triton"]
    cfg = SimpleNamespace(adapter_keys=listed)

    analysis = TRITONSWMM_analysis.__new__(TRITONSWMM_analysis)
    analysis.cfg_analysis = cfg
    scenario = TRITONSWMM_scenario.__new__(TRITONSWMM_scenario)
    scenario._analysis = SimpleNamespace(cfg_analysis=cfg)
    by_system = list(system_adapter_keys(SimpleNamespace(enabled_adapter_keys=tuple(listed))))

    readers = {
        "analysis._get_enabled_model_types": list(analysis._get_enabled_model_types()),
        "scenario.model_types_enabled": list(scenario.model_types_enabled),
        "system_adapter_keys": by_system,
    }
    assert len({tuple(order) for order in readers.values()}) == 1, f"the readers disagree on order: {readers}"


# ---------------------------------------------------------------------------------------
# The compute-config experiment's arms
# ---------------------------------------------------------------------------------------


def test_the_compute_config_experiment_still_has_exactly_its_two_arms():
    """Shape: the experiment's TWO arms become overlays of the list. A third arm is a new refusal gone."""
    from hhemt.synthetic_experiment import _MODEL_ARMS, model_arm_toggles

    assert sorted(_MODEL_ARMS) == ["triton", "tritonswmm"]
    with pytest.raises(KeyError):
        model_arm_toggles("swmm")


# ---------------------------------------------------------------------------------------
# G13: a model absent from the list leaves no path, no directory and no probe
# ---------------------------------------------------------------------------------------


def test_a_model_absent_from_the_list_has_no_path_and_declares_no_directory(tmp_path):
    from hhemt.scenario import build_scenario_paths

    system = SimpleNamespace(enabled_adapter_keys=("triton",))
    paths, directories = build_scenario_paths(
        sim_folder=tmp_path / "sim", out_type="nc", system=system, enabled_keys=("triton",)
    )

    assert paths.out_triton is not None
    assert paths.out_tritonswmm is None
    assert paths.sim_swmm_executable is None
    assert paths.swmm_full_out_file is None
    assert {d.name for d in directories if d.name.startswith("out_")} == {"out_triton"}, directories


def test_swmm_is_not_probed_when_the_list_omits_it(tmp_path):
    """``swmm_executable`` and the compile verdict abstain without touching the build directory."""

    class _Tripwire(type(tmp_path)):  # a path whose every join is a probe
        def __truediv__(self, other):
            raise AssertionError(f"the SWMM build directory was probed: {other}")

    from hhemt.system import TRITONSWMM_system

    recorded: list[bool] = []
    system = TRITONSWMM_system.__new__(TRITONSWMM_system)
    system.enabled_adapter_keys = ("tritonswmm",)
    system.sys_paths = SimpleNamespace(SWMM_build_dir=_Tripwire(tmp_path))
    system.log = SimpleNamespace(compilation_swmm_successful=object())
    system._sync_compilation_log_field = lambda field, success, derived_from_resolvable_input=True: recorded.append(
        derived_from_resolvable_input
    )

    assert system.swmm_executable is None
    assert system.compilation_swmm_successful is False
    assert recorded == [False], "an unlisted model's verdict was persisted as a measurement"


def test_an_unlisted_swmm_model_leaves_no_verdict_in_the_system_log_after_construction(tmp_path):
    """Base: with the SWMM switch off the build dir was None and the system log carried no verdict.

    Construction reads the compile properties before any analysis has handed the system its list,
    so an absent selection reads as 'enabled' and the property persists a measured False.
    """
    from hhemt.system import TRITONSWMM_system
    from tests.test_system_observer_construction import _system_yaml

    cfg_yaml = _system_yaml(tmp_path)
    cfg = yaml.safe_load(cfg_yaml.read_text())
    cfg["SWMM_software_directory"] = str(tmp_path / "swmm_software")
    cfg_yaml.write_text(yaml.safe_dump(cfg))

    system = TRITONSWMM_system(cfg_yaml)
    system.enabled_adapter_keys = ("tritonswmm",)  # what the analysis does next, without reading the verdict

    assert system.log.compilation_swmm_successful.get() is None


# ---------------------------------------------------------------------------------------
# Carried obligation (1): the keep validator tolerates any registered family
# ---------------------------------------------------------------------------------------


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_the_keep_validator_tolerates_a_registered_family_it_never_heard_of(monkeypatch):
    from hhemt.config.analysis import analysis_config  # noqa: F401 -- import order for the registry
    from hhemt.validation import ValidationResult, _validate_timeseries_keep

    monkeypatch.setenv(registry.TEST_ADAPTER_MODULES_ENV, REGISTERED_DOUBLE_MODULE)
    assert "double" in registry.keys()
    cfg_analysis = SimpleNamespace(
        adapter_keys=["double", "swmm"],
        timeseries_keep_swmm_node=["depth"],
        timeseries_keep_swmm_link=None,
        timeseries_keep_triton_gridded=None,
    )
    result = ValidationResult(context="preflight")

    _validate_timeseries_keep(SimpleNamespace(), cfg_analysis, result)  # must not raise

    assert result.is_valid, result.errors


# ---------------------------------------------------------------------------------------
# The retired census, carried to the new structure
# ---------------------------------------------------------------------------------------

_TRITON_BUILD_PROPERTIES = frozenset(
    {
        "compilation_successful",
        "compilation_cpu_successful",
        "compilation_gpu_successful",
        "compilation_triton_only_successful",
        "compilation_triton_only_cpu_successful",
        "compilation_triton_only_gpu_successful",
    }
)


def _enablement_constants(function: ast.AST) -> set[str]:
    """The keys a function asks the one enablement read about, by ``model_enabled``/``adapter_listed`` call."""
    asked: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if callee in {"model_enabled", "adapter_listed"}:
            asked |= {a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return asked


def _census() -> dict[str, set[str]]:
    population: dict[str, set[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC)
        if path.name == "system.py" or relative.parts[0] in {"config", "version_migration"}:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            asked = _enablement_constants(node)
            if attrs & _TRITON_BUILD_PROPERTIES and "tritonswmm" in asked:
                population[f"{relative.as_posix()}::{node.name}"] = asked
    return population


def test_no_function_gates_a_triton_build_on_the_coupled_listing_alone():
    """The deleted census's property, restated on the new read: a function that gates a TRITON build on
    ``tritonswmm`` also asks about ``swmm``, so it can tell a standalone-SWMM analysis from a TRITON-only one."""
    population = _census()
    assert population, "the census reached no function; a pass would measure nothing"
    alone = sorted(site for site, asked in population.items() if "swmm" not in asked)
    assert alone == [], f"functions that gate a TRITON build on the coupled listing without asking about swmm: {alone}"
