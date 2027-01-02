"""A bundle carries a sweep whose members are named by ``system_config_yaml``, with every file their configs name.

SOLVER-FREE: the real ``emit_bundle`` over real config models and a temporary tree. The walk over the config models
fails on a Path leaf that has neither a bundle path policy nor a stated reason.
"""

from __future__ import annotations

import json
import types
import typing
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

from hhemt.bundle._path_policy import (
    _EXCLUDABLE_CATALOG,
    _PATH_FIELD_POLICY,
    _PATH_LEAF_REASONS,
    _SELF_CONTAINED_POLICIES,
    enumerate_path_fields,
    get_path_field,
    put_path_field,
)
from hhemt.bundle._sheet import load_member_system_config, read_sensitivity_sheet
from hhemt.config.analysis import analysis_config
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError
from tests.fixtures.surface_stanza import surface_stanza
from tests.test_publish_deposit_paths import _put, _run_emit, _world, _zip_bytes, _zip_names

# --- the walk over every Path leaf ---------------------------------------------------------------------------------


def _leaves(annotation, name: str) -> set[str]:
    """The dotted names of the Path leaves under ``annotation``, in ``_NESTED_PATH_FIELDS`` spelling."""
    if annotation is Path:
        return {name}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {
            leaf
            for key, field in annotation.model_fields.items()
            for leaf in _leaves(field.annotation, f"{name}.{key}")
        }
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Annotated:
        return _leaves(args[0], name)
    if origin in (typing.Union, types.UnionType):
        return {leaf for arg in args for leaf in _leaves(arg, name)}
    if origin is list:
        # A ``list[Path]`` field is named by itself; a list of models fans out.
        inner = _leaves(args[0], name)
        return inner if inner == {name} else {leaf.replace(name, f"{name}[*]", 1) for leaf in inner}
    if origin is dict:
        return _leaves(args[1], f"{name}.{{*}}")
    return set()


def model_leaves(model: type[BaseModel]) -> set[str]:
    return {leaf for name, field in model.model_fields.items() for leaf in _leaves(field.annotation, name)}


@pytest.mark.contract("bundle-member-configs")
@pytest.mark.parametrize("model", [system_config, analysis_config])
def test_every_path_leaf_has_a_policy_or_a_stated_reason(model) -> None:
    unaccounted = sorted(model_leaves(model) - set(_PATH_FIELD_POLICY) - set(_PATH_LEAF_REASONS))
    assert unaccounted == []


def test_the_walk_sees_the_nested_leaves_and_every_policy_name_is_enumerated() -> None:
    leaves = model_leaves(system_config) | model_leaves(analysis_config)
    assert {
        "surface_preparation.storage.fill_layer",
        "supplementary_inputs.{*}.{*}.{*}",
        "solver_images.{*}.{*}.engine_dir",
    } <= leaves
    assert set(_PATH_FIELD_POLICY) <= set(enumerate_path_fields(system_config)) | set(
        enumerate_path_fields(analysis_config)
    )
    carried = {n for n, p in _PATH_FIELD_POLICY.items() if p in _SELF_CONTAINED_POLICIES}
    assert carried == set(_EXCLUDABLE_CATALOG)


def test_the_supplementary_leaves_are_read_and_written_in_one_order() -> None:
    name = "supplementary_inputs.{*}.{*}.{*}"
    data = {"supplementary_inputs": {"a": {"x": {"n": "1", "c": "2"}}, "b": {"y": {"n": "3"}}}}
    original = json.loads(json.dumps(data))
    assert get_path_field(data, name) == ["1", "2", "3"]
    out = dict(data)
    put_path_field(out, name, ["4", "5", "6"])
    assert out["supplementary_inputs"] == {"a": {"x": {"n": "4", "c": "5"}}, "b": {"y": {"n": "6"}}}
    assert data == original


# --- the bundle ----------------------------------------------------------------------------------------------------


def _member_sweep(tmp_path: Path, *, suffix: str = "csv") -> tuple:
    base = tmp_path / "w"
    ad, out = base / "analysis", base / "outside"
    fill = _put(out / "fill.geojson", "fill layer")
    main_pipes = _put(out / "main" / "nodes.csv", "main pipes")
    storage = {"fill_layer": str(fill), "node_attribute": "node", "fill_elevation_attribute": "elev"}
    world = _world(
        tmp_path,
        analysis_over={"toggle_sensitivity_analysis": True, "sensitivity_analysis": str(ad / f"sweep.{suffix}")},
        system_over={
            "surface_preparation": {**surface_stanza(str(_put(out / "dem.tif", "dem"))), "storage": storage},
            "SWMM_model": str(_put(out / "main" / "model.inp", "[TITLE]\nmain\n")),
            "supplementary_inputs": {"hecras2dpipe": {"pipe": {"node": str(main_pipes)}}},
        },
    )
    base_config = world.analysis._system.cfg_system.model_dump(mode="json")
    yamls = {}
    for member, where in (("007", "abs"), ("b", "rel")):
        data = json.loads(json.dumps(base_config))
        data["SWMM_model"] = str(_put(out / member / "model.inp", f"[TITLE]\nmember {member}\n"))
        data["supplementary_inputs"] = {
            "hecras2dpipe": {"pipe": {"node": str(_put(out / member / "nodes.csv", f"pipes {member}"))}}
        }
        if member == "b":
            data["system_directory"] = str(base / "system_b")
        path = _put(ad / "members_in" / f"{member}.yaml", yaml.safe_dump(data))
        yamls[member] = str(path) if where == "abs" else f"members_in/{member}.yaml"
    rows = pd.DataFrame({"member_id": list(yamls), "system_config_yaml": list(yamls.values())})
    sheet = ad / f"sweep.{suffix}"
    rows.to_csv(sheet, index=False) if suffix == "csv" else rows.to_excel(sheet, index=False)
    return world, sheet


def _unpack(world, tmp_path: Path) -> tuple[Path, Path]:
    archive = _run_emit(world)
    root = tmp_path / "elsewhere" / "unpacked"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
    return archive, root


@pytest.mark.contract("bundle-member-configs")
@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_member_configs_carry_every_input_and_load_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    world, _sheet = _member_sweep(tmp_path, suffix=suffix)
    archive, root = _unpack(world, tmp_path)
    monkeypatch.chdir(tmp_path)
    names = _zip_names(archive)
    assert {"member_configs/007.yaml", "member_configs/b.yaml"} <= set(names)
    producer = str(world.base)
    # An xlsx member of the zip is itself compressed, so its cells are checked through the read below.
    for name in names:
        assert producer.encode() not in (_zip_bytes(archive, name) or b""), name

    df = read_sensitivity_sheet(root / f"sweep.{suffix}")
    loaded = {
        Path(cell).stem: load_member_system_config(cell, primary=world.analysis._system.cfg_system)
        for cell in df["system_config_yaml"]
    }
    assert set(loaded) == {"007", "b"}
    for member, cfg in loaded.items():
        assert Path(cfg.SWMM_model).read_text() == f"[TITLE]\nmember {member}\n"
        assert Path(cfg.supplementary_inputs["hecras2dpipe"]["pipe"]["node"]).read_text() == f"pipes {member}"
        assert Path(cfg.surface_preparation.storage.fill_layer).read_text() == "fill layer"
        # 007 shares the main system directory and keeps sharing it; b names its own.
        assert cfg.system_directory == (root.resolve() if member == "007" else root.resolve() / "member_systems" / "b")
        assert Path(cfg.SWMM_model).is_relative_to(root.resolve())

    # The main configuration carries its own pipe CSV and fill layer under the same policy.
    main = yaml.safe_load((root / "cfg_system.yaml").read_text())
    assert (root / main["surface_preparation"]["storage"]["fill_layer"]).read_text() == "fill layer"
    assert (root / main["supplementary_inputs"]["hecras2dpipe"]["pipe"]["node"]).read_text() == "main pipes"


def test_the_ingest_gate_names_a_member_input_that_is_gone(tmp_path: Path) -> None:
    from hhemt.bundle._emit import reconstitute_runnable_analysis_config, reconstitute_runnable_config
    from hhemt.exceptions import ProcessingError
    from hhemt.experiments import TRITON_SWMM_experiment

    world, _sheet = _member_sweep(tmp_path)
    _archive, root = _unpack(world, tmp_path)
    system = reconstitute_runnable_config(root, software_dir=tmp_path / "software")
    analysis = reconstitute_runnable_analysis_config(root)
    TRITON_SWMM_experiment._assert_declared_inputs_exist(system, analysis)
    member = yaml.safe_load((root / "member_configs" / "b.yaml").read_text())
    (root / member["supplementary_inputs"]["hecras2dpipe"]["pipe"]["node"]).unlink()
    with pytest.raises(ProcessingError) as raised:
        TRITON_SWMM_experiment._assert_declared_inputs_exist(system, analysis)
    assert "(member b)" in str(raised.value)


def test_a_member_config_that_does_not_exist_or_names_a_missing_file_refuses_the_emit(tmp_path: Path) -> None:
    world, sheet = _member_sweep(tmp_path)
    rows = pd.read_csv(sheet, dtype=str)
    rows.assign(system_config_yaml=["nowhere.yaml", rows.system_config_yaml[1]]).to_csv(sheet, index=False)
    with pytest.raises(ConfigurationError) as raised:
        _run_emit(world)
    assert raised.value.field == "sensitivity_analysis.system_config_yaml"
    rows.to_csv(sheet, index=False)
    Path(world.out / "007" / "nodes.csv").unlink()
    with pytest.raises(ConfigurationError) as raised:
        _run_emit(world)
    assert "member 007" in str(raised.value)


def test_a_bundle_without_these_inputs_lists_neither_name_in_its_manifest(tmp_path: Path) -> None:
    archive = _run_emit(_world(tmp_path))
    manifest = json.loads(_zip_bytes(archive, "bundle_manifest.json"))
    listed = {n for names in manifest["bundle_root_invariants"]["cfg_system"].values() for n in names}
    assert not listed & {"surface_preparation.storage.fill_layer", "supplementary_inputs.{*}.{*}.{*}"}
    assert not [n for n in _zip_names(archive) if n.startswith("member_configs/")]
