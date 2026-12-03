"""AC-4.1: layout 35 moves the model selection into the analysis's adapter list.

Four obligations, one per test:

* a layout-34 directory whose only true switch is ``toggle_tritonswmm_model`` migrates to layout
  35 carrying ``adapter_keys: [tritonswmm]``, and the three switches are gone from every stored
  system config;
* two systems that disagree about the selection are refused by the migration, naming the files;
* the analysis model REQUIRES the list, so a pre-35 ``cfg_analysis.yaml`` is unloadable rather than
  silently defaulted;
* a bundle is not migrated: loading one written at a layout below 35 is refused, naming both
  layouts (DR-11).

No solver, no compilation and no simulation: every fixture here is a few YAML files in ``tmp_path``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hhemt.bundle import ADAPTER_LIST_LAYOUT_FLOOR, Bundle
from hhemt.config.analysis import analysis_config
from hhemt.exceptions import BundleSchemaError
from hhemt.version_migration import runner
from hhemt.version_migration.constants import LAYOUT_VERSION

FIXTURE_BUNDLE = Path(__file__).parent / "fixtures" / "bundles" / "multi_sim"

#: The three retired switches, in the order the migration states the list.
_SWITCHES = ("toggle_triton_model", "toggle_tritonswmm_model", "toggle_swmm_model")


def _stamp(root: Path, layout: int) -> None:
    """Stamp a tree at a layout, which is how the ladder resolves its starting rung."""
    (root / "_version.json").write_text(
        json.dumps(
            {
                "layout_version": layout,
                "toolkit_version": "0.3.0",
                "created_at": "2026-01-01T00:00:00+00:00",
                "migration_history": [],
            }
        )
    )


def _system_config(root: Path, name: str, selection: dict[str, bool]) -> Path:
    """Write a system config holding the three switches and nothing else it needs to state."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(selection)))
    return path


def _analysis_config(root: Path) -> Path:
    path = root / "cfg_analysis.yaml"
    path.write_text(yaml.safe_dump({"analysis_id": "ac41"}))
    return path


def _run(root: Path) -> None:
    runner.run_migration(root, target=LAYOUT_VERSION, apply=True)


def test_layout_34_with_only_the_coupled_switch_migrates_to_the_list(tmp_path: Path) -> None:
    root = tmp_path / "analysis"
    root.mkdir()
    _stamp(root, 34)
    _analysis_config(root)
    _system_config(
        root,
        "cfg_system.yaml",
        {"toggle_triton_model": False, "toggle_tritonswmm_model": True, "toggle_swmm_model": False},
    )

    _run(root)

    analysis = yaml.safe_load((root / "cfg_analysis.yaml").read_text())
    assert analysis["adapter_keys"] == ["tritonswmm"]
    assert yaml.safe_load((root / "_version.json").read_text())["layout_version"] == LAYOUT_VERSION

    system = yaml.safe_load((root / "cfg_system.yaml").read_text())
    for switch in _SWITCHES:
        assert switch not in system


def test_a_generated_target_that_disagrees_is_refused_naming_both_files(tmp_path: Path) -> None:
    root = tmp_path / "analysis"
    root.mkdir()
    _stamp(root, 34)
    _analysis_config(root)
    _system_config(
        root,
        "cfg_system.yaml",
        {"toggle_triton_model": False, "toggle_tritonswmm_model": True, "toggle_swmm_model": False},
    )
    _system_config(
        root,
        "_generated/target_00.yaml",
        {"toggle_triton_model": True, "toggle_tritonswmm_model": False, "toggle_swmm_model": False},
    )

    from hhemt.version_migration.exceptions import MigrationConflictError

    with pytest.raises(MigrationConflictError) as excinfo:
        _run(root)

    message = str(excinfo.value)
    assert "cfg_system.yaml" in message
    assert "target_00.yaml" in message
    assert "disagree" in message


def test_the_analysis_model_requires_the_list() -> None:
    assert analysis_config.model_fields["adapter_keys"].is_required()
    with pytest.raises(ValidationError) as excinfo:
        analysis_config.model_validate({"analysis_id": "pre35"})
    assert "adapter_keys" in str(excinfo.value)


def test_a_bundle_written_below_layout_35_is_refused_naming_both_layouts(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    shutil.copytree(FIXTURE_BUNDLE, bundle)
    manifest_path = bundle / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layout_version"] = 5
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(BundleSchemaError) as excinfo:
        Bundle.from_directory(bundle)

    message = str(excinfo.value)
    assert "layout 5" in message
    assert f"layout {ADAPTER_LIST_LAYOUT_FLOOR}" in message
