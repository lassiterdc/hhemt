"""Reviewer cases for member system configs in a bundle: a sweep that passes the producer's preflight passes there.

SOLVER-FREE: the real ``emit_bundle``, the real reconstitution and the real preflight check over a temporary tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hhemt.bundle._emit import reconstitute_runnable_analysis_config, reconstitute_runnable_config
from hhemt.config.loaders import load_analysis_config, load_system_config
from hhemt.validation import ValidationResult, _validate_per_member_system_configs
from tests.test_bundle_member_configs import _unpack
from tests.test_publish_deposit_paths import _put, _world


def _errors(cfg_system, cfg_analysis) -> list[str]:
    result = ValidationResult()
    _validate_per_member_system_configs(cfg_system, cfg_analysis, result)
    return [issue.message for issue in result.errors]


@pytest.mark.contract("bundle-member-configs")
@pytest.mark.parametrize(
    "cells",
    [
        pytest.param(["members_in/shared.yaml", "members_in/shared.yaml"], id="two-members-one-file"),
        pytest.param(["", "members_in/shared.yaml"], id="master-row-and-yaml-row"),
    ],
)
def test_a_sweep_that_passes_preflight_at_the_producer_passes_it_in_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cells: list[str]
) -> None:
    ad, out = tmp_path / "w" / "analysis", tmp_path / "w" / "outside"
    world = _world(
        tmp_path,
        analysis_over={"toggle_sensitivity_analysis": True, "sensitivity_analysis": str(ad / "sweep.csv")},
        system_over={"SWMM_model": str(_put(out / "model.inp", "[TITLE]\nmain\n"))},
    )
    master = world.analysis._system.cfg_system
    shared = _put(ad / "members_in" / "shared.yaml", yaml.safe_dump(json.loads(master.model_dump_json())))
    sheet = ad / "sweep.csv"
    producer_cells = [str(shared) if cell else "" for cell in cells]
    pd.DataFrame({"member_id": ["a", "b"], "system_config_yaml": producer_cells}).to_csv(sheet, index=False)
    assert _errors(master, world.analysis.cfg_analysis) == []

    _archive, root = _unpack(world, tmp_path)
    monkeypatch.chdir(tmp_path)
    system = load_system_config(reconstitute_runnable_config(root, software_dir=tmp_path / "software"))
    analysis = load_analysis_config(reconstitute_runnable_analysis_config(root))
    assert _errors(system, analysis) == []
