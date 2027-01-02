"""DR-7 review: the configured sets reach each adapter's event files, and the read-back reads HEC-RAS's own HDF."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import registry
from tests.test_hecras2d_adapter import _add_loose_inputs
from tests.test_hecras2d_adapter import _event_scenario as _surface_scenario
from tests.test_hecras2dpipe_adapter import _event_scenario as _pipe_scenario

pytestmark = pytest.mark.contract("hecras-equation-set")

_FIXTURES = Path(__file__).parent / "fixtures" / "hecras"


def _staged(scenario, key: str) -> tuple[list[str], dict]:
    registry.get(key).build_inputs(scenario)
    out = scenario.scen_paths.sim_folder / f"out_{key}"
    return (out / "proj.p01").read_text().splitlines(), json.loads((out / "hecras_prepare.json").read_text())


@pytest.mark.parametrize("key", ["hecras2d", "hecras2dloose"])
def test_a_surface_key_stages_the_configured_2d_set_and_no_pipe_set(tmp_path, key):
    scenario = _surface_scenario(tmp_path)
    if key == "hecras2dloose":
        _add_loose_inputs(scenario, tmp_path)
    cfg = scenario._analysis.cfg_analysis
    cfg.hecras_equation_set, cfg.hecras_pipe_equation_set = "swe_em", "shallow_water"
    plan, params = _staged(scenario, key)
    assert "UNET D2 Equation= 2" in plan
    assert not [line for line in plan if line.startswith("PS ")]
    assert params["equation_sets"] == {"2D Equation Set": "SWE-EM"}


def test_the_pipe_key_stages_both_sets_and_a_changed_set_changes_the_stamp(tmp_path):
    scenario = _pipe_scenario(tmp_path)
    cfg = scenario._analysis.cfg_analysis
    cfg.hecras_equation_set, cfg.hecras_pipe_equation_set = "swe_elm", "shallow_water"
    before = registry.get("hecras2dpipe").input_stamp(scenario)
    plan, params = _staged(scenario, "hecras2dpipe")
    assert "UNET D2 Equation= 1" in plan
    names = [line for line in plan if line.startswith("PS Name=")]
    assert names and plan.count("PS Equation= 1") == len(names)
    assert params["equation_sets"] == {"2D Equation Set": "SWE-ELM", "PS Equation Set": "SWE-ELM"}
    cfg.hecras_pipe_equation_set = "diffusion_wave"
    assert registry.get("hecras2dpipe").input_stamp(scenario) != before


def test_the_read_back_reads_a_plan_hdf_written_by_hec_ras(tmp_path):
    """The attribute location and encoding are HEC-RAS's, not those of a file the test itself wrote."""
    loader = importlib.machinery.SourceFileLoader(
        "hecras_prepare_under_review_eq", str(Path(family.__file__).with_name("hecras_prepare.py.in"))
    )
    script = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(script)
    (tmp_path / "proj.prj").write_text("")
    shutil.copyfile(_FIXTURES / "hecras_7_0_2_event_C.p01.hdf", tmp_path / "proj.p01.tmp.hdf")
    params = {"project_dir": str(tmp_path), "plan": "01"}
    assert script._check_equation_sets({**params, "equation_sets": {"2D Equation Set": "Diffusion Wave"}}) == {
        "2D Equation Set": ["Diffusion Wave"]
    }
    with pytest.raises(RuntimeError, match="SWE-ELM"):
        script._check_equation_sets({**params, "equation_sets": {"2D Equation Set": "SWE-ELM"}})
