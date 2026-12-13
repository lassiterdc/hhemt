"""AC-C1-2: the committed Rivanna measurement record names an outcome for every open step of the design (DR-13).

The record is the evidence that closes OI-1 to OI-8: a step either passed (with its timing) or failed (with the failure
text), and the plan-HDF fixture a later chunk reads is named by its checksum. A step the measurement could not reach is
recorded as ``blocked`` with the reason, so a missing measurement is visible as such and is never read as a pass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

_FIXTURES = Path(__file__).parent / "fixtures" / "hecras"
_RECORD = _FIXTURES / "measurement_record.json"
_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "hhemt" / "adapters" / "hecras_prepare.py.in"

REQUIRED_STEPS = (
    "terrain",
    "terrain_association_and_geometry_completion",
    "grid_matched_mesh",
    "variable_mesh",
    "variable_mesh_breaklines",
    "geometry_reuse",
    "preprocessing",
    "native_solve",
    "rain_on_grid",
    "cell_velocity_output",
    "initial_condition_results_file",
)
STATUSES = ("passed", "failed", "blocked")


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(_RECORD.read_text())


def test_every_step_of_the_design_has_an_outcome(record):
    assert set(record["steps"]) == set(REQUIRED_STEPS)
    for name, step in record["steps"].items():
        assert step["status"] in STATUSES, name
        assert step["open_item"].startswith("OI-"), name


def test_an_outcome_carries_its_evidence(record):
    """A pass names its timing; a failure or a step not run names its text. Nothing is a bare status."""
    outcomes = {**record["steps"], "water_balance": record["water_balance_one_inflow_line"]}
    for name, step in outcomes.items():
        if step["status"] == "passed":
            assert isinstance(step.get("seconds"), int | float) and step["seconds"] > 0, (
                f"{name}: a pass has its timing"
            )
        else:
            assert isinstance(step.get("detail"), str) and step["detail"].strip(), f"{name}: no failure text"


def test_the_plan_hdf_fixture_is_named_by_its_checksum(record):
    fixture = record["plan_hdf_fixture"]
    if fixture["status"] != "passed":
        assert fixture["path"] is None and fixture["sha256"] is None
        assert fixture["detail"].strip()
        return
    path = _FIXTURES / fixture["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fixture["sha256"]


def test_the_record_names_the_script_it_measured(record):
    """The measurement is evidence about one script (DR-2); a changed script makes the record stale.

    The 6.6 baseline keeps the hash of the script revision it was measured with; the current script's results are
    the HEC-RAS 7.0.2 ones. A later revision that only adds a stage is named by the pipe record, which states the
    stage it added, and the script must carry that stage.
    """
    current = _SCRIPT.read_bytes()
    digest = hashlib.sha256(current).hexdigest()
    if digest == record["hecras_7_0_2"]["script_sha256"]:
        return
    successor = json.loads((_FIXTURES / "pipe_measurement_record.json").read_text())["preparation_script"]
    assert digest == successor["sha256"]
    assert f'"{successor["added_stage"]}": _' in current.decode()


def test_the_7_0_2_measurement_covers_every_step_and_its_outcomes_carry_evidence(record):
    measured = record["hecras_7_0_2"]
    assert set(measured["steps"]) >= set(REQUIRED_STEPS)
    for name, step in {**measured["steps"], "water_balance": measured["water_balance_one_inflow_line"]}.items():
        assert step["status"] in STATUSES, name
        if step["status"] == "passed" and "seconds" in step and step["seconds"] is not None:
            assert step["seconds"] > 0, name
        assert isinstance(step.get("detail"), str) and step["detail"].strip(), name


def test_the_7_0_2_plan_hdf_fixture_is_the_committed_file_and_holds_the_solver_results(record):
    fixture = record["hecras_7_0_2"]["plan_hdf_fixture"]
    path = _FIXTURES / fixture["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fixture["sha256"]
    h5py = pytest.importorskip("h5py")
    base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Perimeter 1/"
    with h5py.File(path) as hdf:
        wse = hdf[base + "Water Surface"]
        assert wse.shape[1] == 480 and wse.shape[0] > 1
        assert hdf[base + "Cell Velocity - Velocity X"].shape == wse.shape
        assert hdf[base + "Cell Velocity - Velocity Y"].shape == wse.shape
