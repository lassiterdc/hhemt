"""Chunk 1b.4: the stage-wise provision route, the digest-keyed image and the image-bearing-stage wrap (DR-3..5)."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hhemt import provenance
from hhemt.adapters import base
from hhemt.adapters.license import provision_routes
from hhemt.cli import app
from hhemt.config.hpc_system import ContainerSpec
from hhemt.config.system import SolverImageEntry, system_config
from hhemt.sif.identity import find_by_sha256, import_image
from tests.adapter_double import double_adapter
from tests.test_srun_command_construction import _make_run

IMAGE_BYTES = b"image bytes\x00" * 500
IMAGE_SHA = hashlib.sha256(IMAGE_BYTES).hexdigest()


def test_provision_routes_takes_the_adapter_and_the_stage() -> None:
    """DR-3: the route is a per-adapter, per-stage string, not the old cluster-wide set."""
    assert list(inspect.signature(provision_routes).parameters) == ["key", "stage", "cfg_system", "cfg_hpc_system"]
    assert provision_routes("swmm", base.LaunchStage(name="solve", executable="x"), None, None) == "build_from_source"


def test_the_record_carries_one_route_per_stage(tmp_path) -> None:
    """DR-3: a two-stage adapter records two routes in stage order; a one-stage adapter records the bare route."""
    engine = tmp_path / "solver"
    engine.write_bytes(b"engine")
    system = SimpleNamespace(
        solver_images={
            "swmm": {
                "prepare": SolverImageEntry(
                    sha256=hashlib.sha256(b"engine").hexdigest(), engine_dir=tmp_path, executable="solver"
                ),
                "solve": SolverImageEntry(sha256=IMAGE_SHA),
            }
        }
    )
    analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(prebuilt_model_directories={}),
        cfg_hpc_system=SimpleNamespace(container=None),
        _system=SimpleNamespace(cfg_system=system),
    )
    records, _ = provenance._solver_license_records(analysis, {"swmm", "triton"}, {})
    assert records["swmm"]["hhemt:route"] == ["user_supplied_binary", "container_image"]
    assert records["triton"]["hhemt:route"] == "build_from_source"


def test_no_image_path_field_exists_on_the_system_configuration() -> None:
    """DR-4: an image is named by digest alone, so ContainerSpec's retired-pointer refusal stands."""
    assert set(SolverImageEntry.model_fields) == {"sha256", "engine_dir", "executable"}
    assert "solver_images" in system_config.model_fields


def test_import_image_command_files_the_image_and_prints_its_digest(tmp_path, monkeypatch) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    hpc = SimpleNamespace(container=SimpleNamespace(sif_root=str(sif_root)))
    monkeypatch.setattr("hhemt.config.loaders.yaml_to_model", lambda path, model: hpc)
    result = CliRunner().invoke(app, ["import-image", str(source), "--hpc-system-config", str(tmp_path / "hpc.yaml")])
    assert result.exit_code == 0, result.output
    assert IMAGE_SHA in result.output
    found = find_by_sha256(sif_root, IMAGE_SHA)
    assert found is not None and found[0].read_bytes() == IMAGE_BYTES


def test_import_image_command_refuses_a_cluster_without_a_container_block(tmp_path, monkeypatch) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    monkeypatch.setattr("hhemt.config.loaders.yaml_to_model", lambda path, model: SimpleNamespace(container=None))
    result = CliRunner().invoke(app, ["import-image", str(source), "--hpc-system-config", str(tmp_path / "hpc.yaml")])
    assert result.exit_code != 0


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_an_image_bearing_stage_launches_inside_its_image_under_a_native_analysis(tmp_path, monkeypatch) -> None:
    """DR-5: the assembled command execs the stage's image and carries the container host environment even though
    the analysis's execution_environment is not ``container``."""
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    filed, _ = import_image(sif_root, source)

    def compose(self, run, **_kwargs):
        return (base.LaunchStage(name="solve", executable="/opt/engine/bin/solve", arguments=("a",), image=IMAGE_SHA),)

    monkeypatch.setattr(double_adapter.DoubleAdapter, "compose_launch", compose)
    run = _make_run("serial", n_mpi_procs=1, n_omp_threads=1)
    run._analysis.cfg_hpc_system.container = ContainerSpec(sif_root=str(sif_root))
    run._analysis.cfg_analysis.execution_environment = "native"
    run._analysis.analysis_paths.analysis_dir = tmp_path / "analysis"
    run._analysis._system.cfg_system.system_directory = tmp_path
    run.scenario = double_adapter.DoubleScenario(root=tmp_path / "scenario")
    run._scenario.model_run_completed.return_value = False
    with patch.object(run, "_analysis_level_model_logfile", return_value=Path(tmp_path / "model.log")):
        prepared = run.prepare_simulation_command(pickup_where_leftoff=False, verbose=False, model_type="double")
    assert prepared is not None
    command = prepared[0][2]
    assert f"apptainer exec {filed} /opt/engine/bin/solve a" in command
    assert "APPTAINER_BIND" in command
