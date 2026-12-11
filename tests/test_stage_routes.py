"""Per-adapter, per-stage provision routes, digest-keyed solver images and image-stage gates (DR-3..5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.adapters.license import StageRef, configured_stages, provision_routes
from hhemt.config.hpc_system import ContainerSpec
from hhemt.config.system import SolverImageEntry
from hhemt.exceptions import ConfigurationError
from hhemt.run_simulation import image_stage_executable
from hhemt.sif.identity import (
    IMPORTED_DIR,
    find_by_sha256,
    import_image,
    resolve_solver_image,
    verify_solver_image,
)
from hhemt.sif.snakefile_generator import reconcile_sif_root
from hhemt.validation import ValidationResult, _validate_adapter_licenses

IMAGE_BYTES = b"user-built solver image\x00" * 1000
IMAGE_SHA = hashlib.sha256(IMAGE_BYTES).hexdigest()


def _cluster(sif_root: Path | None) -> SimpleNamespace:
    container = None if sif_root is None else ContainerSpec(sif_root=str(sif_root))
    return SimpleNamespace(container=container)


def _system(**images: dict[str, SolverImageEntry]) -> SimpleNamespace:
    return SimpleNamespace(solver_images=images, solver_license_acceptance={})


def _engine(tmp_path: Path, content: bytes = b"engine bytes") -> SolverImageEntry:
    directory = tmp_path / "engine"
    directory.mkdir(exist_ok=True)
    (directory / "solver").write_bytes(content)
    return SolverImageEntry(sha256=hashlib.sha256(content).hexdigest(), engine_dir=directory, executable="solver")


def _license_errors(cfg_system, adapter_keys, cfg_hpc=None) -> list:
    result = ValidationResult(context="test")
    _validate_adapter_licenses(cfg_system, SimpleNamespace(adapter_keys=list(adapter_keys)), result, cfg_hpc)
    return result.errors


def test_a_stage_that_names_an_image_is_a_container_image_even_without_a_cluster_container() -> None:
    assert provision_routes("swmm", StageRef("solve", image=IMAGE_SHA), None, None) == "container_image"


def test_an_engine_entry_decides_before_the_cluster_container(tmp_path) -> None:
    system = _system(swmm={"solve": _engine(tmp_path)})
    stage = StageRef("solve")
    assert provision_routes("swmm", stage, system, None) == "user_supplied_binary"
    assert provision_routes("swmm", stage, system, _cluster(tmp_path)) == "user_supplied_binary"
    # The entry belongs to one adapter and one stage: a sibling stage and another adapter keep the cluster's route.
    assert provision_routes("swmm", StageRef("prepare"), system, None) == "build_from_source"
    assert provision_routes("triton", stage, system, _cluster(tmp_path)) == "container_image"


def test_configured_stages_follow_the_configuration_and_default_to_one_stage(tmp_path) -> None:
    system = _system(swmm={"prepare": _engine(tmp_path), "solve": SolverImageEntry(sha256=IMAGE_SHA)})
    assert configured_stages("swmm", system) == (StageRef("prepare"), StageRef("solve", IMAGE_SHA))
    assert [stage.image for stage in configured_stages("triton", system)] == [None]


def test_each_adapter_is_judged_on_its_own_stage_routes(tmp_path) -> None:
    # TRITON's terms do not permit a user-supplied binary; SWMM's do. A route shared across adapters would
    # either refuse both or clear both.
    system = _system(triton={"solve": _engine(tmp_path)})
    errors = _license_errors(system, ["triton", "swmm"])
    assert errors, "the engine route must be refused for triton"
    assert {issue.field for issue in errors} == {"analysis.adapter_keys[triton].license"}
    assert "user_supplied_binary" in errors[0].message


def test_a_native_analysis_with_an_image_bearing_stage_and_no_cluster_container_is_refused() -> None:
    system = _system(swmm={"solve": SolverImageEntry(sha256=IMAGE_SHA)})
    errors = _license_errors(system, ["swmm"], _cluster(None))
    refusal = next(issue for issue in errors if "container" in issue.message)
    assert "swmm" in refusal.message and "solve" in refusal.message
    assert refusal.field == "analysis.adapter_keys[swmm].solver_images[solve]"


def test_a_digest_mismatch_names_the_adapter_and_the_stage(tmp_path) -> None:
    entry = _engine(tmp_path)
    (Path(entry.engine_dir) / "solver").write_bytes(b"replaced after the digest was recorded")
    errors = _license_errors(_system(swmm={"solve": entry}), ["swmm"])
    assert len(errors) == 1
    assert "swmm" in errors[0].message and "solve" in errors[0].message and entry.sha256 in errors[0].message


def test_a_matching_engine_and_a_matching_image_pass_the_gate(tmp_path) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    import_image(sif_root, source)
    system = _system(swmm={"prepare": _engine(tmp_path), "solve": SolverImageEntry(sha256=IMAGE_SHA)})
    assert _license_errors(system, ["swmm"], _cluster(sif_root)) == []


def test_import_image_files_the_image_by_digest_and_resolution_finds_it(tmp_path) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    filed, digest = import_image(sif_root, source)
    assert digest == IMAGE_SHA
    assert filed.parent == sif_root / IMPORTED_DIR and filed.read_bytes() == IMAGE_BYTES
    assert resolve_solver_image(sif_root, "swmm", "solve", IMAGE_SHA) == filed
    again, _ = import_image(sif_root, source)
    assert again == filed and len(list((sif_root / IMPORTED_DIR).glob("*.sif"))) == 1


def test_an_imported_manifest_survives_the_sif_root_reconciliation(tmp_path) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    filed, _ = import_image(sif_root, source)
    manifest = json.loads(filed.with_name(filed.name[: -len(".sif")] + ".manifest.json").read_text())
    assert manifest["sha256"] == IMAGE_SHA and manifest["size_bytes"] == len(IMAGE_BYTES)
    assert reconcile_sif_root(sif_root, walltime_min=60) == []
    assert find_by_sha256(sif_root, IMAGE_SHA) is not None


def test_resolution_of_an_unfiled_digest_names_adapter_and_stage(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match=r"swmm.*solve.*" + "0" * 64):
        resolve_solver_image(tmp_path, "swmm", "solve", "0" * 64)


def test_an_image_entry_without_a_cluster_container_cannot_be_verified() -> None:
    with pytest.raises(ConfigurationError, match="swmm.*solve"):
        verify_solver_image("swmm", "solve", SolverImageEntry(sha256=IMAGE_SHA), None)


def test_an_image_bearing_stage_is_wrapped_in_its_own_image_whatever_the_execution_environment(tmp_path) -> None:
    source = tmp_path / "built.sif"
    source.write_bytes(IMAGE_BYTES)
    sif_root = tmp_path / "sifs"
    filed, _ = import_image(sif_root, source)
    run = SimpleNamespace(
        _analysis=SimpleNamespace(
            cfg_hpc_system=_cluster(sif_root),
            cfg_analysis=SimpleNamespace(run_mode="serial", execution_environment="native"),
        )
    )
    stage = SimpleNamespace(name="solve", image=IMAGE_SHA, executable="/opt/engine/bin/solve")
    assert image_stage_executable(run, stage, "swmm") == f"apptainer exec {filed} /opt/engine/bin/solve"
    run._analysis.cfg_hpc_system = _cluster(None)
    with pytest.raises(ConfigurationError, match="swmm.*solve"):
        image_stage_executable(run, stage, "swmm")
