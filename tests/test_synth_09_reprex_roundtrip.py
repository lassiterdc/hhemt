"""Phase 3 (reproducibility C8, ADR-10): the consumer-facing reprex round-trip.

Exercises ``TRITONSWMM_sensitivity_analysis.reprex_bundle()`` +
``Bundle.reprex(reprex_config, target_hpc_profile)`` on a rendered synth sensitivity
master (the PRIMARY reprex surface), plus the degenerate single-analysis dispatch via
``TRITONSWMM_analysis.reprex_bundle()``.

Covers R14-R18:
- SIF verify: the ``synthetic`` fixtures are NATIVE CPU runs, so their crate carries no
  SIF entity — reprex reports ``sif_reference_present=False`` and vacuously passes. The
  container mandatory-digest-match path is exercised by injecting a SIF ``SoftwareApplication``
  + a matching fake SIF into the emitted bundle (a native test box cannot build a real
  signed SIF); a mismatch is fail-closed (``ProcessingError``).
- Preflight re-aim + per-``(member_id, column)`` problem pairs for a seeded resource-exceeding row.
- Per-field amendments, each labelled validated-vs-advisory.
- Both emit-side facades dispatch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from hhemt.bundle import Bundle
from hhemt.config.hpc_system import PartitionSpec, hpc_system_config
from hhemt.config.reprex_config import reprex_config
from hhemt.exceptions import ProcessingError


def _target_profile(*, max_gpu: int = 1) -> hpc_system_config:
    """A minimal reproducer HPC profile: one declared 'gpu' partition with a low GPU cap."""
    return hpc_system_config(
        hpc_name="target-cluster",
        partitions={"gpu": PartitionSpec(max_gpu=max_gpu, max_runtime=60)},
    )


def _reprex_cfg(sif_root: Path) -> reprex_config:
    return reprex_config(
        default_account="target-alloc",
        sif_root=sif_root,
        target_ensemble_partition="gpu",
    )


def _seed_resource_exceeding_row(bundle_dir: Path) -> None:
    """Point the bundle's cfg_analysis at a minimal one-row sensitivity CSV whose
    ``n_gpus`` request (8) exceeds the target 'gpu' partition cap (1), so the per-row
    cap scan emits a ``(member_id, column)`` problem pair when reprex re-aims at the target."""
    cfg_path = bundle_dir / "cfg_analysis.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["toggle_sensitivity_analysis"] = True
    cfg["sensitivity_analysis"] = "sensitivity_analysis_definition.csv"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (bundle_dir / "sensitivity_analysis_definition.csv").write_text("n_gpus\n8\n")


def _inject_sif(bundle_dir: Path, *, sif_bytes: bytes = b"REFERENCE-SIF-BYTES") -> Path:
    """Write a fake SIF + manifest under a sif_root beside the bundle and register the image in
    the crate as a by-reference SoftwareApplication with its sha256 (the container-run crate
    shape). Returns the sif_root (reprex resolves the image by DIGEST under it)."""
    sif_root = bundle_dir.parent / "sifs"
    sif_path = sif_root / "openmpi-cpu" / "tritonswmm.sif"
    sif_path.parent.mkdir(parents=True, exist_ok=True)
    sif_path.write_bytes(sif_bytes)
    digest = hashlib.sha256(sif_bytes).hexdigest()
    sif_path.with_name("tritonswmm.manifest.json").write_text(json.dumps({"sha256": digest, "identity": {}}))
    crate_path = bundle_dir / "ro-crate-metadata.json"
    doc = json.loads(crate_path.read_text())
    doc["@graph"].append(
        {
            "@id": "tritonswmm.sif",
            "@type": "SoftwareApplication",
            "name": "TRITON-SWMM Apptainer container",
            "softwareVersion": "test",
            "sha256": digest,
            "downloadUrl": "https://example.org/tritonswmm.sif",
        }
    )
    crate_path.write_text(json.dumps(doc, indent=2))
    return sif_root


def test_reprex_roundtrip_native_problem_pairs_and_amendments(rendered_synth_sensitivity, tmp_path: Path) -> None:
    """R14-R17: emit a reprex bundle from the sensitivity master, then round-trip it.

    The native fixture has no SIF in its crate (sif_reference_present is False, verify is
    a vacuous pass). Re-aiming preflight at a low-cap target profile with a seeded
    resource-exceeding row emits the (member_id, column) problem pair and marks the run not
    runnable; amendments are labelled validated-vs-advisory.

    Simulation-bearing because: the bundle comes from a real rendered sensitivity master, not a hand-built one.
    """
    sensitivity = rendered_synth_sensitivity.sensitivity
    bundle_dir = sensitivity.reprex_bundle(output_path=tmp_path / "reprex_native.zip")
    assert bundle_dir.is_dir()

    _seed_resource_exceeding_row(bundle_dir)

    result = Bundle.from_directory(bundle_dir).reprex(_reprex_cfg(tmp_path / "unused.sif"), _target_profile(max_gpu=1))

    # Native bundle: nothing to verify, vacuous pass.
    assert result.sif_reference_present is False
    assert result.sif_verified is True
    assert result.sif_signature_ok is None

    # Per-(member_id, column) problem pair for the seeded row.
    assert result.problem_pairs, "expected a problem pair for the resource-exceeding row"
    assert any(i.field.endswith(".n_gpus") for i in result.problem_pairs)
    assert result.runnable is False

    # Amendments carry both validated (declared target partition selector) and advisory labels.
    assert result.amendments
    assert all(a.status in {"validated", "advisory"} for a in result.amendments)
    assert any(a.status == "validated" for a in result.amendments)
    assert any(a.status == "advisory" for a in result.amendments)

    # The consume-side zero-user-info scan is informational (never fatal) this phase.
    assert isinstance(result.zero_user_info_leaks, list)


def test_reprex_sif_digest_match_and_mismatch(rendered_synth_sensitivity, tmp_path: Path) -> None:
    """R14: when the crate references a SIF (container bundle), reprex does a mandatory
    fail-closed sha256 digest match. The toolkit runs no signature check, so
    sif_signature_ok is always None. A digest mismatch raises ProcessingError before
    any validation.

    Simulation-bearing because: the bundle it injects a SIF into comes from a real rendered sensitivity master.
    """
    sensitivity = rendered_synth_sensitivity.sensitivity
    bundle_dir = sensitivity.reprex_bundle(output_path=tmp_path / "reprex_container.zip")
    sif_path = _inject_sif(bundle_dir, sif_bytes=b"REFERENCE-SIF-BYTES")

    bundle = Bundle.from_directory(bundle_dir)

    # Digest match: sif verified; sif_signature_ok is always None (no signature check).
    ok = bundle.reprex(_reprex_cfg(sif_path), _target_profile())
    assert ok.sif_reference_present is True
    assert ok.sif_verified is True
    assert ok.sif_signature_ok is None

    # Digest MISMATCH: a different-bytes SIF at the target path is fail-closed.
    wrong = bundle_dir / "wrong.sif"
    wrong.write_bytes(b"TAMPERED-SIF-BYTES")
    with pytest.raises(ProcessingError):
        bundle.reprex(_reprex_cfg(wrong), _target_profile())


def test_analysis_reprex_bundle_degenerate_dispatch(rendered_synth_multi_sim, tmp_path: Path) -> None:
    """R18: the flat single-analysis facade dispatches; the zero-sensitivity degenerate
    case has no rows to cap-scan, so it is runnable with no problem pairs.

    Simulation-bearing because: the bundle comes from a real rendered multi-sim analysis, not a hand-built one.
    """
    bundle_dir = rendered_synth_multi_sim.reprex_bundle(output_path=tmp_path / "reprex_single.zip")
    assert bundle_dir.is_dir()

    result = Bundle.from_directory(bundle_dir).reprex(_reprex_cfg(tmp_path / "unused.sif"), _target_profile())
    assert result.sif_reference_present is False
    assert result.problem_pairs == []
    assert result.runnable is True


def test_reprex_roundtrip_carries_and_resolves_every_sweep_sheet_path_cell(
    rendered_synth_sensitivity, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Change 1205-0042 item 3, end to end on the rendered synthetic sensitivity master.

    Class: a sweep sheet with a ``system.SWMM_model`` Path column and an ``analysis.weather_events_to_simulate`` Path
    column, one DISTINCT file per member, emitted, unpacked and driven through ``Bundle.reprex()`` and the ingest
    gate from an unrelated working directory. The population is every Path cell of the carried sheet, over the
    columns ``sheet_path_columns()`` derives. Predicate: a carried cell that is absolute before ``reprex()``, or that
    does not resolve to an existing file inside the bundle root after it. Control that must be flagged: deleting one
    carried file is refused naming its member and column. SIMULATION-BEARING (the rendered fixture): run on Rivanna
    scratch only.

    Simulation-bearing because: the sweep sheet paths are those of a real rendered sensitivity master.
    """
    import shutil
    import zipfile

    from hhemt.bundle._emit import reconstitute_runnable_analysis_config, reconstitute_runnable_config
    from hhemt.bundle._sheet import iter_path_cells, read_sensitivity_sheet, read_sheet, sheet_path_columns
    from hhemt.experiments import TRITON_SWMM_experiment

    sensitivity = rendered_synth_sensitivity.sensitivity
    original = Path(sensitivity.cfg_analysis.sensitivity_analysis)
    frame = read_sheet(original)
    columns = ["system.SWMM_model", "analysis.weather_events_to_simulate"]
    assert set(columns) <= set(sheet_path_columns())
    sources = {
        "system.SWMM_model": Path(sensitivity._system.cfg_system.SWMM_model),
        "analysis.weather_events_to_simulate": Path(sensitivity.cfg_analysis.weather_events_to_simulate),
    }
    for column in columns:
        values = []
        for member in frame["member_id"].astype(str):
            copy = tmp_path / "per_member" / column / member / sources[column].name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sources[column], copy)
            copy.write_bytes(copy.read_bytes() + b"\n" + member.encode())  # one distinct file per member
            values.append(str(copy))
        frame[column] = values
    sheet = tmp_path / ("sweep_with_paths" + original.suffix)
    frame.to_csv(sheet, index=False) if sheet.suffix == ".csv" else frame.to_excel(sheet, index=False)
    monkeypatch.setattr(
        sensitivity, "cfg_analysis", sensitivity.cfg_analysis.model_copy(update={"sensitivity_analysis": sheet})
    )
    sensitivity.experiment.cfg_analysis = sensitivity.cfg_analysis

    bundle_dir = sensitivity.reprex_bundle(output_path=tmp_path / "reprex_sweep.zip")
    # The carried sheet is a declared input: its bundle-relative name is the value the carried cfg_analysis.yaml holds
    # (outside the analysis directory it is external/{name}), never a guessed filename.
    carried = bundle_dir / yaml.safe_load((bundle_dir / "cfg_analysis.yaml").read_text())["sensitivity_analysis"]
    assert carried.is_file()
    before = read_sheet(carried)
    cells = list(iter_path_cells(before))
    assert {c for _m, c, _t in cells} >= set(columns)
    assert all(not Path(t).is_absolute() for _m, _c, t in cells), "a carried cell is absolute before reprex()"
    # the control population: the producer sheet holds absolute cells
    assert any(Path(t).is_absolute() for _m, _c, t in iter_path_cells(read_sheet(sheet)))

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    result = Bundle.from_directory(bundle_dir).reprex(_reprex_cfg(tmp_path / "unused.sif"), _target_profile(max_gpu=8))
    assert result is not None  # preflight reached the per-member validators with no FileNotFoundError
    after = read_sensitivity_sheet(carried)
    for member, column, text in iter_path_cells(after):
        resolved = Path(text)
        assert resolved.is_file() and bundle_dir.resolve() in resolved.resolve().parents, (member, column, text)

    system_yaml = reconstitute_runnable_config(bundle_dir, software_dir=bundle_dir / "software")
    analysis_yaml = reconstitute_runnable_analysis_config(bundle_dir)
    TRITON_SWMM_experiment._assert_declared_inputs_exist(system_yaml, analysis_yaml)
    victim = bundle_dir / next(iter(c for _m, col, c in cells if col == "system.SWMM_model"))
    victim.unlink()
    with pytest.raises(ProcessingError) as raised:
        TRITON_SWMM_experiment._assert_declared_inputs_exist(system_yaml, analysis_yaml)
    assert "system.SWMM_model (member " in str(raised.value)
    assert zipfile.is_zipfile(tmp_path / "reprex_sweep.zip") or bundle_dir.is_dir()
