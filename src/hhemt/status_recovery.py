"""Recover missing per-event completion markers from verified outputs.

A completion marker under ``_status/`` is a bare zero-byte ``*.flag`` file beside
an optional ``*.flag.json`` payload sidecar. This module restores a missing bare
flag only when the phase's output is verified present on disk. A sidecar is
restored only when a caller supplies an authoritative record carrying the
writing process's exact ``slurm_job_id`` and ``written_at`` fields; recovery
never synthesizes one. Every artifact recovery cannot restore is listed with
its event, model, phase, file, and the demonstrated regeneration route, or
``no demonstrated path``.

The required-set check reads the declared source set the bundle harvest
resolves from the renderer manifests (including the ``*.flag.json`` sidecars;
bare flags are never carried) plus the expected per-event sidecars, and reports
the missing members.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NO_DEMONSTRATED_PATH = "no demonstrated path"

#: Demonstrated regeneration route per phase family. The owning workflow rule is
#: re-run through an event-scoped force-rerun floor; the preparation and
#: per-scenario consolidation families have no floor that re-runs their rule.
_PHASE_DEMONSTRATED_PATHS: dict[str, str] = {
    "c_run": "override_force_rerun (event-scoped, stage=simulate)",
    "d_process": "override_force_rerun (event-scoped, stage=process)",
    "e_consolidate": "override_force_rerun (event-scoped, stage=consolidate)",
}

_PHASE_ORDER = {
    "b_prepare": 0,
    "c_run": 1,
    "d_process": 2,
    "f_consolidate_scenario": 3,
    "e_consolidate": 4,
}

_COMPLETE_SUFFIX = "_complete.flag"


@dataclass(frozen=True)
class CompletionArtifact:
    """One completion marker family instance: a bare flag and its payload sidecar."""

    phase: str
    event_id: str | None
    model_type: str | None
    flag_path: Path

    @property
    def event(self) -> str | None:
        return self.event_id

    @property
    def model(self) -> str | None:
        return self.model_type

    @property
    def file(self) -> Path:
        return self.flag_path

    @property
    def sidecar_path(self) -> Path:
        return self.flag_path.with_name(self.flag_path.name + ".json")


@dataclass(frozen=True)
class RestoredFlag:
    """A bare completion flag written because its phase output is verified present."""

    event_id: str | None
    model_type: str | None
    phase: str
    file: Path

    @property
    def event(self) -> str | None:
        return self.event_id

    @property
    def model(self) -> str | None:
        return self.model_type


@dataclass(frozen=True)
class RestoredSidecar:
    """A sidecar restored from an authoritative record holding its exact payload fields."""

    event_id: str | None
    model_type: str | None
    phase: str
    file: Path

    @property
    def event(self) -> str | None:
        return self.event_id

    @property
    def model(self) -> str | None:
        return self.model_type


@dataclass(frozen=True)
class UnrestorableArtifact:
    """An artifact recovery cannot restore, with its demonstrated route or the reason none exists."""

    event_id: str | None
    model_type: str | None
    phase: str
    file: Path
    demonstrated_path: str

    @property
    def event(self) -> str | None:
        return self.event_id

    @property
    def model(self) -> str | None:
        return self.model_type


@dataclass(frozen=True)
class RequiredSetReport:
    """The required declared-source set check and its missing members."""

    passed: bool
    missing: tuple[str, ...]
    missing_paths: tuple[Path, ...]
    required: tuple[str, ...]


@dataclass(frozen=True)
class StatusRecoveryReport:
    """Outcome of one status-recovery pass."""

    analysis_dir: Path
    restored: tuple[RestoredFlag, ...]
    restored_sidecars: tuple[RestoredSidecar, ...]
    unrestorable: tuple[UnrestorableArtifact, ...]
    required_set: RequiredSetReport

    @property
    def blocked(self) -> bool:
        return bool(self.unrestorable) or not self.required_set.passed

    def format_text(self) -> str:
        lines = [f"Status recovery for {self.analysis_dir}"]
        lines.append(f"Restored bare completion flags ({len(self.restored)}):")
        for item in self.restored:
            lines.append(_format_item(item.event_id, item.model_type, item.phase, item.file))
        lines.append(f"Restored sidecars ({len(self.restored_sidecars)}):")
        for item in self.restored_sidecars:
            lines.append(_format_item(item.event_id, item.model_type, item.phase, item.file))
        lines.append(f"Unrestorable artifacts ({len(self.unrestorable)}):")
        for item in self.unrestorable:
            lines.append(
                _format_item(
                    item.event_id,
                    item.model_type,
                    item.phase,
                    item.file,
                    extra=f" demonstrated_path={item.demonstrated_path}",
                )
            )
        if self.required_set.passed:
            lines.append(f"Required set: PASS ({len(self.required_set.required)} declared sources present)")
        else:
            lines.append(f"Required set: FAIL ({len(self.required_set.missing)} missing)")
            for name in self.required_set.missing:
                lines.append(f"  missing: {name}")
        return "\n".join(lines)


def _format_item(
    event_id: str | None,
    model_type: str | None,
    phase: str,
    file: Path,
    *,
    extra: str = "",
) -> str:
    return (
        f"  event={event_id if event_id is not None else '-'} "
        f"model={model_type if model_type is not None else '-'} "
        f"phase={phase} file={file}{extra}"
    )


def demonstrated_path_for(phase: str) -> str:
    """The demonstrated regeneration route for ``phase``, or ``NO_DEMONSTRATED_PATH``."""
    return _PHASE_DEMONSTRATED_PATHS.get(phase, NO_DEMONSTRATED_PATH)


def _flag_path_for(
    status_dir: Path,
    phase: str,
    event_id: str | None,
    model_type: str | None,
) -> Path:
    if phase == "b_prepare":
        return status_dir / f"b_prepare_evt-{event_id}{_COMPLETE_SUFFIX}"
    if phase == "f_consolidate_scenario":
        return status_dir / f"f_consolidate_scenario_evt-{event_id}{_COMPLETE_SUFFIX}"
    if phase == "c_run":
        return status_dir / f"c_run_{model_type}_evt-{event_id}{_COMPLETE_SUFFIX}"
    if phase == "d_process":
        return status_dir / f"d_process_{model_type}_evt-{event_id}{_COMPLETE_SUFFIX}"
    if phase == "e_consolidate":
        return status_dir / f"e_consolidate{_COMPLETE_SUFFIX}"
    raise ValueError(f"unknown completion phase: {phase!r}")


def _event_id_from_stem(stem: str) -> str | None:
    if stem.endswith(_COMPLETE_SUFFIX):
        stem = stem[: -len(_COMPLETE_SUFFIX)]
    else:
        return None
    if "evt-" not in stem:
        return None
    return stem.rsplit("evt-", 1)[1] or None


def _artifact_from_flag_path(flag_path: Path) -> CompletionArtifact | None:
    """Parse a plain-analysis flag basename into its completion artifact, or None."""
    name = flag_path.name
    if not name.endswith(_COMPLETE_SUFFIX) or "_member-" in name:
        return None
    if name.startswith("b_prepare_"):
        return CompletionArtifact("b_prepare", _event_id_from_stem(name), None, flag_path)
    if name.startswith("f_consolidate_scenario_"):
        return CompletionArtifact("f_consolidate_scenario", _event_id_from_stem(name), None, flag_path)
    if name == f"e_consolidate{_COMPLETE_SUFFIX}":
        return CompletionArtifact("e_consolidate", None, None, flag_path)
    for phase in ("c_run", "d_process"):
        if not name.startswith(f"{phase}_"):
            continue
        try:
            from hhemt.constants import model_type_from_flag_name

            model_type = model_type_from_flag_name(name)
        except ValueError:
            return None
        if model_type is None:
            return None
        return CompletionArtifact(phase, _event_id_from_stem(name), model_type, flag_path)
    return None


def _coerce_analysis(analysis_or_dir: Any) -> tuple[Any | None, Path]:
    if isinstance(analysis_or_dir, (str, os.PathLike)):
        return None, Path(analysis_or_dir)
    analysis = analysis_or_dir
    return analysis, Path(analysis.analysis_paths.analysis_dir)


def _discover_events(analysis: Any | None, analysis_dir: Path) -> list[str]:
    found: set[str] = set()
    if analysis is not None:
        try:
            from hhemt.run_plan import run_plan

            found.update(run_plan(analysis).all_scenario_ids)
        except Exception:
            pass
    sims_dir = analysis_dir / "sims"
    if sims_dir.is_dir():
        found.update(p.name for p in sims_dir.iterdir() if p.is_dir())
    status_dir = analysis_dir / "_status"
    if status_dir.is_dir():
        for path in status_dir.iterdir():
            if not path.is_file():
                continue
            flag_path = path.with_name(path.name[:-5]) if path.name.endswith(".flag.json") else path
            artifact = _artifact_from_flag_path(flag_path)
            if artifact is not None and artifact.event_id:
                found.add(artifact.event_id)
    try:
        from hhemt.scenario_records import recorded_event_ids

        found.update(recorded_event_ids(analysis_dir))
    except Exception:
        pass
    return sorted(found)


def _discover_models(analysis: Any | None, analysis_dir: Path, event_ids: Iterable[str]) -> list[str]:
    if analysis is not None:
        try:
            from hhemt.run_plan import run_plan

            return sorted(run_plan(analysis).adapter_keys)
        except Exception:
            pass
    found: set[str] = set()
    try:
        from hhemt.run_plan import previous_adapter_keys

        previous = previous_adapter_keys(analysis_dir)
        if previous:
            found.update(previous)
    except Exception:
        pass
    status_dir = analysis_dir / "_status"
    if status_dir.is_dir():
        for path in status_dir.iterdir():
            if not path.is_file() or "_member-" in path.name:
                continue
            name = path.name[:-5] if path.name.endswith(".json") else path.name
            if not name.endswith(_COMPLETE_SUFFIX) or not name.startswith(("c_run_", "d_process_")):
                continue
            try:
                from hhemt.constants import model_type_from_flag_name

                model_type = model_type_from_flag_name(name)
            except ValueError:
                model_type = None
            if model_type:
                found.add(model_type)
    for event_id in event_ids:
        sim_dir = analysis_dir / "sims" / event_id
        if not sim_dir.is_dir():
            continue
        for log_file in sim_dir.glob("log_*.json"):
            found.add(log_file.stem[len("log_") :])
        for child in sim_dir.iterdir():
            if child.is_dir() and child.name.startswith("out_"):
                found.add(child.name[len("out_") :])
    return sorted(found)


def _plan_scope(analysis: Any | None, analysis_dir: Path) -> tuple[list[str], list[str]]:
    events = _discover_events(analysis, analysis_dir)
    models = _discover_models(analysis, analysis_dir, events)
    return events, models


def _expected_artifacts(
    analysis: Any | None,
    analysis_dir: Path,
    events: Iterable[str],
    models: Iterable[str],
) -> dict[Path, CompletionArtifact]:
    status_dir = analysis_dir / "_status"
    artifacts: dict[Path, CompletionArtifact] = {}
    model_list = list(models)
    for event_id in events:
        for phase, model_type in (
            [("b_prepare", None)]
            + [(phase, model) for model in model_list for phase in ("c_run", "d_process")]
            + [("f_consolidate_scenario", None)]
        ):
            key = _flag_path_for(status_dir, phase, event_id, model_type)
            artifacts[key] = CompletionArtifact(phase, event_id, model_type, key)
    if analysis is not None or _e_consolidate_output_present(analysis, analysis_dir):
        e_flag = _flag_path_for(status_dir, "e_consolidate", None, None)
        artifacts[e_flag] = CompletionArtifact("e_consolidate", None, None, e_flag)
    return artifacts


def _artifacts_from_disk(analysis_dir: Path) -> dict[Path, CompletionArtifact]:
    status_dir = analysis_dir / "_status"
    artifacts: dict[Path, CompletionArtifact] = {}
    if not status_dir.is_dir():
        return artifacts
    for path in status_dir.iterdir():
        if not path.is_file():
            continue
        if path.name.endswith(".flag.json"):
            flag_path = path.with_name(path.name[:-5])
        elif path.name.endswith(".flag"):
            flag_path = path
        else:
            continue
        artifact = _artifact_from_flag_path(flag_path)
        if artifact is not None:
            artifacts.setdefault(flag_path, artifact)
    return artifacts


def _model_log_has_completion(analysis_dir: Path, event_id: str, model_type: str, marker: str) -> bool:
    logs_dir = analysis_dir / "logs" / "sims"
    candidates: list[Path] = []
    try:
        from hhemt.run_simulation import model_logfile_name

        candidates.append(logs_dir / model_logfile_name(model_type, event_id))
    except Exception:
        pass
    if logs_dir.is_dir():
        candidates.extend(sorted(logs_dir.glob(f"model_{model_type}_*evt-{event_id}.log")))
    for path in candidates:
        if path.is_file() and marker in path.read_text(errors="replace"):
            return True
    return False


def _report_complete(rpt: Path) -> bool:
    if not rpt.is_file():
        return False
    try:
        from hhemt.swmm_output_parser import rpt_status

        status = rpt_status(rpt)
        return bool(status.finalized and not status.has_errors)
    except Exception:
        return rpt.stat().st_size > 0


def _c_run_output_present(analysis_dir: Path, event_id: str | None, model_type: str | None) -> bool:
    if event_id is None or model_type is None:
        return False
    sim_dir = analysis_dir / "sims" / event_id
    if not sim_dir.is_dir():
        return False
    descriptor = None
    base = None
    try:
        from hhemt.adapters import base as _base
        from hhemt.adapters import registry

        base = _base
        descriptor = registry.descriptor(model_type)
    except Exception:
        descriptor = None
    output_dir_name = (descriptor.output_dir if descriptor is not None else "") or f"out_{model_type}"
    out_dir = sim_dir / output_dir_name
    if not out_dir.is_dir():
        return False
    if descriptor is not None and base is not None:
        try:
            if descriptor.is_coupled:
                return _report_complete(out_dir / "swmm" / "hydraulics.rpt") and _model_log_has_completion(
                    analysis_dir, event_id, model_type, "Simulation ends"
                )
            if base.ScenarioInput.SURFACE_PRODUCTS in descriptor.accepted_scenario_inputs:
                return (out_dir / "performance.txt").is_file() and _model_log_has_completion(
                    analysis_dir, event_id, model_type, "Simulation ends"
                )
            if base.ScenarioInput.SWMM_NETWORK in descriptor.accepted_scenario_inputs:
                return _report_complete(out_dir / "full.rpt")
        except Exception:
            pass
    return any(path.is_file() for path in out_dir.rglob("*"))


def _d_process_output_present(
    analysis: Any | None,
    analysis_dir: Path,
    event_id: str | None,
    model_type: str | None,
) -> bool:
    if event_id is None or model_type is None:
        return False
    if analysis is not None:
        try:
            from hhemt.summary_paths import scenario_summaries_present

            return bool(scenario_summaries_present(analysis, event_id, [model_type]))
        except Exception:
            pass
    sim_dir = analysis_dir / "sims" / event_id
    if not sim_dir.is_dir():
        return False
    try:
        from hhemt.summary_paths import (
            _SUMMARY_STEMS_BY_MODEL,
            summary_artifact_present,
            summary_clearing_record,
        )

        if summary_clearing_record(sim_dir, model_type) is not None:
            return True
        stems = tuple(_SUMMARY_STEMS_BY_MODEL.get(model_type, ()))
        if not stems:
            return False
        processed = sim_dir / "processed"
        for stem in stems:
            zarr_present = summary_artifact_present(processed / f"{stem}.zarr", "zarr")
            nc_present = summary_artifact_present(processed / f"{stem}.nc", "nc")
            if not (zarr_present or nc_present):
                return False
        return True
    except Exception:
        return False


def _e_consolidate_output_present(analysis: Any | None, analysis_dir: Path) -> bool:
    candidates: list[Path] = []
    if analysis is not None:
        analysis_paths = getattr(analysis, "analysis_paths", None)
        for attr in ("analysis_datatree_zarr", "experiment_datatree_zarr"):
            value = getattr(analysis_paths, attr, None) if analysis_paths is not None else None
            if value is not None:
                candidates.append(Path(value))
    candidates.append(analysis_dir / "analysis_datatree.zarr")
    candidates.append(analysis_dir / "experiment_datatree.zarr")
    return any(path.exists() for path in candidates)


def _b_prepare_output_present(analysis_dir: Path, event_id: str | None) -> bool:
    if event_id is None:
        return False
    sim_dir = analysis_dir / "sims" / event_id
    if not (sim_dir / "scenario_prep_log.json").is_file():
        return False
    swmm_dir = sim_dir / "swmm"
    return any((swmm_dir / name).is_file() for name in ("hydraulics.inp", "full.inp", "hydro.inp"))


def _event_is_removed(analysis_dir: Path, event_id: str) -> bool:
    try:
        from hhemt.scenario_records import event_is_removed

        return bool(event_is_removed(analysis_dir, event_id))
    except Exception:
        return False


def _phase_output_present(
    analysis: Any | None,
    analysis_dir: Path,
    artifact: CompletionArtifact,
) -> bool:
    if artifact.phase == "b_prepare":
        if artifact.event_id is None:
            return False
        if _event_is_removed(analysis_dir, artifact.event_id):
            return True
        return _b_prepare_output_present(analysis_dir, artifact.event_id)
    if artifact.phase == "c_run":
        if artifact.event_id is not None and _event_is_removed(analysis_dir, artifact.event_id):
            if analysis is not None and artifact.model_type is not None:
                try:
                    from hhemt.scenario_records import recorded_run_completed

                    return bool(recorded_run_completed(analysis, artifact.event_id, artifact.model_type))
                except Exception:
                    return False
            return False
        return _c_run_output_present(analysis_dir, artifact.event_id, artifact.model_type)
    if artifact.phase == "d_process":
        return _d_process_output_present(analysis, analysis_dir, artifact.event_id, artifact.model_type)
    if artifact.phase == "f_consolidate_scenario":
        if artifact.event_id is None:
            return False
        if _event_is_removed(analysis_dir, artifact.event_id):
            return True
        return (analysis_dir / "sims" / artifact.event_id / "_status" / "_du.json").is_file()
    if artifact.phase == "e_consolidate":
        return _e_consolidate_output_present(analysis, analysis_dir)
    return False


def _write_bare_flag(flag_path: Path) -> None:
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    if flag_path.exists():
        return
    fd, tmp = tempfile.mkstemp(prefix=".tmp.flag.", suffix="", dir=flag_path.parent)
    try:
        os.close(fd)
        os.replace(tmp, flag_path)
    except Exception:
        # EXEMPT-DU: status-flag
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_authoritative_sidecar(sidecar: Path, record: Mapping[str, Any]) -> None:
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.flagjson.", suffix=".json", dir=sidecar.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(dict(record), fh, indent=2)
        os.replace(tmp, sidecar)
    except Exception:
        # EXEMPT-DU: status-flag
        Path(tmp).unlink(missing_ok=True)
        raise


def _find_authoritative_record(
    records: Mapping[Any, Any] | None,
    sidecar: Path,
    analysis_dir: Path,
) -> Mapping[str, Any] | None:
    if not records:
        return None
    candidates = [str(sidecar), sidecar.name]
    try:
        candidates.append(str(sidecar.relative_to(analysis_dir)))
    except ValueError:
        pass
    for candidate in candidates:
        if candidate not in records:
            continue
        record = records[candidate]
        if isinstance(record, Mapping) and "slurm_job_id" in record and "written_at" in record:
            return record
    return None


def _display_path(path: Path, analysis_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(analysis_dir.resolve()))
    except ValueError:
        return str(path)


def declared_sources_by_renderer(
    analysis_dir: Path,
    *,
    sources_by_renderer: Mapping[str, Iterable[Path]] | None = None,
) -> dict[str, list[Path]]:
    """The declared source paths the bundle harvest resolves, keyed by declaring renderer."""
    if sources_by_renderer is not None:
        return {name: [Path(p) for p in paths] for name, paths in sources_by_renderer.items()}
    from hhemt.report_renderers._figure_emission import harvest_source_paths

    sources: dict[str, list[Path]] = {}
    plots_dir = analysis_dir / "plots"
    if plots_dir.is_dir():
        sources.update(harvest_source_paths(plots_dir, analysis_dir))
    eda_dir = analysis_dir / "eda"
    if eda_dir.is_dir():
        for stem, paths in harvest_source_paths(eda_dir, analysis_dir).items():
            sources[f"eda::{stem}"] = paths
    return sources


def _expected_sidecar_paths(analysis_dir: Path, events: Iterable[str], models: Iterable[str]) -> set[Path]:
    status_dir = analysis_dir / "_status"
    out: set[Path] = set()
    model_list = list(models)
    for event_id in events:
        for phase, model_type in (
            [("b_prepare", None)]
            + [(phase, model) for model in model_list for phase in ("c_run", "d_process")]
            + [("f_consolidate_scenario", None)]
        ):
            flag = _flag_path_for(status_dir, phase, event_id, model_type)
            out.add(flag.with_name(flag.name + ".json"))
    return out


def _required_set(
    analysis_dir: Path,
    events: Iterable[str],
    models: Iterable[str],
    *,
    sources_by_renderer: Mapping[str, Iterable[Path]] | None = None,
) -> RequiredSetReport:
    analysis_root = analysis_dir.resolve()
    required_names: set[str] = set()
    missing_names: set[str] = set()
    missing_paths: set[Path] = set()

    sources = declared_sources_by_renderer(analysis_dir, sources_by_renderer=sources_by_renderer)
    normalized: dict[str, list[Path]] = {}
    for name, paths in sources.items():
        resolved_paths: list[Path] = []
        for raw in paths:
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = analysis_dir / candidate
            try:
                resolved_paths.append(candidate.resolve())
            except OSError:
                resolved_paths.append(candidate)
        if resolved_paths:
            normalized[name] = resolved_paths
    if normalized:
        from hhemt.bundle._emit import _harvest_sources

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            entries, absent, _ = _harvest_sources(normalized, analysis_dir)
        required_names.update(entries.keys())
        required_names.update(absent)
        for name in absent:
            missing_names.add(name)
            missing_paths.add(analysis_root / name)

    for sidecar in _expected_sidecar_paths(analysis_dir, events, models):
        name = _display_path(sidecar, analysis_root)
        required_names.add(name)
        if not sidecar.exists():
            missing_names.add(name)
            missing_paths.add(sidecar.resolve())

    return RequiredSetReport(
        passed=not missing_names,
        missing=tuple(sorted(missing_names)),
        missing_paths=tuple(sorted(missing_paths, key=str)),
        required=tuple(sorted(required_names)),
    )


def check_required_set(
    analysis_or_dir: Any,
    *,
    sources_by_renderer: Mapping[str, Iterable[Path]] | None = None,
) -> RequiredSetReport:
    """Check the declared-source required set for the analysis, reporting its missing members."""
    analysis, analysis_dir = _coerce_analysis(analysis_or_dir)
    events, models = _plan_scope(analysis, analysis_dir)
    return _required_set(analysis_dir, events, models, sources_by_renderer=sources_by_renderer)


def recover_status(
    analysis_or_dir: Any,
    *,
    dry_run: bool = False,
    sources_by_renderer: Mapping[str, Iterable[Path]] | None = None,
    authoritative_records: Mapping[Any, Any] | None = None,
) -> StatusRecoveryReport:
    """Restore verified missing bare completion flags and report the required-set check.

    Parameters
    ----------
    analysis_or_dir : Analysis or Path
        An analysis object, or an analysis directory used for filesystem discovery.
    dry_run : bool, optional
        When True, plan the recovery and write no file.
    sources_by_renderer : Mapping[str, Iterable[Path]], optional
        Explicit declared-source map to check instead of harvesting renderer manifests.
    authoritative_records : Mapping[Any, Any], optional
        Records keyed by sidecar path, relative path or basename. A record holding both
        ``slurm_job_id`` and ``written_at`` restores the missing sidecar with those exact
        fields. Without one, recovery never writes a sidecar.
    """
    analysis, analysis_dir = _coerce_analysis(analysis_or_dir)
    events, models = _plan_scope(analysis, analysis_dir)
    artifacts = _expected_artifacts(analysis, analysis_dir, events, models)
    for key, artifact in _artifacts_from_disk(analysis_dir).items():
        artifacts.setdefault(key, artifact)

    restored_flags: list[RestoredFlag] = []
    restored_sidecars: list[RestoredSidecar] = []
    unrestorable: list[UnrestorableArtifact] = []

    ordered = sorted(
        artifacts.values(),
        key=lambda a: (
            a.event_id or "",
            _PHASE_ORDER.get(a.phase, 99),
            a.model_type or "",
            str(a.flag_path),
        ),
    )
    for artifact in ordered:
        flag_exists = artifact.flag_path.exists()
        sidecar_exists = artifact.sidecar_path.exists()

        if not flag_exists:
            if _phase_output_present(analysis, analysis_dir, artifact):
                if not dry_run:
                    _write_bare_flag(artifact.flag_path)
                restored_flags.append(
                    RestoredFlag(artifact.event_id, artifact.model_type, artifact.phase, artifact.flag_path)
                )
                flag_exists = True
            else:
                unrestorable.append(
                    UnrestorableArtifact(
                        artifact.event_id,
                        artifact.model_type,
                        artifact.phase,
                        artifact.flag_path,
                        demonstrated_path_for(artifact.phase),
                    )
                )

        if not sidecar_exists:
            record = _find_authoritative_record(authoritative_records, artifact.sidecar_path, analysis_dir)
            if record is not None and flag_exists:
                if not dry_run:
                    _write_authoritative_sidecar(artifact.sidecar_path, record)
                restored_sidecars.append(
                    RestoredSidecar(artifact.event_id, artifact.model_type, artifact.phase, artifact.sidecar_path)
                )
            else:
                unrestorable.append(
                    UnrestorableArtifact(
                        artifact.event_id,
                        artifact.model_type,
                        artifact.phase,
                        artifact.sidecar_path,
                        demonstrated_path_for(artifact.phase),
                    )
                )

    required = _required_set(analysis_dir, events, models, sources_by_renderer=sources_by_renderer)
    return StatusRecoveryReport(
        analysis_dir=analysis_dir,
        restored=tuple(restored_flags),
        restored_sidecars=tuple(restored_sidecars),
        unrestorable=tuple(unrestorable),
        required_set=required,
    )
