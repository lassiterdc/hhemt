"""DEM processing section of the analysis report (DR-11).

Draws how the modeling surface was built from the surface provenance record. The renderer reads ONE file: the
copy the analysis bound to itself when it took up its prepared surface, ``{analysis_dir}/surface_record.json``,
with its sha256 sidecar. That is the same file whether the page is rendered live or from a bundle, because the
bundle ships the copy under the same name at the bundle root. An analysis with no copy gets the absent banner;
the renderer never looks for the system's own record, so a surface prepared after the analysis took up its
own can never change what the page cites.

The page lists each stage's inputs, operations and outputs, the storage-fill records with their fill and
top-of-storage elevations, the data-year set the surface was prepared over, the acknowledgement and every
input whose data year is ``unknown``, by name. Only file names are shown, never the producer's absolute paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from hhemt.bundle._path_policy import (
    BUNDLE_SHIPPED_SURFACE_FILES,
    SURFACE_RECORD_FILENAME,
    SURFACE_RECORD_SHA256_FILENAME,
)
from hhemt.report_renderers._figure_emission import emit_plot_with_sources
from hhemt.report_renderers._provenance import ProvenanceLog, ProvenanceRef
from hhemt.report_renderers.metadata import (
    _SUPPLEMENTAL_CSS,
    _banner,
    _code,
    _esc,
    _grid_table,
    _heading,
    _kv_table,
    _resolve_inline_css,
)
from hhemt.surface.record import SurfaceInput, SurfaceRecord, SurfaceStage

if TYPE_CHECKING:
    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.config.report import report_config

#: The operation a storage-fill stage records once per fill record, with the elevations the section lists.
_STORAGE_FILL_OP = "raise_to_storage_fill"


def _fmt_set(values: list[str]) -> str:
    return ", ".join(_code(value) for value in values) if values else "none"


def _year_cell(row: SurfaceInput) -> str:
    year = "absent" if row.data_year is None else row.data_year
    return f"{_code(year)} ({_esc(row.data_year_origin)})"


def _epsg_cell(code: int | None, origin: str | None) -> str:
    return "" if code is None else f"{_code(code)} ({_esc(origin or 'unrecorded')})"


def _inputs_table(rows: list[SurfaceInput]) -> str:
    return _grid_table(
        ["Input", "Role", "sha256", "Horizontal EPSG", "Vertical EPSG", "Data year"],
        [
            [
                _code(row.name),
                _esc(row.role),
                _code(row.sha256),
                _epsg_cell(row.horizontal_epsg, row.horizontal_epsg_origin),
                _epsg_cell(row.vertical_epsg, row.vertical_epsg_origin),
                _year_cell(row),
            ]
            for row in rows
        ],
    )


def _stage_html(index: int, stage: SurfaceStage) -> str:
    parts = [_heading(f"Stage {index}: {stage.stage}")]
    parts.append(_inputs_table(stage.inputs) or _banner("This stage records no inputs."))
    parts.append(
        _grid_table(
            ["Operation", "Parameters"],
            [[_code(op.op), _code(json.dumps(op.params, sort_keys=True, default=str))] for op in stage.operations],
        )
        or _banner("This stage records no operations.")
    )
    parts.append(
        _grid_table(
            ["Output", "File", "sha256"],
            [[_code(out.product), _code(out.path.name), _code(out.sha256)] for out in stage.outputs],
        )
        or _banner("This stage records no outputs.")
    )
    return "\n".join(parts)


def _storage_fill_html(record: SurfaceRecord) -> str:
    rows = [
        [
            _code(op.params.get("node")),
            _esc(op.params.get("fill_elevation_m")),
            _esc(op.params.get("top_of_storage_elevation")),
        ]
        for stage in record.stages
        for op in stage.operations
        if op.op == _STORAGE_FILL_OP
    ]
    if not rows:
        return _heading("Storage fill") + "\n" + _banner("This surface was prepared with no storage-fill records.")
    return (
        _heading("Storage fill")
        + "\n"
        + _grid_table(["Storage node", "Fill elevation (m)", "Top-of-storage elevation (m)"], rows)
    )


def _data_years_html(record: SurfaceRecord) -> str:
    years = record.data_years
    if years is None:
        return _heading("Data years") + "\n" + _banner("This record carries no data-year decision.")
    summary = _kv_table(
        [
            ("Observed data-year intervals", _fmt_set(years.observed)),
            ("Acknowledged data-year intervals", _fmt_set(years.acknowledged)),
            ("Inputs whose data year is unknown", _fmt_set(years.unknown)),
        ]
    )
    return "\n".join([_heading("Data years"), summary, _inputs_table(years.inputs)])


def _record_summary_html(record: SurfaceRecord, copy_sha: str, sidecar_sha: str | None) -> str:
    if sidecar_sha is None:
        check = "no checksum file was found beside the copy"
    elif sidecar_sha == copy_sha:
        check = "matches the checksum file"
    else:
        check = f"differs from the checksum file's {sidecar_sha}"
    return (
        _heading("Surface record")
        + "\n"
        + _kv_table(
            [
                ("Schema version", _esc(record.schema_version)),
                ("sha256 of the bound copy", f"{_code(copy_sha)} ({_esc(check)})"),
                ("Stages", _esc(len(record.stages))),
            ]
        )
    )


def _wrap_page(analysis_id: str, css: str, body: str) -> str:
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<style>{css}{_SUPPLEMENTAL_CSS}</style></head><body>"
        f"<h2>DEM processing: {_esc(analysis_id)}</h2>{body}</body></html>"
    )


def render(
    analysis: TRITONSWMM_analysis,
    report_cfg: report_config,
    output_path: Path,
) -> Path:
    analysis_dir = Path(analysis.analysis_paths.analysis_dir)
    analysis_id = str(getattr(analysis.cfg_analysis, "analysis_id", "") or "")
    copy_path = analysis_dir / SURFACE_RECORD_FILENAME
    sidecar_path = analysis_dir / SURFACE_RECORD_SHA256_FILENAME

    # Both files are declared unconditionally, so the figure names its sources even when they are absent and the
    # bundle harvest ships the pair whenever they exist.
    source_paths = [analysis_dir / name for name in BUNDLE_SHIPPED_SURFACE_FILES]
    prov = ProvenanceLog()
    with prov.artist(
        axes_id="html_section",
        kind="table",
        note="DEM processing section (analysis-bound copy of the surface provenance record)",
    ) as artist:
        artist.add_channel("record", ProvenanceRef(source_path=SURFACE_RECORD_FILENAME))
        if copy_path.exists():
            payload = copy_path.read_bytes()
            record = SurfaceRecord.model_validate_json(payload)
            copy_sha = hashlib.sha256(payload).hexdigest()
            sidecar_sha = sidecar_path.read_text().strip() if sidecar_path.exists() else None
            body = "\n".join(
                [
                    _record_summary_html(record, copy_sha, sidecar_sha),
                    *(_stage_html(i, stage) for i, stage in enumerate(record.stages, start=1)),
                    _storage_fill_html(record),
                    _data_years_html(record),
                ]
            )
        else:
            body = (
                _heading("Surface record")
                + "\n"
                + _banner(
                    f"No surface record is bound to this analysis: {SURFACE_RECORD_FILENAME} was not found in the "
                    "analysis folder, so the DEM processing section has nothing to show."
                )
            )
    return emit_plot_with_sources(
        _wrap_page(analysis_id, _resolve_inline_css(report_cfg), body),
        output_path,
        source_paths,
        analysis_dir=analysis_dir,
        output_format="html",
        manifest_data={"renderer": "dem_processing", "surface_record_bound": copy_path.exists()},
        provenance=prov,
    )
