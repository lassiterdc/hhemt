"""DR-14's four report pages, comparing planned heads with an explicit base."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import xarray as xr
from plotly.subplots import make_subplots

from hhemt.adapters import registry
from hhemt.config.report import validate_model_selection_base
from hhemt.eda._dem_resolution import regrid_to_fine
from hhemt.exceptions import ProcessingError
from hhemt.report_renderers._figure_emission import emit_plot_with_sources
from hhemt.report_renderers._hydrology_panel import runoff_source_comparison_label
from hhemt.report_renderers._provenance import ProvenanceLog, ProvenanceRef
from hhemt.report_renderers.per_sim_conduit_flow import link_variable
from hhemt.report_renderers.sensitivity_benchmarking import _collect_rows
from hhemt.runoff import selected_runoff_source
from hhemt.scenario_records import all_members_for_reading_of
from hhemt.sensitivity_classes import CLASS_TABLE_NAME, read_class_table
from hhemt.surface.locator import SurfaceProducts, check_common_grid_id
from hhemt.utils import EXPERIMENT_TREE_NAME, open_store, resolve_experiment_tree

PAGES = ("run_matrix", "benchmarking", "hydraulic_comparison", "selection")
# Quantities are renderer contracts, not adapter keys. An absent declared group
# means absent physics, never a zero-valued result.
QUANTITIES = (
    ("peak_flood_depth", "max_flood_depth", "m"),
    ("conduit_flow", "max_flow", "m³/s"),
    ("conduit_flow", "max_over_full_flow", "ratio"),
    ("conduit_flow", "max_over_full_depth", "ratio"),
)


def pareto_mask(costs, errors):
    """Minimize cost and error; ties remain, strict improvement dominates."""
    return [
        not any(c <= cost and e <= error and (c < cost or e < error) for c, e in zip(costs, errors, strict=True))
        for cost, error in zip(costs, errors, strict=True)
    ]


def _table(headers, rows):
    def cell(value):
        return escape(str(value))

    return (
        "<table><thead><tr>"
        + "".join(f"<th>{cell(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table>"
    )


def _compute_config(member):
    cfg = member.cfg_analysis
    return ", ".join(
        f"{name}={getattr(cfg, name)}"
        for name in ("run_mode", "n_mpi_procs", "n_omp_threads", "n_gpus", "n_nodes", "hpc_ensemble_partition")
    )


def _identity(member_id, key, member):
    cfg = member._system.cfg_system
    return {
        "member": str(member_id),
        "adapter": key,
        "label": registry.descriptor(key).label,
        "resolution": cfg.target_dem_resolution,
        "SWMM_model": str(cfg.SWMM_model),
        "compute_config": _compute_config(member),
    }


def _field(tree, member_id, key, kind, variable, *, grid_id_for):
    group = registry.descriptor(key).consolidated_groups.get(kind)
    if group is None:
        return None
    path = f"/member_{member_id}{group}"
    try:
        ds = tree[path].ds
    except KeyError as exc:
        raise ProcessingError(operation="model_selection", reason=f"Missing declared group {path}") from exc
    if group.rpartition("/")[0].endswith("/surface"):
        # An unstamped group requires re-consolidation even if the comparison cannot resolve its grid.
        expected = grid_id_for(member_id) if "common_grid_id" in ds.attrs else ""
        check_common_grid_id(ds.attrs, expected, path, operation="model_selection")
    if kind == "conduit_flow":
        return link_variable(ds, variable)
    if variable not in ds:
        raise ProcessingError(operation="model_selection", reason=f"Missing quantity {path}/{variable}")
    return ds[variable]


def _rmse(base, test, *, epsg):
    """Align named network elements exactly; use the guarded kernel across grids."""
    if {"x", "y"}.issubset(base.dims) and not (base.x.equals(test.x) and base.y.equals(test.y)):
        # The configured base need not be the finer run. Evaluate on the fine
        # grid in either direction, retaining the requested base in disclosure.
        b_size = abs(float(base.x[1] - base.x[0]))
        t_size = abs(float(test.x[1] - test.x[0]))
        coarse, fine = (test, base) if t_size > b_size else (base, test)
        events = fine.event_iloc.values if "event_iloc" in fine.dims else [None]
        squares = []
        for event in events:
            c = coarse.sel(event_iloc=event) if event is not None else coarse
            f = fine.sel(event_iloc=event) if event is not None else fine
            a, b, _ = regrid_to_fine(c, f, horizontal_epsg=epsg)
            valid = np.isfinite(a) & np.isfinite(b)
            squares.append((float(np.square(a[valid] - b[valid]).sum()), int(valid.sum())))
        return float(np.sqrt(sum(s for s, _ in squares) / sum(n for _, n in squares)))
    base, test = xr.align(base, test, join="exact")
    a, b = np.asarray(base), np.asarray(test)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        raise ProcessingError(operation="model_selection", reason="Comparison has no finite common domain")
    return float(np.sqrt(np.mean(np.square(a[valid] - b[valid]))))


def comparison_rows(tree, table, members, base):
    """One result per planned head and quantity, with explicit absence reasons."""
    grid_ids: dict[str, str] = {}

    def grid_id_for(member_id: str) -> str:
        if member_id not in grid_ids:
            cfg = members[member_id]._system.cfg_system
            grid_ids[member_id] = SurfaceProducts.for_system(cfg).common_grid_id()
        return grid_ids[member_id]

    rows = []
    for pair in table.pairs:
        if pair.status != "head":
            continue
        member = members[pair.member_id]
        for kind, variable, unit in QUANTITIES:
            reference = _field(tree, base.head, base.adapter_key, kind, variable, grid_id_for=grid_id_for)
            candidate = _field(tree, pair.head, pair.adapter_key, kind, variable, grid_id_for=grid_id_for)
            row = {**_identity(pair.member_id, pair.adapter_key, member), "quantity": variable, "unit": unit}
            if reference is None or candidate is None:
                row.update(error=None, absence="Absent: quantity not declared by base or candidate adapter")
            else:
                row.update(
                    error=_rmse(reference, candidate, epsg=member._system.cfg_system.crs.horizontal_epsg), absence=""
                )
            rows.append(row)
    return rows


def _selection(comparisons, costs, js_mode, prov=None):
    # One point per head (adapter, resolution, SWMM file, compute config),
    # never four points merely because four quantities were compared.
    if prov is None:
        prov = ProvenanceLog()
    points = {}
    for row in comparisons:
        identity = (row["member"], row["adapter"])
        if identity not in points or (points[identity]["error"] is None and row["error"] is not None):
            points[identity] = row
    quantities = list(dict.fromkeys(r["quantity"] for r in points.values() if r["error"] is not None))
    has_absent = any(r["error"] is None for r in points.values())
    titles = quantities + (["No common declared quantity (not accuracy-ranked)"] if has_absent else [])
    fig = make_subplots(rows=max(1, len(titles)), cols=1, subplot_titles=titles)
    records = []
    for panel, quantity in enumerate(quantities + ([None] if has_absent else []), 1):
        selected = [
            r
            for r in points.values()
            if (r["error"] is None if quantity is None else r["error"] is not None and r["quantity"] == quantity)
        ]
        c = [costs[(r["member"], r["adapter"])]["compute_hours"] for r in selected]
        e = [r["error"] if r["error"] is not None else 0 for r in selected]
        frontier = pareto_mask(c, e) if quantity is not None else [False] * len(selected)
        for row, cost, error, efficient in zip(selected, c, e, frontier, strict=True):
            text = (
                f"{row['label']}; member {row['member']}; {row['resolution']} m; "
                f"{row['SWMM_model']}; {row['compute_config']}"
            )
            with prov.artist(axes_id=f"panel_{panel}", kind="scatter", note=text) as artist:
                artist.add_channel("data", ProvenanceRef(source_path=EXPERIMENT_TREE_NAME))
                fig.add_trace(
                    go.Scatter(
                        x=[cost],
                        y=[error],
                        mode="markers",
                        name=text,
                        marker={"symbol": "diamond" if efficient else "circle", "size": 12 if efficient else 8},
                        hovertemplate=text + "<br>cost=%{x} device-hours<br>RMSE=%{y}<extra></extra>",
                    ),
                    row=panel,
                    col=1,
                )
            records.append({**row, "compute_hours": cost, "pareto": efficient})
        fig.update_xaxes(title_text="Compute cost (device-hours; each shared run counted once at its head)", row=panel)
        fig.update_yaxes(title_text="RMSE" if quantity is not None else "Accuracy absent", row=panel)
        if quantity is None:
            fig.update_yaxes(tickvals=[0], ticktext=["absent"], row=panel)
    fig.update_layout(height=max(400, 320 * len(titles)), showlegend=False)
    return pio.to_html(fig, full_html=False, include_plotlyjs=js_mode), records


def hydrology_difference_label(table, members, base) -> str:
    """The hydrology-difference label for the runs one page compares: the base head and every planned head (DR-10).

    Each run's source is the ``runoff_source`` of its member's analysis config, the value its consolidated store
    root records. ``""`` when the compared runs share one source.
    """
    compared = {base.head, *(p.member_id for p in table.pairs if p.status == "head")}
    return runoff_source_comparison_label(
        selected_runoff_source(members[member_id].cfg_analysis) for member_id in compared
    )


def render(analysis, report_cfg, output_path, **kwargs):
    """Render the page named by its canonical output stem (uniform renderer API)."""
    output_path = Path(output_path)
    page = output_path.stem.removeprefix("model_selection__")
    if page not in PAGES:
        raise ValueError(f"Unknown model-selection page {page!r}; expected {PAGES}")
    root = Path(analysis.analysis_paths.analysis_dir)
    prov = ProvenanceLog()
    sensitivity = analysis.sensitivity
    table = getattr(sensitivity, "class_table", None) or read_class_table(root)
    if table is None:
        raise ProcessingError(operation="model_selection", reason=f"Missing {CLASS_TABLE_NAME}")
    base = validate_model_selection_base(report_cfg, table)
    if base is None:
        raise ValueError("model_selection must be selected in report.reporting_set")
    members = {str(mid): member for mid, member in all_members_for_reading_of(sensitivity).items()}
    sources = [root / CLASS_TABLE_NAME, Path(analysis.analysis_config_yaml)]
    requested_base = report_cfg.model_selection
    base_text = (
        f"Base: member {requested_base.base_member_id}, adapter {requested_base.base_adapter_key}, "
        f"resolved head {base.head}."
    )
    difference_label = hydrology_difference_label(table, members, base)
    metadata = {
        "page": page,
        "base_member": requested_base.base_member_id,
        "base_adapter": requested_base.base_adapter_key,
        "base_head": base.head,
        "hydrology_difference": bool(difference_label),
    }
    if page == "run_matrix":
        body = _table(
            ("Member", "Adapter", "Status", "Head", "Reason"),
            [(p.member_id, p.adapter_key, p.status, p.head or "", p.reason) for p in table.pairs],
        )
        metadata["pairs"] = len(table.pairs)
    else:
        performance, perf_sources = _collect_rows(analysis, "performance.Total")
        sources.extend(perf_sources)
        costs = {}
        for row in performance:
            member_id, key = str(row["sa_id"]), row["adapter_key"]
            cfg = members[member_id].cfg_analysis
            devices = cfg.n_gpus if cfg.run_mode == "gpu" else cfg.n_mpi_procs * cfg.n_omp_threads
            cost = costs.setdefault((member_id, key), {"wall_seconds": 0.0, "compute_hours": 0.0})
            cost["wall_seconds"] += row["value"]
            cost["compute_hours"] += row["value"] * devices / 3600
        missing = [
            (p.member_id, p.adapter_key)
            for p in table.pairs
            if p.status == "head" and (p.member_id, p.adapter_key) not in costs
        ]
        if missing:
            raise ProcessingError(operation="model_selection", reason=f"Missing planned run costs: {missing}")
        if page == "benchmarking":
            body = _table(
                ("Member", "Adapter", "Wall time (s)", "Compute cost (device-hours)"),
                [(mid, key, c["wall_seconds"], c["compute_hours"]) for (mid, key), c in costs.items()],
            )
        else:
            tree_path = resolve_experiment_tree(root)
            if tree_path is None:
                raise ProcessingError(operation="model_selection", reason="Missing consolidated sensitivity tree")
            sources.append(tree_path)
            tree = open_store(str(tree_path))
            try:
                comparisons = comparison_rows(tree, table, members, base)
            finally:
                tree.close()
            if page == "hydraulic_comparison":
                body = _table(
                    ("Member", "Adapter", "Quantity", "RMSE", "Units", "Absence"),
                    [
                        (r["member"], r["adapter"], r["quantity"], r["error"], r["unit"], r["absence"])
                        for r in comparisons
                    ],
                )
            else:
                body, points = _selection(comparisons, costs, report_cfg.interactive.plotly_js_mode, prov)
                metadata["points"] = points
                metadata["data_point_count"] = len(points)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.4em}"
        "</style></head><body>"
        + f"<h1>Model selection: {escape(page.replace('_', ' '))}</h1>"
        + f"<p>{escape(base_text)}</p>"
        + (f"<p><strong>{escape(difference_label)}</strong></p>" if difference_label else "")
        + body
        + "<p>Accuracy is a difference from the configured base, not ground truth. "
        "Coarser rasters are compared on the finer grid with the guarded DEM-resolution kernel. "
        "Diamonds mark points not dominated in both cost and error within the same quantity; "
        "absent quantities are not zero error and are not accuracy-ranked.</p></body></html>"
    )
    return emit_plot_with_sources(
        html,
        output_path,
        list(dict.fromkeys(sources)),
        root,
        output_format="html",
        manifest_data=metadata,
        provenance=prov,
    )
