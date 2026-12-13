"""Per-sim renderer: two-panel SWMM conduit flow figure (max-over-full-flow + peak-flow).

Dispatches per `_get_enabled_model_types()` so SWMM-only fixtures pick the
SWMM-only link summary and TRITON-only fixtures emit a model-type-skip
placeholder figure (R6 / Phase 3).
"""

from __future__ import annotations

import html
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import swmmio
from plotly.subplots import make_subplots

from hhemt import units
from hhemt.config.viz_vocabulary import VminVmaxStrategy
from hhemt.figure_panels import (
    WATERSHED_LEGEND_GROUP,
    WATERSHED_LEGEND_LABEL,
    watershed_legend_marker,
)
from hhemt.report_renderers.system_overview import _draw_static_subplot_label, _resolve_inp_sources

if TYPE_CHECKING:
    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.config.report import report_config
    from hhemt.config.static_plots import StaticPlotBaseConfig


def event_hydraulics_inp(analysis, event_iloc) -> Path:
    """The hydraulics (else combined) ``.inp`` that carries an event's conduit geometry.

    A live scenario answers from its own scenario paths, as before. A removed scenario (record pending or done) has
    no directory and no log, and building its processing object would re-create directories, so it answers with
    the prepared ``.inp`` the removal kept beside the records (``_resolve_inp_sources``); every scenario of an
    analysis shares one network, so the geometry is the same.
    """
    from hhemt.scenario import compute_event_id_slug
    from hhemt.scenario_records import event_is_removed

    evt = compute_event_id_slug(analysis._retrieve_weather_indexer_using_integer_index(event_iloc))
    if event_is_removed(analysis.analysis_paths.analysis_dir, evt):
        return Path(_resolve_inp_sources(analysis)[1])
    proc = analysis._retrieve_sim_run_processing_object(event_iloc)
    return Path(getattr(proc.scen_paths, "swmm_hydraulics_inp", None) or proc.scen_paths.swmm_full_inp)


def render(
    analysis: TRITONSWMM_analysis,
    report_cfg: report_config,
    output_path: Path,
    *,
    event_iloc: int,
    model_type: str | None = None,
    static_cfg: StaticPlotBaseConfig | None = None,
    **kwargs,
) -> Path:
    """Render the two-panel conduit flow figure for one event_iloc.

    When ``static_cfg`` is provided (publication static-plots path, ADR-8) the
    matplotlib branch is FORCED (publication is matplotlib-only per ADR-3) and
    the figure geometry, the two panel colormaps (utilization + peak-flow), the
    peak-flow colorbar upper bound, base typography, and emit format are driven
    by the ConduitFlowStaticConfig rather than report_cfg. ``static_cfg=None``
    (the report path) is byte-unchanged. ``**kwargs`` tolerates
    dispatcher-passed keywords this renderer does not consume.
    """
    from hhemt.report_renderers._figure_emission import (
        add_panel_label,
        emit_plot_with_sources,
        per_sim_map_ticks,
    )
    from hhemt.report_renderers._model_arms import resolve_arm_group
    from hhemt.report_renderers._provenance import ProvenanceLog
    from hhemt.report_renderers.system_overview import _apply_rcparams

    _apply_rcparams(report_cfg)
    cfg = report_cfg.per_sim.conduit_flow
    prov = ProvenanceLog()

    static_backend = getattr(
        getattr(report_cfg, "interactive", None),
        "static_backend",
        "plotly",
    )
    # Publication path (ADR-3): static_cfg FORCES the matplotlib branch regardless
    # of report_cfg.interactive.static_backend (static plots are matplotlib-only).
    # Model-type dispatch via the single-source arm matrix (_model_arms), which
    # replaces a coupled-wins if/elif chain. The chain's `elif` was unreachable
    # whenever the coupled arm was enabled, so a three-model analysis rendered
    # the coupled arm and silently dropped the standalone-SWMM conduits.
    # model_type=None reproduces the retired behaviour exactly (first arm in
    # MODEL_ORDER, which is "tritonswmm"); the composite page passes an explicit
    # arm so every applicable arm is rendered. Resolved ABOVE the use_plotly
    # dispatch so `link_group` is in scope for the plotly branch (S6 ordering
    # requirement); the lookup is pure.
    enabled = analysis._get_enabled_model_types()
    link_group = resolve_arm_group("conduit_flow", enabled, model_type=model_type)
    if link_group is None:
        return _emit_model_type_skip_placeholder(
            output_path,
            "conduit_flow not applicable for triton-only analyses",
            report_cfg.figure_defaults.savefig_dpi,
        )

    use_plotly = False if static_cfg is not None else (static_backend == "plotly")
    if use_plotly:
        return _render_plotly_branch(
            analysis,
            report_cfg,
            output_path,
            event_iloc=event_iloc,
            link_group=link_group,
            prov=prov,
        )

    # Apply the publication base typography (font_family + a base size) so the
    # publication font fields are not silently inert. Full per-element FontTarget
    # threading is routed to the post-static-plots follow-up (the _core
    # extraction); parity with system_overview's Phase 2 branch. report-mode
    # (static_cfg is None) is unchanged.
    if static_cfg is not None:
        from hhemt.config.viz_vocabulary import FontTarget

        plt.rcParams["font.family"] = static_cfg.font_family
        plt.rcParams["font.size"] = static_cfg.font_sizes[FontTarget.axis_label]

    # Read from the consolidated analysis DataTree. The link group carries
    # `max_over_full_flow`, `max_flow`, and `link_id` for every event_iloc.
    link_summary_path = analysis.analysis_paths.analysis_datatree_zarr
    # Consumer-side defense-in-depth (R6): a partial-completion render soft-skips
    # with a VISIBLE labeled placeholder (which still writes output_path) rather
    # than raising an opaque missing-output rule failure (Gotcha 39).
    try:
        tree = analysis.process.open_datatree()
    except (ValueError, FileNotFoundError):
        return _emit_model_type_skip_placeholder(
            output_path,
            "conduit_flow: consolidated DataTree not available for this event",
            report_cfg.figure_defaults.savefig_dpi,
        )
    if link_group not in tree.groups:
        raise AssertionError(f"consolidated tree missing expected group {link_group}; available: {sorted(tree.groups)}")
    ds_links = tree[link_group].to_dataset()
    max_over_full, max_over_full_name, max_over_full_attrs = link_variable_values(
        ds_links, "max_over_full_flow", event_iloc
    )
    peak_flow, peak_flow_name, peak_flow_attrs = link_variable_values(ds_links, "max_flow", event_iloc)
    link_ids = ds_links["link_id"].values

    # Conduit geometry from swmmio. Use the HYDRAULICS .inp (which carries
    # [CONDUITS] + [COORDINATES] sections); the prior version of this code read
    # `swmm_hydro_inp` which is the hydrology-only variant (no [CONDUITS]) and
    # produced a blank figure (iter-2 user feedback 2026-04-27).
    inp_path = event_hydraulics_inp(analysis, event_iloc)
    model = swmmio.Model(str(inp_path))
    coords_df = model.inp.coordinates
    conduits_df = model.inp.conduits
    coords_by_id: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for row in conduits_df.itertuples():
        if row.InletNode in coords_df.index and row.OutletNode in coords_df.index:
            p_in = (
                float(coords_df.at[row.InletNode, "X"]),
                float(coords_df.at[row.InletNode, "Y"]),
            )
            p_out = (
                float(coords_df.at[row.OutletNode, "X"]),
                float(coords_df.at[row.OutletNode, "Y"]),
            )
            coords_by_id[str(row.Index)] = (p_in, p_out)

    # Subiteration 9.2 C6/C7 — switched from 2-column (utilization + peak)
    # layout to 3-column matching `per_sim_peak_flood_depth.py`: utilization
    # map | peak-flow map | Event hydrology stack on the right. Reuse the
    # shared `_hydrology_panel.draw_event_hydrology_panel` helper.
    from hhemt.report_renderers._hydrology_panel import (
        draw_event_hydrology_panel,
        load_event_hydrology_data,
    )

    weather_event_indexers = analysis._retrieve_weather_indexer_using_integer_index(event_iloc)
    # FORCING-READ: render-hydrology
    weather_path = Path(analysis.cfg_analysis.weather_timeseries)
    # PATH-ONLY resolution: the free function never instantiates a
    # TRITONSWMM_scenario (whose constructor mkdirs processed/ swmm/ out_swmm/) and
    # creates no directory -- required because this render path runs under the
    # provenance audit. It is NOT read-free: on the no-CSV branch it opens
    # weather_path itself for the axis endpoints. That is audit-safe here ONLY because
    # weather_path is already in this renderer's source_paths for the
    # load_event_hydrology_data call below -- a caller that does not declare it would
    # trip the audit's actual-reads-subset-declared assertion.
    from hhemt.scenario import resolve_event_window

    hydro_data = load_event_hydrology_data(
        weather_path,
        analysis.cfg_analysis,
        weather_event_indexers,
        window=resolve_event_window(
            analysis.cfg_analysis,
            weather_event_indexers,
            cache=analysis.__dict__.setdefault("_event_window_cache", {}),
        ),
    )

    # Subiteration 9.4 C7-parity-2 — load DEM bounds (same source peak_flood_depth
    # uses) so map_aspect, fig_width, set_xlim, set_ylim, and ticks all match.
    # This is the root cause of inter-figure popping: peak_flood_depth uses
    # `fig_width = h * (2 * map_aspect * 1.02 + 1.0)` from `da.rio.bounds()`,
    # while conduit_flow previously hardcoded `map_aspect = 1.0`. For non-square
    # DEMs (synth fixture is 150m × 300m → map_aspect=0.5), the two figures had
    # different overall widths and panels popped between toggles.
    import rioxarray as rxr  # noqa: PLC0415

    sys_paths = analysis._system.sys_paths
    _dem_bounds_da = rxr.open_rasterio(sys_paths.dem_processed).squeeze()
    map_bounds = (
        _dem_bounds_da.rio.bounds()
        if _dem_bounds_da.rio.crs is not None
        else (
            float(_dem_bounds_da.x.min()),
            float(_dem_bounds_da.y.min()),
            float(_dem_bounds_da.x.max()),
            float(_dem_bounds_da.y.max()),
        )
    )
    map_aspect = (map_bounds[2] - map_bounds[0]) / max(map_bounds[3] - map_bounds[1], 1e-9)
    # Subiteration 9.4 — pin h to peak_flood_depth's value (cfg.figsize_inches
    # diverges between the two renderers; using cfg here would break parity).
    map_cfg = report_cfg.per_sim.map
    if static_cfg is not None:
        # Publication exact dimensions (data-viz OE-1): the user owns the figure
        # size via figure_width/height_inches; bypass the report aspect-math width
        # derivation (parity with system_overview's Phase 2 branch).
        fig_width = static_cfg.figure_width_inches
        h = static_cfg.figure_height_inches
    else:
        h = float(report_cfg.per_sim.peak_flood_depth.figsize_inches[1])
        fig_width = h * (2 * map_aspect * map_cfg.fig_width_panel_pad + 1.0)  # exactly matches peak_flood_depth
    fig = plt.figure(figsize=(fig_width, h), layout="constrained")
    outer = fig.add_gridspec(1, 3, width_ratios=list(map_cfg.outer_width_ratios), wspace=map_cfg.outer_wspace)
    _MAP_TO_CBAR_HEIGHT_RATIO = map_cfg.map_to_cbar_height_ratio
    gs_util = outer[0, 0].subgridspec(2, 1, height_ratios=[_MAP_TO_CBAR_HEIGHT_RATIO, 1])
    gs_peak = outer[0, 1].subgridspec(2, 1, height_ratios=[_MAP_TO_CBAR_HEIGHT_RATIO, 1])
    gs_util_cbar = gs_util[1, 0].subgridspec(1, 3, width_ratios=list(map_cfg.cbar_inner_width_ratios))
    gs_peak_cbar = gs_peak[1, 0].subgridspec(1, 3, width_ratios=list(map_cfg.cbar_inner_width_ratios))
    gs_hydro_outer = outer[0, 2].subgridspec(
        2,
        1,
        height_ratios=[_MAP_TO_CBAR_HEIGHT_RATIO, 1],
    )
    gs_hydro_inner = gs_hydro_outer[0, 0].subgridspec(2, 1, height_ratios=[1, 1])
    ax1 = fig.add_subplot(gs_util[0, 0])
    _draw_static_subplot_label(ax1, static_cfg)
    cax_util = fig.add_subplot(gs_util_cbar[0, 1])
    ax2 = fig.add_subplot(gs_peak[0, 0], sharex=ax1, sharey=ax1)
    cax_peak = fig.add_subplot(gs_peak_cbar[0, 1])
    ax_rain = fig.add_subplot(gs_hydro_inner[0, 0])
    ax_bc = fig.add_subplot(gs_hydro_inner[1, 0], sharex=ax_rain)

    # Relpaths against analysis_dir for provenance-record portability.
    analysis_root = str(Path(analysis.analysis_paths.analysis_dir).resolve())
    link_summary_rel = os.path.relpath(
        str(Path(link_summary_path).resolve()),
        analysis_root,
    )
    inp_rel = os.path.relpath(str(inp_path.resolve()), analysis_root)
    weather_rel = os.path.relpath(
        str(Path(weather_path).resolve()),
        analysis_root,
    )

    # Two-colormap design (iter-2 user feedback): non-overlapping single-color
    # gradations — Blues for utilization (cool / "filling up"), Reds for peak
    # flow magnitude (warm / "intensity"). `cfg.cmap` from report_config is
    # used as a fallback if user has overridden via YAML. Publication mode
    # (static_cfg) overrides both cmaps + the peak-flow upper bound; the
    # utilization range stays hardcoded [0, 1] in both modes (FQ2 two-colorbar
    # design — utilization is intrinsically a fraction).
    UTILIZATION_CMAP = static_cfg.utilization_cmap if static_cfg is not None else map_cfg.utilization_cmap
    PEAK_FLOW_CMAP = static_cfg.peak_flow_cmap if static_cfg is not None else map_cfg.peak_flow_cmap
    if peak_flow is None:
        peak_flow_vmax = 1.0  # unused: the peak-flow panel renders as not available
    elif static_cfg is not None:
        if static_cfg.peak_flow_vmax is not None:
            peak_flow_vmax = float(static_cfg.peak_flow_vmax)
        elif static_cfg.vmin_vmax_strategy == VminVmaxStrategy.quantile and static_cfg.vmax_quantile is not None:
            # `vmin_vmax_strategy="quantile"`: the colour bar's upper bound is the
            # `vmax_quantile` of the peak flows, clipping top-end outliers. The default
            # `absolute` keeps the maximum.
            peak_flow_vmax = float(np.nanquantile(np.asarray(peak_flow, dtype=float), static_cfg.vmax_quantile) or 1.0)
        else:
            peak_flow_vmax = float(peak_flow.max() or 1.0)
    else:
        peak_flow_vmax = _shared_peak_flow_vmax(analysis, cfg) or _resolve_peak_flow_vmax(peak_flow, cfg)
    panels = [
        (
            ax1,
            cax_util,
            max_over_full,
            max_over_full_name,
            max_over_full_attrs,
            "max / full flow",
            0.0,
            1.0,
            UTILIZATION_CMAP,
            "ax_utilization",
        ),
        (
            ax2,
            cax_peak,
            peak_flow,
            peak_flow_name,
            peak_flow_attrs,
            units.flow_axis_label(),
            (float(cfg.vmin) if cfg.vmin is not None else 0.0),
            peak_flow_vmax,
            PEAK_FLOW_CMAP,
            "ax_peak_flow",
        ),
    ]
    for ax, cax, values, var_name, var_attrs, label, vmin, vmax, cmap_name, axes_id in panels:
        if values is None:
            _draw_not_available(ax, cax, label)
            continue
        cmap = plt.get_cmap(cmap_name)
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        # Draw EVERY conduit, regardless of whether it has a value in the
        # link summary (iter-2 user feedback: zero-flow conduits should still
        # show their black outline + colormap-zero fill). Iterate over the
        # geometry so missing-from-summary conduits still appear.
        values_by_id = dict(zip(link_ids, values, strict=True))
        for lid, ((x1, y1), (x2, y2)) in coords_by_id.items():
            val = float(values_by_id.get(lid, 0.0))
            with prov.artist(
                axes_id=axes_id,
                kind="line2d",
                note=f"conduit {lid}",
            ) as a:
                a.add_swmm_channel(
                    "x",
                    swmm_inp=inp_rel,
                    kind="conduit_coords",
                    link_id=str(lid),
                )
                a.add_swmm_channel(
                    "y",
                    swmm_inp=inp_rel,
                    kind="conduit_coords",
                    link_id=str(lid),
                )
                a.add_channel(
                    "color",
                    _link_summary_ref(
                        link_summary_rel,
                        var_name,
                        var_attrs,
                        lid,
                        event_iloc,
                    ),
                    cmap=cmap_name,
                    vmin=vmin,
                    vmax=vmax,
                )
                # Black boundary underneath (iter-2 user feedback) — slightly
                # wider than the colored line for a thin black outline.
                ax.plot(
                    [x1, x2],
                    [y1, y2],
                    color=map_cfg.conduit_outline_color,
                    linewidth=map_cfg.conduit_outline_width,
                    solid_capstyle="round",
                    zorder=2,
                )
                ax.plot(
                    [x1, x2],
                    [y1, y2],
                    color=cmap(norm(val)),
                    linewidth=map_cfg.conduit_value_width,
                    solid_capstyle="round",
                    zorder=3,
                )
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(label)
        ax.set_aspect("equal")
        ax.set_title(label)

    # C7 — middle peak-flow panel shares y with the utilization panel; hide
    # redundant y-tick labels and ylabel so the gap collapses (matches
    # peak_flood_depth.py C8 fix).
    ax2.tick_params(axis="y", labelleft=False)
    ax2.set_ylabel("")
    from hhemt.config.report import resolve_target_crs

    target_crs = resolve_target_crs(analysis, report_cfg)
    crs = target_crs.to_epsg()
    ax1.set_xlabel(units.easting_axis_label(crs), fontsize=map_cfg.axis_label_fontsize)
    ax1.set_ylabel(units.northing_axis_label(crs), fontsize=map_cfg.axis_label_fontsize)
    ax2.set_xlabel(units.easting_axis_label(crs), fontsize=map_cfg.axis_label_fontsize)
    ax1.tick_params(axis="both", labelsize=map_cfg.tick_labelsize)
    ax2.tick_params(axis="both", labelsize=map_cfg.tick_labelsize)
    # Subiteration 9.4 — explicit shared lims (matches peak_flood_depth's
    # da.rio.bounds()-derived auto-range so x/y ticks align between toggles).
    _xticks, _yticks = per_sim_map_ticks(map_bounds)
    for ax in (ax1, ax2):
        ax.set_xticks(_xticks)
        ax.set_yticks(_yticks)
        # Re-apply lims AFTER set_xticks (matplotlib expands lims to fit ticks).
        ax.set_xlim(map_bounds[0], map_bounds[2])
        ax.set_ylim(map_bounds[1], map_bounds[3])

    # Subiteration 9.4 — TRITON watershed boundary overlay (thin black solid),
    # matching peak_flood_depth's overlay so both per-sim figures show the
    # same domain context.
    import geopandas as gpd  # noqa: PLC0415

    from hhemt.report_renderers._provenance import ProvenanceRef

    watershed_shp = analysis._system.cfg_system.watershed_gis_polygon
    watershed_rel = os.path.relpath(str(Path(watershed_shp).resolve()), analysis_root)
    watershed_gdf = gpd.read_file(watershed_shp)
    with prov.artist(
        axes_id="ax_overview",
        kind="line",
        note="watershed boundary overlay",
    ) as a:
        a.add_channel("geometry", ProvenanceRef(source_path=watershed_rel))
        for ax in (ax1, ax2):
            if watershed_gdf.crs is not None and _dem_bounds_da.rio.crs is not None:
                watershed_gdf.to_crs(_dem_bounds_da.rio.crs).boundary.plot(
                    ax=ax,
                    color=map_cfg.watershed_overlay_color,
                    linewidth=map_cfg.watershed_overlay_width,
                )
            else:
                watershed_gdf.boundary.plot(
                    ax=ax,
                    color=map_cfg.watershed_overlay_color,
                    linewidth=map_cfg.watershed_overlay_width,
                )

    # C6 — Event hydrology panel on the right (delegated to shared helper).
    draw_event_hydrology_panel(
        ax_rain,
        ax_bc,
        hydro_data=hydro_data,
        weather_rel_path=weather_rel,
        event_iloc=event_iloc,
        cfg_analysis=analysis.cfg_analysis,
        panel_cfg=report_cfg.per_sim.hydrology_panel,
        prov=prov,
    )

    # A4 — panel labels
    add_panel_label(ax1, "(a)")
    add_panel_label(ax2, "(b)")
    add_panel_label(ax_rain, "(c)")

    source_paths: list[Path] = [
        Path(link_summary_path),
        inp_path,
        Path(weather_path),
        Path(sys_paths.dem_processed),
        Path(watershed_shp),
    ]
    return emit_plot_with_sources(
        fig,
        output_path,
        source_paths,
        analysis_dir=analysis.analysis_paths.analysis_dir,
        dpi=(static_cfg.savefig_dpi if static_cfg is not None else report_cfg.figure_defaults.savefig_dpi),
        output_format=(
            static_cfg.output_format if static_cfg is not None else ("svg" if output_path.suffix == ".svg" else "png")
        ),
        bbox_inches_tight=(static_cfg.bbox_inches_tight if static_cfg is not None else True),
        emit_preview=(static_cfg is None),
        provenance=prov,
    )


def link_variable(ds_links, name):
    """The link-summary variable ``name``, or None when the summary does not carry it.

    A solver that does not report a quantity leaves its variable absent; both the per-sim
    conduit-flow renderer and the model-selection comparison read through this one helper so
    that absence is reported as not available and never raised as a KeyError.
    """
    return ds_links[name] if name in ds_links else None


def link_variable_values(ds_links, name, event_iloc):
    """``(values, name, attrs)`` of ``name`` at ``event_iloc``; ``(None, None, {})`` when absent."""
    da = link_variable(ds_links, name)
    if da is None:
        return None, None, {}
    da = da.sel(event_iloc=event_iloc)
    return da.values, da.name, dict(da.attrs)


def _draw_not_available(ax, cax, label: str) -> None:
    """Labelled placeholder for a panel whose variable the link summary does not carry."""
    ax.set_title(label)
    ax.text(0.5, 0.5, "not available", ha="center", va="center", transform=ax.transAxes, color="#555555")
    cax.axis("off")


def _shared_peak_flow_vmax(analysis, cfg, model_types=None) -> float | None:
    """Cross-ARM and cross-EVENT vmax for the peak-flow colourbar.

    The sibling depth/WSE resolvers in per_sim_peak_flood_depth have been
    cross-EVENT since iter-15/iter-19; peak flow never had one, so its colourbar
    was per-figure. That was survivable while one conduit figure existed per
    event and invisible while only one arm was rendered. It is neither once the
    composite page places the TRITON-SWMM and standalone-SWMM conduit panels
    adjacent in one scroll.

    Returns None when no arm exposes a usable summary, so the caller falls back
    to the per-figure `_resolve_peak_flow_vmax` and behaviour degrades to the
    historical form rather than to an exception. An explicit `cfg.vmax` still
    wins at the call site -- this resolver is consulted only when it is unset.
    """
    from hhemt.report_renderers._model_arms import groups_for

    if cfg.vmax is not None:
        return float(cfg.vmax)
    enabled = analysis._get_enabled_model_types()
    try:
        tree = analysis.process.open_datatree()
    except (ValueError, FileNotFoundError):
        return None
    groups = [g for g in groups_for("conduit_flow", model_types or enabled) if g in tree.groups]
    if not groups:
        return None
    collected: list[np.ndarray] = []
    for _group in groups:
        ds_links = tree[_group].to_dataset()
        if link_variable(ds_links, "max_flow") is None:
            continue
        for _ev in analysis.df_sims.index:
            try:
                vals = ds_links["max_flow"].sel(event_iloc=int(_ev)).values
            except KeyError:
                continue
            if hasattr(vals, "compute"):
                vals = vals.compute()
            finite = vals[np.isfinite(vals)]
            if finite.size > 0:
                collected.append(finite)
    if not collected:
        return None
    combined = np.concatenate(collected)
    if cfg.vmax_quantile is not None:
        q = float(np.nanquantile(combined, cfg.vmax_quantile))
        if np.isfinite(q) and q > 0.0:
            return q
    m = float(np.nanmax(combined))
    return m if np.isfinite(m) and m > 0.0 else None


def _resolve_peak_flow_vmax(peak_flow: np.ndarray, cfg) -> float:
    """Resolve the colorbar upper bound for the peak-flow panel.

    Precedence: explicit `cfg.vmax` wins; otherwise `np.nanquantile(peak_flow,
    cfg.vmax_quantile)` when `vmax_quantile` is set; otherwise the absolute
    max (legacy fallback). Returns 1.0 when peak_flow is all-NaN or empty.
    """
    if cfg.vmax is not None:
        return float(cfg.vmax)
    if cfg.vmax_quantile is not None:
        try:
            q = float(np.nanquantile(peak_flow, cfg.vmax_quantile))
        except (ValueError, TypeError):
            q = float("nan")
        if np.isfinite(q) and q > 0.0:
            return q
    return float(peak_flow.max() or 1.0)


def _link_summary_ref(source_rel: str, var_name, var_attrs, link_id, event_iloc):
    """Build a `ProvenanceRef` for a link-summary variable / link / event row."""
    from hhemt.report_renderers._provenance import ProvenanceRef

    return ProvenanceRef(
        source_path=source_rel,
        variable=str(var_name) if var_name is not None else None,
        attrs=dict(var_attrs),
        selection={"link_id": str(link_id), "event_iloc": int(event_iloc)},
    )


def _emit_model_type_skip_placeholder(
    output_path: Path,
    message: str,
    dpi: int,
) -> Path:
    """Centered-text placeholder explaining a model-type skip (Gotcha 5).

    Keeps the Snakemake rule output present so the DAG does not fail, while
    making the inapplicability visible in the report. Format-aware: the plotly
    report branch owns an ``.html`` ``output_path`` (matplotlib cannot save
    ``.html``), so an ``.html`` target emits a self-contained HTML document and
    every other suffix (``.png``/``.svg``/... — the matplotlib/publication path)
    keeps the matplotlib centered-text figure. This is a module-private
    degenerate-case emitter, so it persists via ``Path.write_text`` /
    ``Figure.savefig`` directly (trusted by test_figure_save_discipline.py) and
    declares no data source (a skip figure has none).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".html":
        safe = html.escape(message)
        output_path.write_text(
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            f"<title>{safe}</title></head>"
            '<body style="margin:0;height:100vh;display:flex;'
            "align-items:center;justify-content:center;"
            'font-family:system-ui,-apple-system,sans-serif;">'
            f'<div style="max-width:80%;text-align:center;color:#555;'
            f'font-size:1rem;line-height:1.4;">{safe}</div>'
            "</body></html>\n",
            encoding="utf-8",
        )
        return output_path
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, wrap=True)
    ax.axis("off")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _build_conduit_flow_figure(
    analysis,
    report_cfg,
    output_path: Path,
    *,
    event_iloc: int,
    link_group: str,
    prov,
):
    """Figure-construction half of `_render_plotly_branch`, extracted verbatim so a
    test can obtain the `go.Figure` before HTML serialization. On the normal path
    returns `(fig, plotly_config, link_summary_path, inp_path, weather_path,
    sys_paths, watershed_shp, max_over_full, peak_flow, coords_by_id, N_BINS)`.
    On the model-type-skip path it returns the placeholder `Path` early (original
    control flow preserved).
    """
    import geopandas as gpd
    import rioxarray as rxr
    from matplotlib.colors import Normalize as _MplNormalize

    # Side-effect import: registers `triton_journal` Plotly template.
    from hhemt.report_renderers import _plotly_theme  # noqa: F401
    from hhemt.report_renderers._figure_emission import (
        PER_SIM_FIG_H_PX,
        PER_SIM_FIG_W_PX,
        PER_SIM_HSPACE,
        PER_SIM_TOP_MARGIN_PX,
        apply_per_sim_map_axes,
        per_sim_bottom_margin_px,
        per_sim_colorbar,
        per_sim_plot_area_h_px,
    )
    from hhemt.report_renderers._hydrology_panel import (
        draw_event_hydrology_panel_plotly,
        load_event_hydrology_data,
    )
    from hhemt.report_renderers._map_bounds import (
        compute_padded_square_bounds,
    )
    from hhemt.report_renderers._provenance import ProvenanceRef
    from hhemt.report_renderers.system_overview import (
        _resolve_inp_sources,
    )

    cfg = report_cfg.per_sim.conduit_flow
    map_cfg = report_cfg.per_sim.map

    # Model-type dispatch removed: `link_group` is now a REQUIRED keyword
    # parameter, mirroring `_build_peak_flood_depth_figure`'s long-standing
    # `triton_group`. The caller resolves the arm from the _model_arms matrix,
    # which is what lets the composite page call this seam once per applicable
    # arm instead of once per event.

    # ---- Data prep ------------------------------------------------------
    link_summary_path = analysis.analysis_paths.analysis_datatree_zarr
    # Consumer-side defense-in-depth (R6): mirror the model-type-skip early
    # return above (this builder is Path-polymorphic and `_render_plotly_branch`
    # already handles a returned placeholder Path). A partial-completion render
    # soft-skips with a VISIBLE labeled placeholder rather than raising an opaque
    # missing-output rule failure (Gotcha 39).
    try:
        tree = analysis.process.open_datatree()
    except (ValueError, FileNotFoundError):
        return _emit_model_type_skip_placeholder(
            output_path,
            "conduit_flow: consolidated DataTree not available for this event",
            report_cfg.figure_defaults.savefig_dpi,
        )
    if link_group not in tree.groups:
        raise AssertionError(f"consolidated tree missing expected group {link_group}; available: {sorted(tree.groups)}")
    ds_links = tree[link_group].to_dataset()
    max_over_full, max_over_full_name, max_over_full_attrs = link_variable_values(
        ds_links, "max_over_full_flow", event_iloc
    )
    peak_flow, peak_flow_name, peak_flow_attrs = link_variable_values(ds_links, "max_flow", event_iloc)
    link_ids = ds_links["link_id"].values

    inp_path = event_hydraulics_inp(analysis, event_iloc)
    model = swmmio.Model(str(inp_path))
    coords_df = model.inp.coordinates
    conduits_df = model.inp.conduits
    coords_by_id: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for row in conduits_df.itertuples():
        if row.InletNode in coords_df.index and row.OutletNode in coords_df.index:
            p_in = (
                float(coords_df.at[row.InletNode, "X"]),
                float(coords_df.at[row.InletNode, "Y"]),
            )
            p_out = (
                float(coords_df.at[row.OutletNode, "X"]),
                float(coords_df.at[row.OutletNode, "Y"]),
            )
            coords_by_id[str(row.Index)] = (p_in, p_out)

    weather_event_indexers = analysis._retrieve_weather_indexer_using_integer_index(event_iloc)
    # FORCING-READ: render-hydrology
    weather_path = Path(analysis.cfg_analysis.weather_timeseries)
    # PATH-ONLY resolution: the free function never instantiates a
    # TRITONSWMM_scenario (whose constructor mkdirs processed/ swmm/ out_swmm/) and
    # creates no directory -- required because this render path runs under the
    # provenance audit. It is NOT read-free: on the no-CSV branch it opens
    # weather_path itself for the axis endpoints. That is audit-safe here ONLY because
    # weather_path is already in this renderer's source_paths for the
    # load_event_hydrology_data call below -- a caller that does not declare it would
    # trip the audit's actual-reads-subset-declared assertion.
    from hhemt.scenario import resolve_event_window

    hydro_data = load_event_hydrology_data(
        weather_path,
        analysis.cfg_analysis,
        weather_event_indexers,
        window=resolve_event_window(
            analysis.cfg_analysis,
            weather_event_indexers,
            cache=analysis.__dict__.setdefault("_event_window_cache", {}),
        ),
    )
    times_min = hydro_data["times_min"]
    # Phase 3 inheritance (F-I-7): hydrology x-axis in HOURS from event start.
    times_hr = np.asarray(times_min, dtype=float) / units.MINUTES_PER_HOUR
    rainfall = hydro_data["rainfall"]
    bc_water_level = hydro_data["bc_water_level"]
    rain_attrs = hydro_data["rain_attrs"]
    bc_attrs = hydro_data["bc_attrs"]
    rain_var = hydro_data["rain_var"]
    bc_var = hydro_data["bc_var"]

    sys_paths = analysis._system.sys_paths
    _dem_da = rxr.open_rasterio(sys_paths.dem_processed).squeeze()
    dem_bounds_raw = (
        _dem_da.rio.bounds()
        if _dem_da.rio.crs is not None
        else (
            float(_dem_da.x.min()),
            float(_dem_da.y.min()),
            float(_dem_da.x.max()),
            float(_dem_da.y.max()),
        )
    )

    # Phase 3 inheritance (F-I-5): cross-figure bounds parity with system_overview
    # and per_sim_peak_flood_depth. Same padded square encompassing DEM + every
    # SWMM node from both hydro + hydraulics models.
    hydro_inp, hydraulics_inp = _resolve_inp_sources(analysis)
    hydro_model = swmmio.Model(str(hydro_inp))
    hydraulics_model = swmmio.Model(str(hydraulics_inp))
    bounds = compute_padded_square_bounds(
        dem_bounds_raw,
        hydro_model,
        hydraulics_model,
        padding_frac=0.02,
    )

    watershed_shp = analysis._system.cfg_system.watershed_gis_polygon
    watershed_gdf = gpd.read_file(watershed_shp)

    analysis_root = str(Path(analysis.analysis_paths.analysis_dir).resolve())
    link_summary_rel = os.path.relpath(
        str(Path(link_summary_path).resolve()),
        analysis_root,
    )
    inp_rel = os.path.relpath(str(inp_path.resolve()), analysis_root)
    weather_rel = os.path.relpath(
        str(Path(weather_path).resolve()),
        analysis_root,
    )
    watershed_rel = os.path.relpath(
        str(Path(watershed_shp).resolve()),
        analysis_root,
    )

    # ---- Build figure ---------------------------------------------------
    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [{"rowspan": 2}, {"rowspan": 2}, {}],
            [None, None, {}],
        ],
        row_heights=[1, 1],
        column_widths=[1, 1, 0.8],
        horizontal_spacing=PER_SIM_HSPACE,
        vertical_spacing=0.06,
        subplot_titles=("Max / full flow", "Peak flow", "Flood Drivers"),
    )
    # Phase 3 inheritance: F-I-8 title omission; F-I-9 triton_journal template;
    # F-I-4 Option B bottom margin expanded to clear horizontal colorbars at y=-0.22.
    fig.update_layout(
        template="triton_journal",
        showlegend=False,
        # Width/height DECLARED (I7-7 prerequisite) and bottom margin DERIVED from the
        # colorbar band -- identical treatment to per_sim_peak_flood_depth, from the
        # same shared constants, which is the point.
        width=PER_SIM_FIG_W_PX,
        height=PER_SIM_FIG_H_PX,
        margin=dict(
            l=10,
            r=10,
            t=PER_SIM_TOP_MARGIN_PX,
            b=per_sim_bottom_margin_px(),
        ),
    )

    # Map-panel x geometry + centred colorbar paper-x, shared with
    # per_sim_peak_flood_depth. Called before the panel loop because the colorbar
    # dicts consume the returned x values.
    _cb_x = apply_per_sim_map_axes(
        fig,
        bounds=bounds,
        crs_epsg=_dem_da.rio.crs.to_epsg() if _dem_da.rio.crs is not None else None,
    )

    # ---- Utilization + peak-flow panels (binned-trace approach) ----------
    UTILIZATION_CMAP = map_cfg.utilization_cmap
    PEAK_FLOW_CMAP = map_cfg.peak_flow_cmap
    N_BINS = 20
    panels = [
        {
            "col": 1,
            "axes_id": "ax_utilization_plotly",
            "values": max_over_full,
            "var_name": max_over_full_name,
            "var_attrs": max_over_full_attrs,
            "label": "max / full flow",
            "vmin": 0.0,
            "vmax": 1.0,
            "cmap_name": UTILIZATION_CMAP,
            "colorbar_x": _cb_x[1],
        },
        {
            "col": 2,
            "axes_id": "ax_peak_flow_plotly",
            "values": peak_flow,
            "var_name": peak_flow_name,
            "var_attrs": peak_flow_attrs,
            "label": units.flow_axis_label(),
            "vmin": float(cfg.vmin) if cfg.vmin is not None else 0.0,
            "vmax": (
                1.0
                if peak_flow is None
                else (_shared_peak_flow_vmax(analysis, cfg) or _resolve_peak_flow_vmax(peak_flow, cfg))
            ),
            "cmap_name": PEAK_FLOW_CMAP,
            "colorbar_x": _cb_x[2],
        },
    ]
    values_by_id_per_panel = {
        p["axes_id"]: dict(zip(link_ids, p["values"], strict=True)) for p in panels if p["values"] is not None
    }
    for p in panels:
        if p["values"] is None:
            fig.add_annotation(
                text=f"{p['label']}<br>not available",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                row=1,
                col=p["col"],
            )
            continue
        cmap = plt.get_cmap(p["cmap_name"])
        norm = _MplNormalize(vmin=p["vmin"], vmax=p["vmax"])
        # Bin conduits into N_BINS equal-value bins so we emit ~20 traces
        # instead of one trace per conduit (would be thousands of traces for
        # large networks). Color is constant per bin (mid-of-bin sampled from
        # cmap). /design-figure iteration may swap binned-traces for a single
        # WebGL trace with per-segment color via go.Scattergl + line.color.
        bin_edges = np.linspace(p["vmin"], p["vmax"], N_BINS + 1)
        bin_to_conduits: dict[int, list[tuple[str, tuple, tuple, float]]] = {i: [] for i in range(N_BINS)}
        for lid, ((x1, y1), (x2, y2)) in coords_by_id.items():
            val = float(values_by_id_per_panel[p["axes_id"]].get(lid, 0.0))
            bin_idx = int(np.clip(np.searchsorted(bin_edges, val, side="right") - 1, 0, N_BINS - 1))
            bin_to_conduits[bin_idx].append((lid, (x1, y1), (x2, y2), val))
        for bin_idx in range(N_BINS):
            conduits_in_bin = bin_to_conduits[bin_idx]
            if not conduits_in_bin:
                continue
            mid_val = 0.5 * (bin_edges[bin_idx] + bin_edges[bin_idx + 1])
            color_rgba = cmap(norm(mid_val))
            color_hex = (
                f"rgba({color_rgba[0] * 255:.0f},{color_rgba[1] * 255:.0f},"
                f"{color_rgba[2] * 255:.0f},{color_rgba[3]:.3f})"
            )
            xs: list[float | None] = []
            ys: list[float | None] = []
            for _lid, p_in, p_out, _val in conduits_in_bin:
                xs.extend([p_in[0], p_out[0], None])
                ys.extend([p_in[1], p_out[1], None])
            with prov.artist(
                axes_id=p["axes_id"],
                kind="line2d",
                note=(
                    f"conduit lines (bin {bin_idx}/{N_BINS}, "
                    f"mid_val={mid_val:.3f}, n={len(conduits_in_bin)}), "
                    f"per-conduit channels registered in inner loop"
                ),
            ) as a:
                # Register per-conduit channels (analogous to matplotlib branch's
                # per-conduit prov.artist blocks; consolidated here under a single
                # binned trace's prov block).
                for lid_inner, _, _, _ in conduits_in_bin:
                    a.add_swmm_channel(
                        "x",
                        swmm_inp=inp_rel,
                        kind="conduit_coords",
                        link_id=str(lid_inner),
                    )
                    a.add_swmm_channel(
                        "y",
                        swmm_inp=inp_rel,
                        kind="conduit_coords",
                        link_id=str(lid_inner),
                    )
                    a.add_channel(
                        "color",
                        _link_summary_ref(
                            link_summary_rel,
                            p["var_name"],
                            p["var_attrs"],
                            lid_inner,
                            event_iloc,
                        ),
                        cmap=p["cmap_name"],
                        vmin=p["vmin"],
                        vmax=p["vmax"],
                    )
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line=dict(color=color_hex, width=map_cfg.conduit_value_width),
                        name=f"{p['label']} bin {bin_idx}",
                        legendgroup=p["axes_id"],
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=p["col"],
                )
        # Add an invisible scatter trace to drive the colorbar (Plotly trick:
        # a marker trace with colorscale + cmin/cmax + showscale=True emits a
        # colorbar even when its data points are all NaN).
        with prov.artist(
            axes_id=p["axes_id"],
            kind="image",
            note=f"colorbar for {p['label']}",
        ):
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(
                        colorscale=_mpl_cmap_to_plotly_colorscale(p["cmap_name"]),
                        cmin=p["vmin"],
                        cmax=p["vmax"],
                        showscale=True,
                        color=[p["vmin"]],
                        colorbar=per_sim_colorbar(p["label"], p["colorbar_x"]),
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=p["col"],
            )

    # ---- Watershed boundary overlay on both maps ------------------------
    target_crs = _dem_da.rio.crs if _dem_da.rio.crs is not None else None
    if watershed_gdf.crs is not None and target_crs is not None:
        ws_proj = watershed_gdf.to_crs(target_crs)
    else:
        ws_proj = watershed_gdf
    ws_x, ws_y = [], []
    for geom in ws_proj.boundary.values:
        if geom is None:
            continue
        geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
        for line in geoms:
            xs_geom, ys_geom = line.coords.xy
            ws_x.extend(list(xs_geom) + [None])
            ws_y.extend(list(ys_geom) + [None])
    watershed_ref = ProvenanceRef(
        source_path=watershed_rel,
        variable="watershed_polygon",
        attrs={},
    )
    for col_idx, axes_id in ((1, "ax_utilization_plotly"), (2, "ax_peak_flow_plotly")):
        with prov.artist(
            axes_id=axes_id,
            kind="patch",
            note="watershed boundary overlay",
        ) as a:
            a.add_channel("x", watershed_ref)
            a.add_channel("y", watershed_ref)
            fig.add_trace(
                go.Scatter(
                    x=ws_x,
                    y=ws_y,
                    mode="lines",
                    line=dict(color=map_cfg.watershed_overlay_color, width=map_cfg.watershed_overlay_width),
                    hoverinfo="skip",
                    # Iter-9 A1: surfaced as a legend entry, named identically to the
                    # peak-flood and config-diff swatches. This site is inside a per-COLUMN
                    # loop, so a literal True would emit one entry per map column.
                    #
                    # Iter-10 D: every boundary trace is now showlegend=False and the entry
                    # is carried by the marker proxy below — a `mode="lines"` trace renders
                    # a LINE glyph and plotly exposes no per-trace override, so a RECTANGLE
                    # key needs a markers-mode trace.
                    showlegend=False,
                    legendgroup="watershed_extent",
                    name=WATERSHED_LEGEND_LABEL,
                ),
                row=1,
                col=col_idx,
            )
    with prov.artist(
        axes_id="ax_utilization_plotly",
        kind="legend",
        note="watershed legend key (dummy Scatter, no plotted points)",
    ) as a:
        a.add_channel("x", watershed_ref)
        # Iter-10 D: one proxy for the whole figure, emitted OUTSIDE the per-column loop —
        # inside it, this would reproduce the duplicate-entry defect the Iter-9 note above
        # describes. `square-open` matches the unfilled rect `figure_panels.watershed_swatch`
        # draws for the config-diff family. The togglability invariant
        # (tests/test_synth_legend_toggle_audit.py) holds without an invisible peer: this
        # trace shares `watershed_extent` with the per-column boundary traces, which plot
        # data, so one legend click toggles the boundary on every map column.
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=watershed_legend_marker(
                    color=map_cfg.watershed_overlay_color,
                    line_width=map_cfg.watershed_overlay_width,
                ),
                hoverinfo="skip",
                showlegend=True,
                # Iteration-11 item 6: glyph, group and label now all read
                # `hhemt.figure_panels`, so this key and the stacked-panel families'
                # `watershed_swatch` cannot drift apart again. Only the LEGEND-VISIBLE site is
                # routed through the constants; the `name=` on the `showlegend=False` boundary
                # traces above is inert (they carry `hoverinfo="skip"` and emit no entry) and
                # is deliberately left alone, so this file has exactly ONE behavioural site.
                legendgroup=WATERSHED_LEGEND_GROUP,
                name=WATERSHED_LEGEND_LABEL,
            ),
            row=1,
            col=1,
        )

    # ---- Hydrology panel (rainfall row 1 + BC water level row 2) --------
    rain_units = units.rainfall_provenance_units(analysis.cfg_analysis.rainfall_units)
    bc_units = units.BC_WATER_LEVEL_UNITS
    rain_ref = ProvenanceRef(
        source_path=weather_rel,
        variable=rain_var,
        attrs=rain_attrs,
        selection={"event_iloc": int(event_iloc)},
    )
    panel_cfg = report_cfg.per_sim.hydrology_panel
    bc_ref = ProvenanceRef(
        source_path=weather_rel,
        variable=", ".join(bc_var),
        attrs=bc_attrs[0] if bc_attrs else {},
        selection={"event_iloc": int(event_iloc)},
    )
    # Both Flood Drivers traces and both wrapped y titles now come from the SAME shared
    # helper per_sim_peak_flood_depth uses. This family previously drew rainfall with
    # `go.Bar`, whose auto-width bars leave inter-bar gaps and render constant rainfall
    # as a picket fence -- the defect the sibling family fixed in iteration 21 and this
    # one never received. `kind` on the provenance artist changes from "bar" to "line2d"
    # to match the trace that is now drawn.
    with prov.artist(
        axes_id="ax_rain_plotly",
        kind="line2d",
        note="rainfall time series (event hydrology, top sub-panel)",
    ) as a:
        a.add_channel("x", rain_ref, units=units.TIME_AXIS_PROVENANCE_UNITS_HOURS)
        a.add_channel("y", rain_ref, units=rain_units)
    with prov.artist(
        axes_id="ax_bc_plotly",
        kind="line2d",
        note="boundary condition water level (event hydrology, bottom sub-panel)",
    ) as a:
        a.add_channel("x", bc_ref, units=units.TIME_AXIS_PROVENANCE_UNITS_HOURS)
        a.add_channel("y", bc_ref, units=bc_units)
    _col3_panel_h_px = per_sim_plot_area_h_px() * 0.47
    draw_event_hydrology_panel_plotly(
        fig,
        times_hr=times_hr,
        rainfall=rainfall,
        bc_water_level=bc_water_level,
        panel_cfg=panel_cfg,
        rainfall_units=analysis.cfg_analysis.rainfall_units,
        axis_extent_px=_col3_panel_h_px,
        time_axis_title=units.TIME_AXIS_FROM_EVENT_START_HOURS,
    )

    # ---- Axes setup -----------------------------------------------------
    from hhemt.config.report import resolve_target_crs

    target_crs = resolve_target_crs(analysis, report_cfg)
    crs_for_labels = target_crs.to_epsg()
    # Phase 3 inheritance (F-I-10): link col-2 map axes to col-1 via `matches=`
    # so interactive pan/zoom on either panel synchronises the other.
    # Map x-axis range + cleared x titles are already applied by
    # `apply_per_sim_map_axes` above (shared with per_sim_peak_flood_depth); the
    # Flood Drivers axes are set inside `draw_event_hydrology_panel_plotly`. Only the
    # map y-axes and the col-2 `matches=` links remain family-local here.
    for col in (1, 2):
        y_kwargs = dict(
            range=[bounds[1], bounds[3]],
            scaleanchor=f"x{col}",
            scaleratio=1.0,
            title_text=units.northing_axis_label(crs_for_labels) if col == 1 else None,
            row=1,
            col=col,
        )
        if col == 2:
            fig.update_xaxes(matches="x", row=1, col=col)
            y_kwargs["matches"] = "y"
        fig.update_yaxes(**y_kwargs)

    # ---- Emit -----------------------------------------------------------
    plotly_config = {
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d",
            "autoScale2d",
            "hoverCompareCartesian",
            "hoverClosestCartesian",
            "toggleSpikelines",
        ],
        "toImageButtonOptions": {
            "format": "svg",
            "filename": "conduit_flow",
            "scale": 2,
        },
    }
    return (
        fig,
        plotly_config,
        link_summary_path,
        inp_path,
        weather_path,
        sys_paths,
        watershed_shp,
        max_over_full,
        peak_flow,
        coords_by_id,
        N_BINS,
    )


def _render_plotly_branch(
    analysis,
    report_cfg,
    output_path: Path,
    *,
    event_iloc: int,
    link_group: str,
    prov,
) -> Path:
    """Plotly MV port (pre-/design-figure): static 3-panel figure with utilization
    map + peak-flow map + event hydrology. Geometric layout parity with
    `_render_plotly_branch` in per_sim_peak_flood_depth.py (same 2x3 specs grid).
    Informationally congruent with the matplotlib branch — no hover refinement,
    no max_over_full filter slider, no legend-click magnitude-class toggling.
    """
    from hhemt.report_renderers._figure_emission import (
        PER_SIM_FIG_H_PX,
        PER_SIM_FIG_W_PX,
        emit_plot_with_sources,
    )

    _built = _build_conduit_flow_figure(
        analysis,
        report_cfg,
        output_path,
        event_iloc=event_iloc,
        link_group=link_group,
        prov=prov,
    )
    if isinstance(_built, Path):
        return _built
    (
        fig,
        plotly_config,
        link_summary_path,
        inp_path,
        weather_path,
        sys_paths,
        watershed_shp,
        max_over_full,
        peak_flow,
        coords_by_id,
        N_BINS,
    ) = _built

    # An absent variable has no values: its maximum in the manifest is NaN.
    if max_over_full is None:
        max_over_full = np.full(1, np.nan)
    if peak_flow is None:
        peak_flow = np.full(1, np.nan)

    html_text = pio.to_html(
        fig,
        include_plotlyjs=report_cfg.interactive.plotly_js_mode,
        full_html=True,
        config=plotly_config,
    )

    # Resolve the analysis-canonical .inp pair for provenance. Re-resolved here
    # (rather than threaded out of _build_conduit_flow_figure) to match the
    # sibling renderer per_sim_peak_flood_depth._render_plotly_branch;
    # _resolve_inp_sources is a pure path lookup.
    from hhemt.report_renderers.system_overview import (
        _resolve_inp_sources,
    )

    hydro_inp, hydraulics_inp = _resolve_inp_sources(analysis)
    source_paths: list[Path] = [
        Path(link_summary_path),
        inp_path,
        Path(weather_path),
        Path(sys_paths.dem_processed),
        Path(watershed_shp),
        # _resolve_inp_sources returns the ANALYSIS-canonical .inp pair (= event 0's);
        # hydraulics_inp differs from the per-event inp_path for events != 0, so declare
        # both. (hydro_inp has a distinct stem; the same-stem-sibling clause does not
        # cover hydraulics_inp sitting under event 0's dir.)
        Path(hydro_inp),
        Path(hydraulics_inp),
    ]

    try:
        fig.write_image(
            output_path.with_suffix(".svg"),
            engine="kaleido",
            width=PER_SIM_FIG_W_PX,
            height=PER_SIM_FIG_H_PX,
            scale=1,
        )
    except Exception as exc:  # noqa: BLE001 — Kaleido failure is non-fatal
        import logging

        logging.getLogger(__name__).warning(
            "Kaleido SVG export skipped for %s: %s",
            output_path.with_suffix(".svg"),
            exc,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nanmax of an absent (all-NaN) variable
        return emit_plot_with_sources(
            html_text,
            output_path,
            source_paths,
            analysis_dir=analysis.analysis_paths.analysis_dir,
            output_format="html",
            manifest_data={
                "event_iloc": int(event_iloc),
                "max_over_full_max": float(np.nanmax(max_over_full)),
                "peak_flow_max": float(np.nanmax(peak_flow)),
                "peak_flow_max_units": "m3 s-1",
                "conduit_count": int(len(coords_by_id)),
                "binned_traces_per_panel": int(N_BINS),
            },
            provenance=prov,
        )


def _mpl_cmap_to_plotly_colorscale(cmap_name: str, n_samples: int = 32) -> list:
    """Return a Plotly-compatible colorscale list sampled from a matplotlib cmap."""
    cmap = plt.get_cmap(cmap_name)
    return [
        [
            i / (n_samples - 1),
            (
                f"rgb({cmap(i / (n_samples - 1))[0] * 255:.0f},"
                f"{cmap(i / (n_samples - 1))[1] * 255:.0f},"
                f"{cmap(i / (n_samples - 1))[2] * 255:.0f})"
            ),
        ]
        for i in range(n_samples)
    ]
