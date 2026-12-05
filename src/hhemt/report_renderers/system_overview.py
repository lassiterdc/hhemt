"""System-overview renderer: one figure showing the modeled system's inputs before any results.

A reader of the report needs to see what was simulated -- the terrain, the surface
roughness, and (when SWMM is part of the analysis) the drainage network -- on one page,
each element traceable to the input file it came from. This module draws that figure as
a grid:

- **TRITON DEM panel** (top left, always) — the elevation raster with its color range
  confined to the modeled area, wall and outside-watershed fill cells in the configured
  over-color, and the water-level boundary-condition line overlaid when one exists.
- **Manning's n panel** (top right, only when an enabled TRITON model reads the roughness
  raster) — the processed roughness raster on the DEM's grid.
- **Hydrology panel** (bottom left, only when a SWMM model is rendered) — subcatchment
  polygons, drainage lines from each polygon centroid to its outlet node, and outlet
  markers, all from the hydrology `.inp`.
- **Hydraulics panel** (bottom right, only when a SWMM model is rendered) — junctions,
  outfalls, conduits with slope labels, and node Rim/Inv labels, all from the
  hydraulics `.inp`.

Hydrology and hydraulics are separate panels so each panel's artists trace to one
source `.inp`; when only the combined `.inp` exists, both panels cite it. A pure-TRITON
analysis therefore gets a 1×2 figure and a SWMM-bearing one a 2×2 figure. The
matplotlib branch shares x and y axes across panels on the DEM bounds; the Plotly
branch frames every panel on a padded square that also encloses the SWMM nodes, and
links pan/zoom across panels.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import rioxarray as rxr
import swmmio
from plotly.subplots import make_subplots

from hhemt import swmm_schema as _ss
from hhemt import units
from hhemt.adapters import registry
from hhemt.adapters.base import ScenarioInput
from hhemt.exceptions import ProcessingError
from hhemt.report_renderers._map_bounds import (
    compute_padded_square_bounds,
)
from hhemt.scenario_records import all_members_for_reading_of
from hhemt.swmm_runnable import without_injected_dummy_chain as _without_injected_dummy_chain

if TYPE_CHECKING:
    from hhemt.analysis import TRITONSWMM_analysis
    from hhemt.config.report import report_config
    from hhemt.config.static_plots import StaticPlotBaseConfig


# Panel headings the page prints. Each conditional SWMM panel's heading carries one line saying
# what the panel draws (shape K9), because the caption names only the always-present panels.
DEM_PANEL_TITLE = "TRITON DEM"
MANNINGS_PANEL_TITLE = "Manning's n"
HYDROLOGY_PANEL_TITLE = "Hydrology: subcatchments and the drainage lines to their outlets"
HYDRAULICS_PANEL_TITLE = "Hydraulics: junctions, outfalls and conduits"


def _mannings_panel_title(mannings_res) -> str:
    """The Manning's n panel heading, with the resolution when known (both routes print this)."""
    return f"{MANNINGS_PANEL_TITLE} ({mannings_res}m)" if mannings_res is not None else MANNINGS_PANEL_TITLE


def _label_static_mannings_panel(ax, mannings_res) -> None:
    """Give the static Manning's n panel the heading and colour-bar label the page names it by.

    The shared plotter (`plot_system.processed_mannings`) prints "Mannings (...m)" and the
    colour-bar label "mannings"; the caption names the panel **Manning's n**, so both are set here
    after the plotter returns.
    """
    ax.set_title(_mannings_panel_title(mannings_res))
    for artist in (*ax.images, *ax.collections):
        colorbar = getattr(artist, "colorbar", None)
        if colorbar is not None:
            colorbar.set_label(MANNINGS_PANEL_TITLE)


def render(
    analysis: TRITONSWMM_analysis,
    report_cfg: report_config,
    output_path: Path,
    *,
    static_cfg: StaticPlotBaseConfig | None = None,
    **kwargs,
) -> Path:
    """Render the system-overview figure: DEM + Manning's n, plus hydrology +
    hydraulics panels when a SWMM model is rendered.

    When ``static_cfg`` is provided (the publication-figure path,
    ``TRITONSWMM_analysis.static_plots()``, which passes one per-plot static
    config) the matplotlib branch is FORCED, whatever the report's
    ``static_backend``: publication figures always come from matplotlib, and the
    Plotly branch with its best-effort kaleido SVG serves the interactive report
    only. In that case the figure geometry, DEM colormap / over-color, base
    typography, and emit format are driven by the SystemOverviewStaticConfig
    rather than report_cfg. With ``static_cfg=None`` (the report path) the
    report's ``static_backend`` selects the branch: the default Plotly branch
    emits interactive HTML via ``_render_plotly_branch``, and the matplotlib
    branch takes its geometry, DEM colormap / over-color and typography from
    ``report_cfg`` and emits PNG. ``**kwargs`` tolerates dispatcher-passed
    keywords this renderer does not consume.
    """
    from hhemt.config.report import resolve_target_crs
    from hhemt.report_renderers._figure_emission import (
        emit_plot_with_sources,
    )
    from hhemt.report_renderers._provenance import ProvenanceLog

    cfg_ana = analysis.cfg_analysis
    map_cfg = report_cfg.system_map
    static_backend = getattr(
        getattr(report_cfg, "interactive", None),
        "static_backend",
        "plotly",
    )
    # Publication path: static_cfg FORCES the matplotlib branch regardless of
    # report_cfg.interactive.static_backend (publication figures never come from
    # the Plotly branch).
    use_plotly = False if static_cfg is not None else (static_backend == "plotly")

    if not use_plotly:
        _apply_rcparams(report_cfg)
        # Apply the publication base typography (font_family + a base size) so the
        # publication font fields are not silently inert. Only the axis-label entry
        # of static_cfg.font_sizes is applied, as the base size, so the other
        # per-element sizes have no effect yet; and these rcParams are set globally
        # rather than inside an rc_context, so they stay in effect for any later
        # figure drawn in the same process. With static_cfg None, fonts are those
        # `_apply_rcparams(report_cfg)` set just above.
        if static_cfg is not None:
            from hhemt.config.viz_vocabulary import FontTarget

            plt.rcParams["font.family"] = static_cfg.font_family
            plt.rcParams["font.size"] = static_cfg.font_sizes[FontTarget.axis_label]
    target_crs = resolve_target_crs(analysis, report_cfg)
    prov = ProvenanceLog()

    # The system whose DEM and Manning's rasters exist on disk. For a sensitivity bundle whose rows all
    # overlay `system.target_dem_resolution`, the master config names a resolution no row processed, so
    # `analysis._system` can point at rasters that were never written; every DEM and Manning's read
    # below goes through this system instead.
    dem_system = _system_holding_present_dem(analysis)
    # Only an enabled TRITON-family model with a non-constant Manning's n reads the raster; a figure of any other
    # analysis draws the DEM alone. Function-local import: system.py imports this package's analysis module.
    from hhemt.system import mannings_unneeded_reason

    mannings_needed = mannings_unneeded_reason(dem_system) is None
    sys_paths = dem_system.sys_paths

    # ---- Load the DEM up front so the figure can be sized to data aspect. (The
    # water-level BC is only resolved to a path below; the DEM panel reads it.)
    dem = rxr.open_rasterio(sys_paths.dem_processed)
    if dem.rio.crs is not None and dem.rio.crs != target_crs:
        dem = dem.rio.reproject(target_crs)
    dem_bounds = dem.rio.bounds()

    # ---- Load the Manning's-n raster: the DEM's companion system
    # input, present for BOTH model arms (TRITON and TRITON-SWMM), drawn as the top
    # row of the system-overview grid. Use the `mannings_rds` accessor (NOT a plain
    # open_rasterio): the processed Manning's `.dem` ships without a spatial header, so
    # `open_processed_mannings_as_rds` splices the DEM's header onto it (same system
    # grid) before opening — a plain open raises "Couldn't determine X spacing". The
    # spliced raster shares the DEM's grid/extent, so it reprojects identically.
    mannings = mannings_res = None
    if mannings_needed:
        mannings = dem_system.mannings_rds
        if mannings.rio.crs is not None and mannings.rio.crs != target_crs:
            mannings = mannings.rio.reproject(target_crs)
        mannings_res = dem_system.cfg_system.target_dem_resolution

    bc_path: Path | None = None
    if cfg_ana.toggle_external_boundaries and cfg_ana.external_boundary_gis:
        bc_path = Path(cfg_ana.external_boundary_gis)
        if not bc_path.exists():
            bc_path = None

    # ---- Resolve hydro + hydraulics .inp paths (a single existing .inp serves
    # both panels when the pair is incomplete; see `_resolve_inp_sources`). A pure-TRITON
    # master enables no SWMM model, so the SWMM .inp / swmmio loads / hydrology+hydraulics
    # panels are skipped and system_overview renders the DEM (+Mannings) only.
    _renders_swmm = _master_renders_swmm(analysis)
    hydro_inp = hydraulics_inp = None
    if _renders_swmm:
        hydro_inp, hydraulics_inp = _resolve_inp_sources(analysis)

    # Relpaths against analysis_dir for provenance-record portability.
    analysis_root = str(Path(analysis.analysis_paths.analysis_dir).resolve())
    hydro_rel = hydraulics_rel = None
    if _renders_swmm:
        hydro_rel = os.path.relpath(str(Path(hydro_inp).resolve()), analysis_root)
        hydraulics_rel = os.path.relpath(
            str(Path(hydraulics_inp).resolve()),
            analysis_root,
        )
    dem_rel = os.path.relpath(str(Path(sys_paths.dem_processed).resolve()), analysis_root)
    mannings_rel = (
        os.path.relpath(str(Path(sys_paths.mannings_processed).resolve()), analysis_root) if mannings_needed else None
    )
    bc_rel = os.path.relpath(str(Path(bc_path).resolve()), analysis_root) if bc_path is not None else None

    # ---- Load each model independently so swmmio's empty-section warnings
    # are scoped (hydraulics has no [POLYGONS]; hydro has no populated
    # [CONDUITS]) and panel artists trace cleanly to the right file.
    hydro_model = hydraulics_model = None
    if _renders_swmm:
        hydro_model = swmmio.Model(str(hydro_inp))
        hydraulics_model = swmmio.Model(str(hydraulics_inp))

        # ---- Persistent GeoJSON exports for downstream GIS workflows ----
        # Written under <system_dir>/gis/ so the layers are durable outputs of
        # the system inputs (not analysis-run outputs). Idempotent — same .inp
        # data produces the same files. See _swmm_gis_layers.export_swmm_gis_layers.
        from hhemt.report_renderers._swmm_gis_layers import (
            export_swmm_gis_layers,
        )

        system_dir = Path(sys_paths.dem_processed).parent
        gis_dir = system_dir / "gis"
        export_swmm_gis_layers(
            hydro_model,
            hydraulics_model,
            gis_dir,
            target_crs=target_crs,
        )

    # Source-paths and manifest-data are shared across both branches. The DEM and
    # Mannings rasters are system inputs present for every model arm, so both are
    # declared unconditionally; the SWMM .inp sources are declared only when SWMM is
    # rendered, so a pure-TRITON figure's sources are a coupled figure's minus ONLY
    # the SWMM inputs.
    source_paths: list[Path] = [sys_paths.dem_processed]
    if mannings_needed:
        source_paths.append(sys_paths.mannings_processed)
    if _renders_swmm:
        source_paths += [Path(hydro_inp), Path(hydraulics_inp)]
    if bc_path is not None:
        source_paths.append(bc_path)

    manifest_data = _build_manifest_data(
        analysis_id=analysis.cfg_analysis.analysis_id,
        dem_bounds=dem_bounds,
        hydro_model=hydro_model,
        hydraulics_model=hydraulics_model,
        bc_present=bc_path is not None,
        mannings_res=mannings_res,
        mannings_needed=mannings_needed,
    )

    if use_plotly:
        # Pull the optional `dem_building_height` and `dem_outside_watershed_height`
        # sentinels from `system_config`. `plot_system.py`'s
        # `TRITONSWMM_system_plotting._process_dem_for_plotting` masks DEM cells
        # equal to either sentinel before plotting. The Plotly branch masks
        # building-height cells before deriving its colorbar range, so the range
        # reflects ground elevations rather than the building-elevation plateau,
        # and uses both sentinels for its wall-overlay threshold.
        building_height = getattr(
            dem_system.cfg_system,
            "dem_building_height",
            None,
        )
        from hhemt.surface.outside_watershed import outside_watershed_sentinel

        outside_watershed_height = outside_watershed_sentinel(dem_system.cfg_system)
        return _render_plotly_branch(
            output_path=output_path,
            source_paths=source_paths,
            analysis_dir=analysis.analysis_paths.analysis_dir,
            dem=dem,
            dem_bounds=dem_bounds,
            mannings=mannings,
            mannings_rel=mannings_rel,
            mannings_res=mannings_res,
            mannings_needed=mannings_needed,
            hydro_model=hydro_model,
            hydraulics_model=hydraulics_model,
            hydro_rel=hydro_rel,
            hydraulics_rel=hydraulics_rel,
            dem_rel=dem_rel,
            bc_path=bc_path,
            bc_rel=bc_rel,
            target_crs=target_crs,
            map_cfg=map_cfg,
            manifest_data=manifest_data,
            prov=prov,
            plotly_js_mode=report_cfg.interactive.plotly_js_mode,
            dem_building_height=building_height,
            dem_outside_watershed_height=outside_watershed_height,
            vertical_crs_epsg=dem_system.cfg_system.crs.vertical_epsg,
        )

    # Matplotlib branch: taken when static_cfg is set or static_backend is
    # "matplotlib" (the report default is "plotly"). Model-parametric grid — top
    # row is DEM + Mannings (BOTH arms); the coupled master adds a bottom row of
    # Hydrology + Hydraulics (2×2). A pure-TRITON master is the top row alone
    # (1×2). `squeeze=False` keeps `_axes` 2-D for both shapes.
    _ncols_mpl = 2
    _nrows_mpl = 2 if _renders_swmm else 1
    if static_cfg is not None:
        # Publication exact dimensions: the user owns the figure
        # size via figure_width/height_inches; bypass the report aspect-math width
        # derivation. The publication emit uses bbox_inches=None so the saved
        # figure is exactly this size (subplots_adjust below is preserved).
        fig, _axes = plt.subplots(
            _nrows_mpl,
            _ncols_mpl,
            figsize=(static_cfg.figure_width_inches, static_cfg.figure_height_inches),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
    else:
        _, h = map_cfg.figsize_inches
        dem_x_extent = dem_bounds[2] - dem_bounds[0]
        dem_y_extent = dem_bounds[3] - dem_bounds[1]
        panel_aspect = dem_x_extent / dem_y_extent if dem_y_extent else 1.0
        fig_width = max(
            _ncols_mpl * h * panel_aspect * map_cfg.fig_width_panel_pad,
            h * map_cfg.fig_width_min_factor,
        )
        fig, _axes = plt.subplots(
            _nrows_mpl,
            _ncols_mpl,
            figsize=(fig_width, h * _nrows_mpl),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
    fig.subplots_adjust(**map_cfg.subplots_adjust)

    # Top row: DEM (col 0) + Mannings (col 1). Dual-source DEM style: static_cfg
    # overrides the elevation-panel cmap + over-color in publication mode.
    ax_dem = _axes[0][0]
    ax_mannings = _axes[0][1]
    _draw_static_subplot_label(ax_dem, static_cfg)
    _draw_elevation_panel(
        ax_dem,
        dem,
        dem_bounds,
        bc_path,
        bc_rel,
        target_crs,
        map_cfg,
        prov,
        dem_source=dem_rel,
        vertical_crs_epsg=dem_system.cfg_system.crs.vertical_epsg,
        dem_cmap_override=(static_cfg.dem_cmap if static_cfg is not None else None),
        dem_over_color_override=(static_cfg.dem_over_color if static_cfg is not None else None),
    )
    if mannings_needed:
        # Mannings panel reuses the existing static plotter (viridis raster + watershed
        # overlay + "Mannings ({res}m)" title) — the SAME artist the publication path uses.
        from hhemt.plot_system import TRITONSWMM_system_plotting

        TRITONSWMM_system_plotting(dem_system).processed_mannings(ax=ax_mannings)
        _label_static_mannings_panel(ax_mannings, dem_system.cfg_system.target_dem_resolution)
    else:
        # No enabled TRITON model reads the raster: the grid keeps its two columns and the cell stays empty.
        ax_mannings.set_visible(False)
    if _renders_swmm:
        # Bottom row (coupled only): Hydrology (col 0) + Hydraulics (col 1).
        ax_hydro, ax_hydraulics = _axes[1][0], _axes[1][1]
        _draw_hydrology_panel(
            ax_hydro,
            hydro_model,
            hydro_rel,
            dem_bounds,
            map_cfg,
            prov,
        )
        _draw_hydraulics_panel(
            ax_hydraulics,
            hydraulics_model,
            hydraulics_rel,
            dem_bounds,
            map_cfg,
            prov,
        )

    return emit_plot_with_sources(
        fig,
        output_path,
        source_paths,
        analysis_dir=analysis.analysis_paths.analysis_dir,
        dpi=(static_cfg.savefig_dpi if static_cfg is not None else report_cfg.figure_defaults.savefig_dpi),
        output_format=(static_cfg.output_format if static_cfg is not None else "png"),
        bbox_inches_tight=(static_cfg.bbox_inches_tight if static_cfg is not None else True),
        emit_preview=(static_cfg is None),
        manifest_data=manifest_data,
        provenance=prov,
    )


def _build_manifest_data(
    analysis_id,
    dem_bounds,
    hydro_model,
    hydraulics_model,
    bc_present: bool,
    mannings_res=None,
    mannings_needed: bool = True,
) -> dict:
    panel_extents = {
        "xlim": [float(dem_bounds[0]), float(dem_bounds[2])],
        "ylim": [float(dem_bounds[1]), float(dem_bounds[3])],
    }
    panels: list[dict] = []
    # The SWMM hydrology/hydraulics panels are present only when SWMM is rendered
    # (models are None for a pure-TRITON master); the DEM panel is always present.
    if hydro_model is not None and hydraulics_model is not None:
        polygons_df = getattr(hydro_model.inp, "polygons", None)
        n_subcatchments = (
            int(len(polygons_df.index.unique())) if polygons_df is not None and len(polygons_df) > 0 else 0
        )
        panels.append(
            {
                "name": "hydrology",
                "title": HYDROLOGY_PANEL_TITLE,
                "axis_extents": panel_extents,
                "element_counts": {
                    "subcatchments_with_polygons": n_subcatchments,
                    "subcatchment_rows": int(len(hydro_model.inp.subcatchments)),
                },
                "legend_labels": (["Subcatchments", "Drains to"] if n_subcatchments else []),
            }
        )
        panels.append(
            {
                "name": "hydraulics",
                "title": HYDRAULICS_PANEL_TITLE,
                "axis_extents": panel_extents,
                "element_counts": {
                    "junctions": int(len(_without_injected_dummy_chain(hydraulics_model.inp.junctions))),
                    "outfalls": int(len(_without_injected_dummy_chain(hydraulics_model.inp.outfalls))),
                    "conduits": int(len(_without_injected_dummy_chain(hydraulics_model.inp.conduits))),
                },
                "legend_labels": ["SWMM conduits", "SWMM junction"],
            }
        )
    panels.append(
        {
            "name": "triton_dem",
            "title": DEM_PANEL_TITLE,
            "axis_extents": panel_extents,
            "dem_bounds": [float(b) for b in dem_bounds],
            "legend_labels": ["Water-level BC"] if bc_present else [],
        }
    )
    # The Manning's-n panel is present when an enabled TRITON model reads the raster.
    if mannings_needed:
        panels.append(
            {
                "name": "mannings",
                "title": _mannings_panel_title(mannings_res),
                "axis_extents": panel_extents,
            }
        )
    return {"analysis_id": str(analysis_id), "panels": panels}


# ---------------------------------------------------------------------------
# Hydrology panel — subcatchments + drainage lines (from the hydrology-panel
# `.inp` that `_resolve_inp_sources` picks)
# ---------------------------------------------------------------------------


def _draw_hydrology_panel(
    ax,
    hydro_model,
    hydro_rel: str,
    dem_bounds,
    map_cfg,
    prov,
) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    hp = map_cfg.hydrology_panel
    coords_df = hydro_model.inp.coordinates
    subcatch_df = getattr(hydro_model.inp, "subcatchments", None)
    polygons_df = getattr(hydro_model.inp, "polygons", None)

    legend_handles: list = []
    drew_any_subcatchment = False
    outlets_drawn: set[str] = set()

    if polygons_df is not None and len(polygons_df) > 0:
        drew_any_subcatchment = _draw_subcatchments_and_drainage_lines(
            ax,
            polygons_df,
            subcatch_df,
            coords_df,
            hp,
            prov,
            axes_id="ax_hydro",
            swmm_inp_rel=hydro_rel,
            outlets_drawn=outlets_drawn,
        )
    if drew_any_subcatchment:
        legend_handles.append(
            Patch(
                facecolor="none",
                edgecolor=hp.subcatchment_edge_color,
                hatch=hp.subcatchment_hatch,
                label="Subcatchments",
            )
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=hp.drainage_line_color,
                linestyle=hp.drainage_line_style,
                linewidth=hp.drainage_line_width,
                label="Drains to",
            )
        )

    if outlets_drawn:
        ox = [float(coords_df.at[n, _ss.COORDS_X]) for n in sorted(outlets_drawn) if n in coords_df.index]
        oy = [float(coords_df.at[n, _ss.COORDS_Y]) for n in sorted(outlets_drawn) if n in coords_df.index]
        if ox:
            with prov.artist(
                axes_id="ax_hydro",
                kind="scatter",
                note=f"subcatchment outlet markers ({len(ox)})",
            ) as a:
                a.add_swmm_channel("x", swmm_inp=hydro_rel, kind="outlet_node_coords")
                a.add_swmm_channel("y", swmm_inp=hydro_rel, kind="outlet_node_coords")
                ax.scatter(
                    ox,
                    oy,
                    marker="o",
                    s=hp.outlet_marker_size,
                    color=hp.outlet_marker_fill,
                    edgecolor="black",
                    linewidths=hp.outlet_marker_edgewidth,
                    zorder=6,
                )

    ax.set_aspect("equal")
    ax.set_xlim(dem_bounds[0], dem_bounds[2])
    ax.set_ylim(dem_bounds[1], dem_bounds[3])
    ax.set_title(HYDROLOGY_PANEL_TITLE)
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc=map_cfg.legend_loc,
            bbox_to_anchor=map_cfg.legend_bbox_to_anchor,
            ncol=2,
            fontsize=map_cfg.legend_fontsize,
            framealpha=map_cfg.legend_framealpha,
        )


def _draw_subcatchments_and_drainage_lines(
    ax,
    polygons_df,
    subcatch_df,
    coords_df,
    hp,
    prov,
    *,
    axes_id: str,
    swmm_inp_rel: str,
    outlets_drawn: set[str],
) -> bool:
    from matplotlib.patches import Polygon as MplPolygon

    drew = False
    for sc_name in polygons_df.index.unique():
        rows = polygons_df.loc[[sc_name]]
        verts = list(zip(rows[_ss.COORDS_X].astype(float), rows[_ss.COORDS_Y].astype(float), strict=True))
        if len(verts) < 3:
            continue
        with prov.artist(
            axes_id=axes_id,
            kind="patch",
            note=f"subcatchment polygon {sc_name}",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=swmm_inp_rel, kind="subcatchment_polygon", node_id=str(sc_name))
            a.add_swmm_channel("y", swmm_inp=swmm_inp_rel, kind="subcatchment_polygon", node_id=str(sc_name))
            ax.add_patch(
                MplPolygon(
                    verts,
                    closed=True,
                    facecolor="none",
                    edgecolor=hp.subcatchment_edge_color,
                    linewidth=hp.subcatchment_linewidth,
                    hatch=hp.subcatchment_hatch,
                    zorder=2,
                )
            )
        drew = True
        if subcatch_df is None or sc_name not in subcatch_df.index:
            continue
        outlet_name = subcatch_df.at[sc_name, _ss.SUBCATCH_OUTLET]
        if outlet_name not in coords_df.index:
            continue
        cx = sum(v[0] for v in verts) / len(verts)
        cy = sum(v[1] for v in verts) / len(verts)
        ox = float(coords_df.at[outlet_name, _ss.COORDS_X])
        oy = float(coords_df.at[outlet_name, _ss.COORDS_Y])
        with prov.artist(
            axes_id=axes_id,
            kind="line2d",
            note=f"drainage line: {sc_name} → {outlet_name}",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=swmm_inp_rel, kind="subcatchment_outlet", node_id=str(sc_name))
            a.add_swmm_channel("y", swmm_inp=swmm_inp_rel, kind="subcatchment_outlet", node_id=str(sc_name))
            ax.plot(
                [cx, ox],
                [cy, oy],
                color=hp.drainage_line_color,
                linestyle=hp.drainage_line_style,
                linewidth=hp.drainage_line_width,
                zorder=3,
            )
        outlets_drawn.add(str(outlet_name))
    return drew


# ---------------------------------------------------------------------------
# Hydraulics panel — junctions + outfalls + conduits (from the hydraulics-panel
# `.inp` that `_resolve_inp_sources` picks)
# ---------------------------------------------------------------------------


def _draw_hydraulics_panel(
    ax,
    hydraulics_model,
    hydraulics_rel: str,
    dem_bounds,
    map_cfg,
    prov,
) -> None:
    from matplotlib.lines import Line2D

    hp = map_cfg.hydraulics_panel
    coords_df = hydraulics_model.inp.coordinates
    junctions_df = _without_injected_dummy_chain(hydraulics_model.inp.junctions)
    outfalls_df = _without_injected_dummy_chain(hydraulics_model.inp.outfalls)
    conduits_df = _without_injected_dummy_chain(hydraulics_model.inp.conduits)

    legend_handles: list = []
    connected_nodes = _collect_connected_nodes(conduits_df)

    _draw_conduits_with_slope_labels(
        ax,
        conduits_df,
        junctions_df,
        outfalls_df,
        coords_df,
        hp,
        prov,
        hydraulics_rel,
    )
    if len(conduits_df) > 0:
        legend_handles.append(
            Line2D([], [], color=hp.conduit_color, linewidth=hp.conduit_linewidth, label="SWMM conduits")
        )

    if len(junctions_df):
        jx = [float(coords_df.at[n, _ss.COORDS_X]) for n in junctions_df.index]
        jy = [float(coords_df.at[n, _ss.COORDS_Y]) for n in junctions_df.index]
        with prov.artist(
            axes_id="ax_hydraulics",
            kind="scatter",
            note=f"junctions ({len(junctions_df)})",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=hydraulics_rel, kind="junction_coords")
            a.add_swmm_channel("y", swmm_inp=hydraulics_rel, kind="junction_coords")
            ax.scatter(
                jx,
                jy,
                marker="o",
                s=hp.junction_marker_size,
                color=hp.junction_fill,
                edgecolor="black",
                linewidths=hp.junction_marker_edgewidth,
                zorder=6,
            )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=hp.junction_fill,
                marker="o",
                linestyle="None",
                markersize=8,
                markeredgecolor="black",
                label="SWMM junction",
            )
        )

    if len(outfalls_df):
        ox = [float(coords_df.at[n, _ss.COORDS_X]) for n in outfalls_df.index]
        oy = [float(coords_df.at[n, _ss.COORDS_Y]) for n in outfalls_df.index]
        with prov.artist(
            axes_id="ax_hydraulics",
            kind="scatter",
            note=f"outfalls ({len(outfalls_df)})",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=hydraulics_rel, kind="outfall_coords")
            a.add_swmm_channel("y", swmm_inp=hydraulics_rel, kind="outfall_coords")
            ax.scatter(
                ox,
                oy,
                marker=hp.outfall_marker,
                s=hp.outfall_marker_size,
                color=hp.outfall_fill,
                edgecolor="black",
                linewidths=hp.outfall_marker_edgewidth,
                zorder=7,
            )

    _draw_node_labels(ax, coords_df, junctions_df, outfalls_df, connected_nodes, hp)

    ax.set_aspect("equal")
    ax.set_xlim(dem_bounds[0], dem_bounds[2])
    ax.set_ylim(dem_bounds[1], dem_bounds[3])
    ax.set_title(HYDRAULICS_PANEL_TITLE)
    ax.legend(
        handles=legend_handles,
        loc=map_cfg.legend_loc,
        bbox_to_anchor=map_cfg.legend_bbox_to_anchor,
        ncol=2,
        fontsize=map_cfg.legend_fontsize,
        framealpha=map_cfg.legend_framealpha,
    )


def _draw_conduits_with_slope_labels(
    ax, conduits_df, junctions_df, outfalls_df, coords_df, hp, prov, swmm_inp_rel: str
):
    inverts: dict[str, float] = {}
    for name, row in junctions_df.iterrows():
        inverts[name] = float(row[_ss.JUNC_INVERT_ELEV])
    for name, row in outfalls_df.iterrows():
        inverts[name] = float(row[_ss.OUTFALL_INVERT_ELEV])

    for row in conduits_df.itertuples():
        if row.InletNode not in coords_df.index or row.OutletNode not in coords_df.index:
            continue
        p_in = (float(coords_df.at[row.InletNode, _ss.COORDS_X]), float(coords_df.at[row.InletNode, _ss.COORDS_Y]))
        p_out = (float(coords_df.at[row.OutletNode, _ss.COORDS_X]), float(coords_df.at[row.OutletNode, _ss.COORDS_Y]))
        with prov.artist(
            axes_id="ax_hydraulics",
            kind="line2d",
            note=f"conduit {row.Index}: {row.InletNode} → {row.OutletNode}",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=swmm_inp_rel, kind="conduit_coords", link_id=str(row.Index))
            a.add_swmm_channel("y", swmm_inp=swmm_inp_rel, kind="conduit_coords", link_id=str(row.Index))
            ax.plot(
                [p_in[0], p_out[0]],
                [p_in[1], p_out[1]],
                color=hp.conduit_color,
                linewidth=hp.conduit_linewidth,
                zorder=4,
            )
        length_m = float(getattr(row, "Length", 0.0))
        inv_in = inverts.get(row.InletNode)
        inv_out = inverts.get(row.OutletNode)
        if length_m > 0 and inv_in is not None and inv_out is not None:
            slope_pct = 100.0 * (inv_in - inv_out) / length_m
            mx = (p_in[0] + p_out[0]) / 2.0
            my = (p_in[1] + p_out[1]) / 2.0
            ax.annotate(
                f"{row.Index}\nSlope: {slope_pct:.2f}%",
                xy=(mx, my),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=hp.slope_label_fontsize,
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
            )


def _collect_connected_nodes(conduits_df) -> set[str]:
    nodes: set[str] = set()
    for row in conduits_df.itertuples():
        nodes.add(row.InletNode)
        nodes.add(row.OutletNode)
    return nodes


def _draw_node_labels(ax, coords_df, junctions_df, outfalls_df, connected_nodes, hp):
    label_offset = hp.node_label_offset
    rows = []
    for name, row in junctions_df.iterrows():
        if name not in coords_df.index:
            continue
        invert = float(row[_ss.JUNC_INVERT_ELEV])
        maxd = float(row.get(_ss.JUNC_MAX_DEPTH, 0.0))
        rim = invert + maxd
        rows.append((name, invert, rim, "junction"))
    for name, row in outfalls_df.iterrows():
        if name not in coords_df.index:
            continue
        rows.append((name, float(row[_ss.OUTFALL_INVERT_ELEV]), None, "outfall"))
    for name, invert, rim, kind in rows:
        x = float(coords_df.at[name, _ss.COORDS_X])
        y = float(coords_df.at[name, _ss.COORDS_Y])
        dx, dy = label_offset
        if kind == "outfall":
            label_text = f"{name}"
        elif rim is not None:
            label_text = f"{name}\nRim: {rim:.2f}\nInv: {invert:.2f}"
        else:
            label_text = f"{name}\nInv: {invert:.2f}"
        ax.annotate(
            label_text,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=hp.node_label_fontsize,
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
        )


# ---------------------------------------------------------------------------
# DEM panel — elevation raster + water-level BC overlay
# ---------------------------------------------------------------------------


def _draw_elevation_panel(
    ax,
    dem,
    dem_bounds,
    bc_path,
    bc_rel,
    target_crs,
    map_cfg,
    prov,
    dem_source: str,
    vertical_crs_epsg: int | None = None,
    dem_cmap_override: str | None = None,
    dem_over_color_override: str | None = None,
):
    from matplotlib.lines import Line2D

    dem_squeezed = dem.squeeze()
    arr = dem_squeezed.values
    valid = arr[np.isfinite(arr)]
    # Wall-aware vmin/vmax: walls can dominate the cell count -- in the synth
    # fixture (walls at DEM `_WALL_ELEV` ≈ 50 m) about 95% of cells are walls --
    # so a percentile-based bimodal detection fails there (median ≈ p95 ≈ 50).
    # Deliberately NOT percentile-based: walls are detected explicitly, as cells
    # at or above `ep.wall_threshold_fraction` of the global max, and vmin/vmax
    # span only the remaining modeled area, so the corridor's interior gradient +
    # dropoff occupy the full color range. Walls take `cmap.set_over`
    # (`ep.over_color`) and the colorbar's `extend="max"` arrow makes the
    # modeled-area extent unambiguous on the figure.
    ep = map_cfg.elevation_panel
    # Dual-source DEM style: publication static_cfg overrides ep.cmap/ep.over_color
    # when provided; None falls back to the report elevation-panel defaults.
    _dem_cmap_name = dem_cmap_override if dem_cmap_override is not None else ep.cmap
    _dem_over_color = dem_over_color_override if dem_over_color_override is not None else ep.over_color
    if valid.size:
        arr_max = float(valid.max())
        wall_threshold = arr_max * ep.wall_threshold_fraction if arr_max > 0 else 1.0
        modeled = valid[valid < wall_threshold]
        if modeled.size > 0:
            vmin = float(modeled.min())
            vmax = float(modeled.max())
        else:
            vmin, vmax = float(valid.min()), arr_max
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    # plt.get_cmap (matplotlib >=3.9 API; matplotlib.cm.get_cmap was removed),
    # mirroring per_sim_peak_flood_depth's publication branch.
    cmap = plt.get_cmap(_dem_cmap_name).copy()
    cmap.set_over(_dem_over_color)
    with prov.artist(
        axes_id="ax_dem",
        kind="image",
        note="DEM elevation raster",
    ) as a:
        a.add_xarray_channel(
            "z",
            dem_squeezed,
            source_path=dem_source,
            transform=f"modeled-area vmin/vmax clipping (walls → set_over {_dem_over_color})",
        )
        a.add_xarray_channel(
            "color",
            dem_squeezed,
            source_path=dem_source,
            transform=f"modeled-area vmin/vmax clipping (walls → set_over {_dem_over_color})",
            cmap=_dem_cmap_name,
            vmin=vmin,
            vmax=vmax,
            set_over=_dem_over_color,
        )
        im = ax.imshow(
            arr,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=(dem_bounds[0], dem_bounds[2], dem_bounds[1], dem_bounds[3]),
            origin="upper",
            aspect="equal",
        )
    cbar = plt.colorbar(im, ax=ax, shrink=ep.cbar_shrink, pad=ep.cbar_pad, extend="max")
    cbar.set_label(units.dem_elev_label(vertical_crs_epsg))

    legend_handles = []

    if bc_path is not None:
        from hhemt.report_renderers._provenance import (
            ProvenanceRef,
        )

        bc_gdf = gpd.read_file(bc_path)
        if bc_gdf.crs is not None:
            target_crs_str = target_crs.to_string() if hasattr(target_crs, "to_string") else str(target_crs)
            bc_ref = ProvenanceRef(
                source_path=bc_rel if bc_rel is not None else str(bc_path),
                variable="water_level_boundary",
                attrs={},
                transform=f"reproject to {target_crs_str}",
            )
            with prov.artist(
                axes_id="ax_dem",
                kind="line2d",
                note="water-level boundary line",
            ) as a:
                a.add_channel("x", bc_ref)
                a.add_channel("y", bc_ref)
                bc_gdf.to_crs(target_crs).plot(
                    ax=ax,
                    color=map_cfg.bc_color,
                    linewidth=ep.bc_line_width,
                )
            legend_handles.append(
                Line2D([], [], color=map_cfg.bc_color, linewidth=ep.bc_line_width, label="Water-level BC")
            )

    ax.set_title(DEM_PANEL_TITLE)
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc=map_cfg.legend_loc,
            bbox_to_anchor=map_cfg.legend_bbox_to_anchor,
            ncol=1,
            fontsize=map_cfg.legend_fontsize,
            framealpha=map_cfg.legend_framealpha,
        )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _master_renders_swmm(analysis: TRITONSWMM_analysis) -> bool:
    """Whether any listed adapter accepts a SWMM network, including member adapters."""

    def _enabled(a) -> set:
        try:
            return set(a._get_enabled_model_types())
        except Exception:
            return set()

    if getattr(analysis.cfg_analysis, "toggle_sensitivity_analysis", False):
        types: set = set()
        _sens = getattr(analysis, "sensitivity", None)
        subs = (all_members_for_reading_of(_sens) if _sens is not None else {}) or {}
        for sub in subs.values():
            types |= _enabled(sub)
        types |= _enabled(analysis)
        return any(registry.descriptor(key).accepts_input(ScenarioInput.SWMM_NETWORK) for key in types)
    return any(registry.descriptor(key).accepts_input(ScenarioInput.SWMM_NETWORK) for key in _enabled(analysis))


def _system_holding_present_dem(analysis: TRITONSWMM_analysis):
    """The system whose processed DEM and Manning's raster both exist on disk, chosen by a fixed rule.

    The resolution rule: the master system (``analysis._system``) when its own pair exists, so a bundle whose
    master resolution was built draws exactly what it drew before; otherwise the finest-resolution system among
    those the run executes (``hhemt.analysis._systems_run_by``) whose pair exists. Every candidate is a grid the bundle
    itself configured, so any one is a faithful picture of the inputs, and the finest is chosen because it is the
    most detailed one and the only deterministic pick when several were built. A DEM without its Manning's
    raster is skipped only where an enabled model reads that raster (``mannings_unneeded_reason`` is ``None``);
    the figure then draws both. Deliberately NOT a glob of every ``elevation_*m.dem`` in the
    system directory: that would also draw a stale raster left by an earlier configuration that no row of this
    bundle runs.

    Raises
    ------
    ProcessingError
        When no candidate has both rasters. The message names every DEM file asked for and every DEM present in
        the system directory, so the bundle's missing build step is visible from the report log alone.
    """
    from hhemt.analysis import _systems_run_by
    from hhemt.system import mannings_unneeded_reason

    master = analysis._system
    run_systems = sorted(
        (s for s in _systems_run_by(analysis) if s is not master),
        key=lambda s: s.cfg_system.target_dem_resolution,
    )
    candidates = [master, *run_systems]
    for system in candidates:
        mannings_ok = (
            mannings_unneeded_reason(system) is not None or Path(system.sys_paths.mannings_processed).is_file()
        )
        if Path(system.sys_paths.dem_processed).is_file() and mannings_ok:
            return system

    asked = sorted({str(Path(s.sys_paths.dem_processed)) for s in candidates})
    system_dirs = sorted({Path(s.sys_paths.dem_processed).parent for s in candidates})
    present = sorted(str(p) for d in system_dirs for p in d.glob("elevation_*m.dem"))
    raise ProcessingError(
        operation="system overview: no DEM with its Manning's raster exists for a resolution this analysis runs",
        filepath=Path(master.sys_paths.dem_processed),
        reason=(
            f"DEMs asked for: {', '.join(asked)}. "
            f"DEMs present in the system directory: {', '.join(present) if present else 'none'}. "
            "Run the system setup step that writes the processed DEM (and, where an enabled TRITON model reads it, "
            "the Manning's raster) for a resolution the sensitivity rows use."
        ),
    )


def _kept_inps(analysis) -> dict[str, Path]:
    """The INP copies the directory removal kept (own records, else the first removed member's moved records)."""
    from hhemt.scenario_records import kept_inp_paths, member_records_dir

    base = Path(analysis.analysis_paths.analysis_dir)
    kept = kept_inp_paths(base)
    if kept:
        return kept
    sens = getattr(analysis, "sensitivity", None)
    for member_id in sorted(getattr(sens, "recorded_members", {}) or {}):
        kept = kept_inp_paths(member_records_dir(base, member_id))
        if kept:
            return kept
    return {}


def _resolve_inp_sources(analysis: TRITONSWMM_analysis) -> tuple[Path, Path]:
    """Return `(hydro_inp, hydraulics_inp)`, the `.inp` each SWMM panel reads.

    The separate hydrology and hydraulics `.inp` files are used when both
    exist. Otherwise a single existing file serves BOTH panels, tried in the
    order combined `swmm_full_inp`, hydrology-only, hydraulics-only; the panels
    still render, but their `source_path` provenance entries cite the same
    file. Raises FileNotFoundError when none of the three exists. The paths
    come from the first sim of the analysis, or, for a sensitivity master,
    from the first sim of its first sub-analysis.
    """

    def _pick(scenario_paths) -> tuple[Path, Path]:
        full = getattr(scenario_paths, "swmm_full_inp", None)
        full_path = Path(full) if full and Path(full).exists() else None
        hydro = getattr(scenario_paths, "swmm_hydro_inp", None)
        hydro_path = Path(hydro) if hydro and Path(hydro).exists() else None
        hydraulics = getattr(scenario_paths, "swmm_hydraulics_inp", None)
        hydraulics_path = Path(hydraulics) if hydraulics and Path(hydraulics).exists() else None
        if hydro_path is not None and hydraulics_path is not None:
            return hydro_path, hydraulics_path
        if full_path is not None:
            return full_path, full_path
        if hydro_path is not None:
            return hydro_path, hydro_path
        if hydraulics_path is not None:
            return hydraulics_path, hydraulics_path
        # Every scenario directory may have been removed after its results were verified into the tree (D24 (e));
        # the removal keeps one copy of each prepared INP beside the records, and the panels read that.
        kept = _kept_inps(analysis)
        if "hydro" in kept and "hydraulics" in kept:
            return kept["hydro"], kept["hydraulics"]
        for kind in ("full", "hydro", "hydraulics"):
            if kind in kept:
                return kept[kind], kept[kind]
        raise FileNotFoundError(
            "system_overview renderer requires at least one of "
            "swmm_full_inp / swmm_hydro_inp / swmm_hydraulics_inp to exist"
        )

    if getattr(analysis.cfg_analysis, "toggle_sensitivity_analysis", False):
        # Every member, removed ones included; the first ACTIVE member is preferred because a removed member's
        # prepared inputs were removed with its directory and `_pick` reads them.
        subs = all_members_for_reading_of(analysis.sensitivity)
        first_sub = next((s for s in subs.values() if not getattr(s, "is_recorded_member", False)), None)
        if first_sub is None:
            first_sub = subs[next(iter(subs))]
        return _pick(first_sub._retrieve_sim_runs(0)._scenario.scen_paths)
    return _pick(analysis._retrieve_sim_runs(0)._scenario.scen_paths)


def _draw_static_subplot_label(ax, static_cfg) -> None:
    """Draw the publication panel label (`StaticPlotBaseConfig.subplot_label`) at the axes' upper left.

    The four static renderers call this on their first panel. A None `subplot_label`
    (the default) or no `static_cfg` draws nothing, so the figure is today's. The size
    is the `FontTarget.subplot_label` entry of `static_cfg.font_sizes`.
    """
    if static_cfg is None or static_cfg.subplot_label is None:
        return
    from hhemt.config.viz_vocabulary import FontTarget

    ax.text(
        0.0,
        1.02,
        static_cfg.subplot_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=static_cfg.font_sizes[FontTarget.subplot_label],
        fontweight="bold",
    )


def _apply_rcparams(report_cfg: report_config) -> None:
    fd = report_cfg.figure_defaults
    plt.rcParams.update(
        {
            "font.family": fd.font_family,
            "font.size": fd.font_size,
            "figure.dpi": fd.dpi,
            "savefig.dpi": fd.savefig_dpi,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ===========================================================================
# Plotly branch (taken when static_backend == "plotly", the report default, and
# no static_cfg) — carries the same information as the matplotlib branch above.
# Where the two differ (the DEM color range and wall overlay, and the map
# bounds), the difference is stated at the helper that makes it.
# ===========================================================================


def _build_system_overview_figure(
    output_path: Path,
    source_paths: list[Path],
    *,
    analysis_dir,
    dem,
    dem_bounds,
    mannings,
    mannings_rel: str,
    mannings_res,
    mannings_needed: bool = True,
    hydro_model,
    hydraulics_model,
    hydro_rel: str,
    hydraulics_rel: str,
    dem_rel: str,
    bc_path,
    bc_rel,
    target_crs,
    map_cfg,
    manifest_data,
    prov,
    plotly_js_mode: str,
    dem_building_height: float | None = None,
    dem_outside_watershed_height: float | None = None,
    vertical_crs_epsg: int | None = None,
):
    # Side-effect import: registers `triton_journal` Plotly template.
    from hhemt.report_renderers import _plotly_theme  # noqa: F401
    from hhemt.report_renderers._figure_emission import (
        emit_plot_with_sources,
    )

    # Model-parametric GRID. Top row = TRITON DEM + Mannings, present for BOTH arms
    # so the same-named DEM/Mannings panels occupy identical cells/aspect whichever
    # model is rendered. A coupled master adds a second row of Hydrology +
    # Hydraulics → 2×2; a pure-TRITON master is the top row alone → 1×2. `_cells` is
    # row-major so make_subplots' positional `subplot_titles` and the equal-aspect loop
    # index each cell correctly.
    _coupled = hydro_model is not None and hydraulics_model is not None
    _cells: list[tuple[int, int, str]] = [
        (1, 1, DEM_PANEL_TITLE),
        (1, 2, MANNINGS_PANEL_TITLE if mannings_needed else ""),
    ]
    if _coupled:
        _cells += [(2, 1, HYDROLOGY_PANEL_TITLE), (2, 2, HYDRAULICS_PANEL_TITLE)]
    _nrows = 2 if _coupled else 1
    _ncols = 2
    fig = make_subplots(
        rows=_nrows,
        cols=_ncols,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.13,
        vertical_spacing=0.12,
        subplot_titles=tuple(name for _, _, name in _cells),
    )
    fig.update_layout(
        template="triton_journal",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=90),
        height=1040 if _coupled else 560,
        plot_bgcolor="white",
    )
    # Lock equal-aspect on all panels and pin them to the padded square
    # `panel_bounds` computed below.
    # Axis titles label the projected CRS so readers can identify the
    # seven-digit easting/northing values; the CRS authority string is
    # appended to the DEM cell's x-title to show once across the figure.
    crs_authority = target_crs.to_string() if hasattr(target_crs, "to_string") else str(target_crs)
    # Panel bounds: square + padded + encompass all SWMM nodes so left-edge
    # nodes (e.g., upstream-most subcatchment outfalls) are not clipped.
    # compute_padded_square_bounds tolerates None models (pure-TRITON): it reduces to a
    # padded square around the DEM extent alone.
    panel_bounds = compute_padded_square_bounds(
        dem_bounds,
        hydro_model,
        hydraulics_model,
        padding_frac=0.02,
    )
    for _pr, col, _name in _cells:
        if not mannings_needed and (_pr, col) == (1, 2):
            # No enabled TRITON model reads the raster: hide the empty cell, whose axes would otherwise draw a
            # frame and anchor a scale to nothing. The other cells keep their axis ids (the grid keeps two columns).
            fig.update_xaxes(visible=False, row=1, col=2)
            fig.update_yaxes(visible=False, row=1, col=2)
            continue
        # Plotly numbers subplot axes row-major: (1,1)->x1, (1,2)->x2, (2,1)->x3, (2,2)->x4.
        _axis_idx = (_pr - 1) * _ncols + col
        _is_dem = _pr == 1 and col == 1
        x_title = f"Easting (m), {crs_authority}" if _is_dem else "Easting (m)"
        x_kwargs = dict(
            range=[panel_bounds[0], panel_bounds[2]],
            title_text=x_title,
            row=_pr,
            col=col,
        )
        # Defensively link x-axes via `matches="x"` so pan/zoom on any panel
        # synchronizes the others (Plotly's `shared_xaxes=True` in
        # `make_subplots` was observed not to emit the `matches` property on a
        # rendered report; not re-checked against the pinned Plotly version).
        if _axis_idx > 1:
            x_kwargs["matches"] = "x"
        # `constrain="domain"` on both axes: when `scaleanchor` enforces 1:1
        # data aspect, Plotly defaults to *expanding the range* to fill the
        # subplot's plot area. `constrain="domain"` shrinks the rendered
        # domain instead, keeping the data range exactly at panel_bounds.
        x_kwargs["constrain"] = "domain"
        fig.update_xaxes(**x_kwargs)
        fig.update_yaxes(
            range=[panel_bounds[1], panel_bounds[3]],
            scaleanchor=f"x{_axis_idx}",
            scaleratio=1.0,
            constrain="domain",
            title_text="Northing (m)" if col == 1 else None,
            row=_pr,
            col=col,
        )

    # Top row: DEM (1,1) + Mannings (1,2) — both arms. Bottom row (coupled only):
    # Hydrology (2,1) + Hydraulics (2,2). Each top-row raster carries its OWN colorbar
    # (elevation vs Manning's n are distinct quantities): DEM's docks in the mid-gutter
    # right of col 1, Mannings' at the far right. In a 2×2 they are shortened and raised
    # to the top-row band; in a 1×2 they span the full height. The y and len values
    # below are hand-set placements, not derived from the layout.
    _top_cbar_y = 0.79 if _coupled else None
    _top_cbar_len = 0.42 if _coupled else 0.9
    _draw_elevation_panel_plotly(
        fig,
        dem,
        dem_bounds,
        bc_path,
        bc_rel,
        target_crs,
        map_cfg,
        prov,
        dem_source=dem_rel,
        col=1,
        row=1,
        cbar_x=0.44,
        cbar_y=_top_cbar_y,
        cbar_len=_top_cbar_len,
        dem_building_height=dem_building_height,
        dem_outside_watershed_height=dem_outside_watershed_height,
        vertical_crs_epsg=vertical_crs_epsg,
    )
    if mannings_needed:
        _draw_mannings_panel_plotly(
            fig,
            mannings,
            mannings_rel,
            mannings_res,
            prov,
            row=1,
            col=2,
            cbar_x=1.01,
            cbar_y=_top_cbar_y,
            cbar_len=_top_cbar_len,
        )
    if _coupled:
        _draw_hydrology_panel_plotly(
            fig,
            hydro_model,
            hydro_rel,
            map_cfg,
            prov,
            col=1,
            row=2,
        )
        _draw_hydraulics_panel_plotly(
            fig,
            hydraulics_model,
            hydraulics_rel,
            map_cfg,
            prov,
            col=2,
            row=2,
        )

    # Filter the default Plotly modebar to the buttons that serve a
    # pinned-aspect spatial figure (zoom / pan / reset / static export). Drops
    # lasso/select/spike-lines/compare-on-hover, which add keyboard Tab-stops
    # with no use for this figure. `toImageButtonOptions` makes the modebar
    # download button export SVG in the viewer's browser; that export is
    # independent of the kaleido SVG sibling file written below.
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
            "filename": "system_overview",
            "scale": 2,
        },
    }
    return (
        fig,
        emit_plot_with_sources,
        plotly_config,
        output_path,
        source_paths,
        analysis_dir,
        manifest_data,
        prov,
        plotly_js_mode,
    )


def _render_plotly_branch(
    output_path: Path,
    source_paths: list[Path],
    *,
    analysis_dir,
    dem,
    dem_bounds,
    mannings,
    mannings_rel: str,
    mannings_res,
    mannings_needed: bool = True,
    hydro_model,
    hydraulics_model,
    hydro_rel: str,
    hydraulics_rel: str,
    dem_rel: str,
    bc_path,
    bc_rel,
    target_crs,
    map_cfg,
    manifest_data,
    prov,
    plotly_js_mode: str,
    dem_building_height: float | None = None,
    dem_outside_watershed_height: float | None = None,
    vertical_crs_epsg: int | None = None,
) -> Path:
    (
        fig,
        emit_plot_with_sources,
        plotly_config,
        output_path,
        source_paths,
        analysis_dir,
        manifest_data,
        prov,
        plotly_js_mode,
    ) = _build_system_overview_figure(
        output_path,
        source_paths,
        analysis_dir=analysis_dir,
        dem=dem,
        dem_bounds=dem_bounds,
        mannings=mannings,
        mannings_rel=mannings_rel,
        mannings_res=mannings_res,
        mannings_needed=mannings_needed,
        hydro_model=hydro_model,
        hydraulics_model=hydraulics_model,
        hydro_rel=hydro_rel,
        hydraulics_rel=hydraulics_rel,
        dem_rel=dem_rel,
        bc_path=bc_path,
        bc_rel=bc_rel,
        target_crs=target_crs,
        map_cfg=map_cfg,
        manifest_data=manifest_data,
        prov=prov,
        plotly_js_mode=plotly_js_mode,
        dem_building_height=dem_building_height,
        dem_outside_watershed_height=dem_outside_watershed_height,
        vertical_crs_epsg=vertical_crs_epsg,
    )
    html_text = pio.to_html(
        fig,
        include_plotlyjs=plotly_js_mode,
        full_html=True,
        config=plotly_config,
    )
    # Inject an accessible <title> tag so screen-readers narrating the
    # iframe-embedded figure announce the document name rather than the URL.
    # The doc title names the panels actually rendered — DEM + Mannings for
    # a pure-TRITON master; DEM + Mannings + Hydrology + Hydraulics (2×2) when coupled.
    _title_panels = "TRITON DEM"
    if mannings_needed:
        _title_panels += ", Manning's n"
    if hydro_model is not None and hydraulics_model is not None:
        _title_panels += ", Hydrology, Hydraulics"
    html_text = html_text.replace(
        '<head><meta charset="utf-8" /></head>',
        f'<head><meta charset="utf-8" /><title>System overview: {_title_panels}</title></head>',
        1,
    )

    # Sibling SVG export for journal-supplement archival. Best-effort: kaleido
    # (the Plotly static-export engine, a core dependency) can still raise at
    # runtime — if the export raises, log and continue; the HTML deliverable
    # remains valid.
    try:
        # The coupled 2×2 grid is taller than the pure-TRITON 1×2 row.
        _svg_height = 1000 if (hydro_model is not None and hydraulics_model is not None) else 600
        fig.write_image(
            output_path.with_suffix(".svg"),
            engine="kaleido",
            width=1200,
            height=_svg_height,
            scale=1,
        )
    except Exception as exc:  # noqa: BLE001 — Kaleido failure is non-fatal
        import logging

        logging.getLogger(__name__).warning(
            "Kaleido SVG export skipped for %s: %s",
            output_path.with_suffix(".svg"),
            exc,
        )

    return emit_plot_with_sources(
        html_text,
        output_path,
        source_paths,
        analysis_dir=analysis_dir,
        output_format="html",
        manifest_data=manifest_data,
        provenance=prov,
    )


def _draw_hydrology_panel_plotly(
    fig,
    hydro_model,
    hydro_rel: str,
    map_cfg,
    prov,
    *,
    col: int,
    row: int = 1,
) -> None:
    _prow = row  # capture the panel row before any iterrows/itertuples loop shadows `row`
    hp = map_cfg.hydrology_panel
    coords_df = hydro_model.inp.coordinates
    subcatch_df = getattr(hydro_model.inp, "subcatchments", None)
    polygons_df = getattr(hydro_model.inp, "polygons", None)

    polygon_x: list[float | None] = []
    polygon_y: list[float | None] = []
    drainage_x: list[float | None] = []
    drainage_y: list[float | None] = []
    outlet_xs: list[float] = []
    outlet_ys: list[float] = []
    outlet_names: list[str] = []
    drew_any = False

    if polygons_df is not None and len(polygons_df) > 0:
        for sc_name in polygons_df.index.unique():
            rows = polygons_df.loc[[sc_name]]
            verts = list(
                zip(
                    rows[_ss.COORDS_X].astype(float),
                    rows[_ss.COORDS_Y].astype(float),
                    strict=True,
                )
            )
            if len(verts) < 3:
                continue
            with prov.artist(
                axes_id="ax_hydro_plotly",
                kind="scatter_path",
                note=f"subcatchment polygon {sc_name}",
            ) as a:
                a.add_swmm_channel(
                    "x",
                    swmm_inp=hydro_rel,
                    kind="subcatchment_polygon",
                    node_id=str(sc_name),
                )
                a.add_swmm_channel(
                    "y",
                    swmm_inp=hydro_rel,
                    kind="subcatchment_polygon",
                    node_id=str(sc_name),
                )
                # Close polygon by repeating first vertex.
                xs = [v[0] for v in verts] + [verts[0][0], None]
                ys = [v[1] for v in verts] + [verts[0][1], None]
                polygon_x.extend(xs)
                polygon_y.extend(ys)
            drew_any = True

            if subcatch_df is None or sc_name not in subcatch_df.index:
                continue
            outlet_name = subcatch_df.at[sc_name, _ss.SUBCATCH_OUTLET]
            if outlet_name not in coords_df.index:
                continue
            cx = sum(v[0] for v in verts) / len(verts)
            cy = sum(v[1] for v in verts) / len(verts)
            ox = float(coords_df.at[outlet_name, _ss.COORDS_X])
            oy = float(coords_df.at[outlet_name, _ss.COORDS_Y])
            with prov.artist(
                axes_id="ax_hydro_plotly",
                kind="scatter_path",
                note=f"drainage line: {sc_name} → {outlet_name}",
            ) as a:
                a.add_swmm_channel(
                    "x",
                    swmm_inp=hydro_rel,
                    kind="subcatchment_outlet",
                    node_id=str(sc_name),
                )
                a.add_swmm_channel(
                    "y",
                    swmm_inp=hydro_rel,
                    kind="subcatchment_outlet",
                    node_id=str(sc_name),
                )
                drainage_x.extend([cx, ox, None])
                drainage_y.extend([cy, oy, None])
            if str(outlet_name) not in outlet_names:
                outlet_names.append(str(outlet_name))
                outlet_xs.append(ox)
                outlet_ys.append(oy)

    if drew_any:
        with prov.artist(
            axes_id="ax_hydro_plotly",
            kind="scatter_path",
            note="subcatchment polygons (consolidated trace; per-polygon channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=polygon_x,
                    y=polygon_y,
                    mode="lines",
                    line=dict(
                        color=hp.subcatchment_edge_color,
                        width=hp.subcatchment_linewidth,
                    ),
                    name="Subcatchments",
                    legendgroup="hydrology",
                    hoverinfo="skip",
                ),
                row=_prow,
                col=col,
            )
        with prov.artist(
            axes_id="ax_hydro_plotly",
            kind="scatter_path",
            note="drainage lines (consolidated trace; per-line channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=drainage_x,
                    y=drainage_y,
                    mode="lines",
                    line=dict(
                        color=hp.drainage_line_color,
                        width=hp.drainage_line_width,
                        dash="dash" if hp.drainage_line_style in ("--", ":", "dashed") else "solid",
                    ),
                    name="Drains to",
                    legendgroup="hydrology",
                    hoverinfo="skip",
                ),
                row=_prow,
                col=col,
            )
    if outlet_xs:
        with prov.artist(
            axes_id="ax_hydro_plotly",
            kind="scatter",
            note=f"subcatchment outlet markers ({len(outlet_xs)})",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=hydro_rel, kind="outlet_node_coords")
            a.add_swmm_channel("y", swmm_inp=hydro_rel, kind="outlet_node_coords")
            fig.add_trace(
                go.Scatter(
                    x=outlet_xs,
                    y=outlet_ys,
                    mode="markers",
                    marker=dict(
                        symbol="circle",
                        size=_plotly_junction_marker_size(map_cfg),
                        color=hp.outlet_marker_fill,
                        line=dict(color="black", width=hp.outlet_marker_edgewidth),
                    ),
                    name="Subcatchment outlets",
                    legendgroup="hydrology",
                    customdata=outlet_names,
                    hovertemplate=(
                        "<b>%{customdata}</b> (outlet)<br>Easting: %{x:.1f} m<br>Northing: %{y:.1f} m<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=_prow,
                col=col,
            )


def _plotly_node_marker_size(map_cfg) -> int:
    """Outfall-marker size (the larger of the two Plotly node markers).

    Outlets + junctions render at HALF this size via
    `_plotly_junction_marker_size`. Outfalls render at this full size.
    Derived from `hydrology_panel.outlet_marker_size` so a single cfg knob
    governs every node marker in the Plotly system_overview.
    """
    return max(int(map_cfg.hydrology_panel.outlet_marker_size**0.5 * 2), 4)


def _plotly_junction_marker_size(map_cfg) -> int:
    """Junction-and-outlet marker size — 50% of the outfall size.

    Shared by the hydrology-panel subcatchment outlets and the
    hydraulics-panel junctions so a single variable controls both, and
    the two panels' small node markers can never drift to different sizes.
    """
    return max(int(_plotly_node_marker_size(map_cfg) * 0.5), 2)


def _draw_hydraulics_panel_plotly(
    fig,
    hydraulics_model,
    hydraulics_rel: str,
    map_cfg,
    prov,
    *,
    col: int,
    row: int = 1,
) -> None:
    _prow = row  # capture the panel row before any iterrows/itertuples loop shadows `row`
    hp = map_cfg.hydraulics_panel
    # Outfalls render at the full unified node-marker size.
    # Junctions render at 50% of that size; the same helper is used by
    # the hydrology-panel subcatchment-outlet trace so a single variable
    # governs both blue-dot families across both panels.
    hp_node_size = _plotly_node_marker_size(map_cfg)
    hp_junction_size = _plotly_junction_marker_size(map_cfg)
    coords_df = hydraulics_model.inp.coordinates
    junctions_df = _without_injected_dummy_chain(hydraulics_model.inp.junctions)
    outfalls_df = _without_injected_dummy_chain(hydraulics_model.inp.outfalls)
    conduits_df = _without_injected_dummy_chain(hydraulics_model.inp.conduits)

    inverts: dict[str, float] = {}
    for name, row in junctions_df.iterrows():
        inverts[name] = float(row[_ss.JUNC_INVERT_ELEV])
    for name, row in outfalls_df.iterrows():
        inverts[name] = float(row[_ss.OUTFALL_INVERT_ELEV])

    conduit_x: list[float | None] = []
    conduit_y: list[float | None] = []
    slope_xs: list[float] = []
    slope_ys: list[float] = []
    slope_texts: list[str] = []
    # Conduit midpoint hover surface (Plotly polylines cannot mix per-feature
    # hover with None-separated coords; expose each conduit's attributes via
    # an invisible-marker midpoint trace overlaid on the polyline).
    midpoint_xs: list[float] = []
    midpoint_ys: list[float] = []
    midpoint_customdata: list[list] = []

    for row in conduits_df.itertuples():
        if row.InletNode not in coords_df.index or row.OutletNode not in coords_df.index:
            continue
        p_in = (
            float(coords_df.at[row.InletNode, _ss.COORDS_X]),
            float(coords_df.at[row.InletNode, _ss.COORDS_Y]),
        )
        p_out = (
            float(coords_df.at[row.OutletNode, _ss.COORDS_X]),
            float(coords_df.at[row.OutletNode, _ss.COORDS_Y]),
        )
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="scatter_path",
            note=f"conduit {row.Index}: {row.InletNode} → {row.OutletNode}",
        ) as a:
            a.add_swmm_channel(
                "x",
                swmm_inp=hydraulics_rel,
                kind="conduit_coords",
                link_id=str(row.Index),
            )
            a.add_swmm_channel(
                "y",
                swmm_inp=hydraulics_rel,
                kind="conduit_coords",
                link_id=str(row.Index),
            )
            conduit_x.extend([p_in[0], p_out[0], None])
            conduit_y.extend([p_in[1], p_out[1], None])
        length_m = float(getattr(row, "Length", 0.0))
        inv_in = inverts.get(row.InletNode)
        inv_out = inverts.get(row.OutletNode)
        mid_x = (p_in[0] + p_out[0]) / 2.0
        mid_y = (p_in[1] + p_out[1]) / 2.0
        if length_m > 0 and inv_in is not None and inv_out is not None:
            slope_pct = 100.0 * (inv_in - inv_out) / length_m
            slope_xs.append(mid_x)
            slope_ys.append(mid_y)
            slope_texts.append(f"{row.Index}<br>Slope: {slope_pct:.2f}%")
        else:
            slope_pct = float("nan")
        midpoint_xs.append(mid_x)
        midpoint_ys.append(mid_y)
        midpoint_customdata.append(
            [
                str(row.Index),
                slope_pct,
                length_m,
                float(inv_in) if inv_in is not None else float("nan"),
                float(inv_out) if inv_out is not None else float("nan"),
            ]
        )

    if conduit_x:
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="scatter_path",
            note="SWMM conduit lines (consolidated trace; per-conduit channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=conduit_x,
                    y=conduit_y,
                    mode="lines",
                    line=dict(color=hp.conduit_color, width=hp.conduit_linewidth),
                    name="Conduits",
                    legendgroup="hydraulics",
                    hoverinfo="skip",
                ),
                row=_prow,
                col=col,
            )
    if midpoint_xs:
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="scatter",
            note="conduit midpoint hover markers (consolidated trace; per-conduit channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=midpoint_xs,
                    y=midpoint_ys,
                    mode="markers",
                    marker=dict(size=6, color="rgba(0,0,0,0)"),
                    customdata=midpoint_customdata,
                    hovertemplate=(
                        "<b>Conduit %{customdata[0]}</b><br>"
                        "Slope: %{customdata[1]:.2f}%<br>"
                        "Length: %{customdata[2]:.1f} m<br>"
                        "Inv in: %{customdata[3]:.2f} m<br>"
                        "Inv out: %{customdata[4]:.2f} m"
                        "<extra></extra>"
                    ),
                    name="Conduit details (hover)",
                    legendgroup="hydraulics",
                    showlegend=False,
                ),
                row=_prow,
                col=col,
            )
    if slope_xs:
        # Hidden by default (legend-toggleable) — the 1000+ text labels overlap
        # at default zoom and obscure the conduit/node geometry. Click the legend
        # entry "Conduit slopes" to show them.
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="text",
            note="conduit slope text labels (consolidated trace; per-conduit channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=slope_xs,
                    y=slope_ys,
                    mode="text",
                    text=slope_texts,
                    textposition="top right",
                    textfont=dict(size=hp.slope_label_fontsize),
                    name="Conduit slopes",
                    legendgroup="hydraulics_labels",
                    hoverinfo="skip",
                    showlegend=True,
                    visible="legendonly",
                ),
                row=_prow,
                col=col,
            )

    if len(junctions_df):
        jx = [float(coords_df.at[n, _ss.COORDS_X]) for n in junctions_df.index]
        jy = [float(coords_df.at[n, _ss.COORDS_Y]) for n in junctions_df.index]
        j_customdata = []
        for n in junctions_df.index:
            inv_j = float(junctions_df.at[n, _ss.JUNC_INVERT_ELEV])
            maxd = float(junctions_df.at[n, _ss.JUNC_MAX_DEPTH])
            j_customdata.append([str(n), inv_j, inv_j + maxd])
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="scatter",
            note=f"junctions ({len(junctions_df)})",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=hydraulics_rel, kind="junction_coords")
            a.add_swmm_channel("y", swmm_inp=hydraulics_rel, kind="junction_coords")
            fig.add_trace(
                go.Scatter(
                    x=jx,
                    y=jy,
                    mode="markers",
                    marker=dict(
                        symbol="circle",
                        size=hp_junction_size,
                        color=hp.junction_fill,
                        line=dict(
                            color="black",
                            width=hp.junction_marker_edgewidth,
                        ),
                    ),
                    name="Junctions",
                    legendgroup="hydraulics",
                    customdata=j_customdata,
                    hovertemplate=(
                        "<b>Junction %{customdata[0]}</b><br>"
                        "Invert: %{customdata[1]:.2f} m<br>"
                        "Rim: %{customdata[2]:.2f} m"
                        "<extra></extra>"
                    ),
                ),
                row=_prow,
                col=col,
            )

    if len(outfalls_df):
        ox = [float(coords_df.at[n, _ss.COORDS_X]) for n in outfalls_df.index]
        oy = [float(coords_df.at[n, _ss.COORDS_Y]) for n in outfalls_df.index]
        o_customdata = [[str(n), float(outfalls_df.at[n, _ss.OUTFALL_INVERT_ELEV])] for n in outfalls_df.index]
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="scatter",
            note=f"outfalls ({len(outfalls_df)})",
        ) as a:
            a.add_swmm_channel("x", swmm_inp=hydraulics_rel, kind="outfall_coords")
            a.add_swmm_channel("y", swmm_inp=hydraulics_rel, kind="outfall_coords")
            fig.add_trace(
                go.Scatter(
                    x=ox,
                    y=oy,
                    mode="markers",
                    marker=dict(
                        # Explicit `triangle-up` (equivalent to the matplotlib
                        # `"^"` marker). Plotly's `triangle-up` is an
                        # equilateral triangle inscribed in the marker box.
                        symbol="triangle-up",
                        size=hp_node_size,
                        color=hp.outfall_fill,
                        line=dict(
                            color="black",
                            width=hp.outfall_marker_edgewidth,
                        ),
                    ),
                    name="Outfalls",
                    legendgroup="hydraulics_outfalls",
                    customdata=o_customdata,
                    hovertemplate=("<b>Outfall %{customdata[0]}</b><br>Invert: %{customdata[1]:.2f} m<extra></extra>"),
                ),
                row=_prow,
                col=col,
            )

    # Per-node Rim/Inv labels (matplotlib branch annotates each node).
    label_xs: list[float] = []
    label_ys: list[float] = []
    label_texts: list[str] = []
    for name, row in junctions_df.iterrows():
        if name not in coords_df.index:
            continue
        invert = float(row[_ss.JUNC_INVERT_ELEV])
        maxd = float(row.get(_ss.JUNC_MAX_DEPTH, 0.0))
        rim = invert + maxd
        label_xs.append(float(coords_df.at[name, _ss.COORDS_X]))
        label_ys.append(float(coords_df.at[name, _ss.COORDS_Y]))
        label_texts.append(f"{name}<br>Rim: {rim:.2f}<br>Inv: {invert:.2f}")
    for name, _row in outfalls_df.iterrows():
        if name not in coords_df.index:
            continue
        label_xs.append(float(coords_df.at[name, _ss.COORDS_X]))
        label_ys.append(float(coords_df.at[name, _ss.COORDS_Y]))
        label_texts.append(f"{name}")
    if label_xs:
        # Hidden by default (legend-toggleable) — see "Conduit slopes" above for
        # rationale. Click the legend entry "Node Rim/Inv labels" to show them.
        with prov.artist(
            axes_id="ax_hydraulics_plotly",
            kind="text",
            note="node Rim/Inv text labels (consolidated trace; per-node channels registered in inner loop)",
        ):
            fig.add_trace(
                go.Scatter(
                    x=label_xs,
                    y=label_ys,
                    mode="text",
                    text=label_texts,
                    textposition="bottom right",
                    textfont=dict(size=hp.node_label_fontsize),
                    name="Node Rim/Inv labels",
                    legendgroup="hydraulics_labels",
                    hoverinfo="skip",
                    showlegend=True,
                    visible="legendonly",
                ),
                row=_prow,
                col=col,
            )


def _draw_mannings_panel_plotly(
    fig,
    mannings,
    mannings_rel: str,
    mannings_res,
    prov,
    *,
    row: int,
    col: int,
    cbar_x: float = 1.005,
    cbar_y: float | None = None,
    cbar_len: float | None = None,
) -> None:
    """Manning's-n panel: a viridis ``go.Heatmap`` on the processed
    Manning's raster, pinned to the same panel bounds + equal-aspect treatment as the
    DEM panel (the caller sets the axis range/scaleanchor). Mirrors
    ``_draw_elevation_panel_plotly``'s cell-center coordinate construction; no
    building/wall masking (Manning's has no sentinel-fill cells)."""
    _prow = row
    m = mannings.squeeze()
    arr = m.values
    valid = arr[np.isfinite(arr)]
    vmin = float(valid.min()) if valid.size else 0.0
    vmax = float(valid.max()) if valid.size else 1.0
    xs = m[m.rio.x_dim].values
    # The y vector is the raster's own (cell-centre) y coordinate, decreasing for a
    # north-up raster, so rows render top-to-bottom, matching the DEM panel.
    ys = m[m.rio.y_dim].values

    res_label = f"Manning's n<br>({mannings_res} m)" if mannings_res is not None else "Manning's n"
    _cbar = dict(title=res_label, x=cbar_x)
    if cbar_len is not None:
        _cbar["len"] = cbar_len
    if cbar_y is not None:
        _cbar["y"] = cbar_y
        _cbar["yanchor"] = "middle"
    with prov.artist(
        axes_id="ax_mannings_plotly",
        kind="image",
        note="Manning's-n raster",
    ) as a:
        a.add_xarray_channel(
            "z",
            m,
            source_path=mannings_rel,
            transform="viridis; vmin/vmax over finite cells",
        )
        fig.add_trace(
            go.Heatmap(
                z=arr,
                x0=float(xs[0]),
                dx=float(xs[1] - xs[0]),
                y0=float(ys[0]),
                dy=float(ys[1] - ys[0]),
                colorscale="Viridis",
                zmin=vmin,
                zmax=vmax,
                zauto=False,
                showscale=True,
                colorbar=_cbar,
                name="Manning's n",
                hovertemplate=("Manning's n: %{z:.3f}<br>Easting: %{x:.1f} m<br>Northing: %{y:.1f} m<extra></extra>"),
            ),
            row=_prow,
            col=col,
        )


def _draw_elevation_panel_plotly(
    fig,
    dem,
    dem_bounds,
    bc_path,
    bc_rel,
    target_crs,
    map_cfg,
    prov,
    *,
    dem_source: str,
    col: int,
    row: int = 1,
    cbar_x: float = 1.005,
    cbar_y: float | None = None,
    cbar_len: float | None = None,
    dem_building_height: float | None = None,
    dem_outside_watershed_height: float | None = None,
    vertical_crs_epsg: int | None = None,
) -> None:
    from hhemt.report_renderers._provenance import ProvenanceRef

    _prow = row
    ep = map_cfg.elevation_panel
    dem_squeezed = dem.squeeze()
    arr = dem_squeezed.values
    # Mask building cells (DEM gridcells whose elevation was assigned the
    # `cfg_system.dem_building_height` sentinel) BEFORE deriving vmin/vmax
    # so the colorbar range reflects ground elevations only. The walls and
    # bathtub fill are handled separately by the over-color overlay below.
    if dem_building_height is not None:
        valid_for_range = arr[np.isfinite(arr) & (arr != dem_building_height)]
    else:
        valid_for_range = arr[np.isfinite(arr)]
    if valid_for_range.size:
        vmin, vmax, wall_threshold = _resolve_dem_color_range(
            valid_for_range,
            ep,
        )
    else:
        vmin, vmax, wall_threshold = 0.0, 1.0, 1.0

    # Cfg-derived wall_threshold override (when at least one sentinel height is
    # set on cfg_system). The threshold separates "real elevation" cells from the
    # synthetic-fill cells -- the building height assigned to building-footprint
    # cells, and the outside-watershed bathtub elevation. Any cell at or above the
    # lower of whichever sentinels are set, minus the buffer below, is recolored to
    # `ep.over_color` (white by default) by the walls-overlay Heatmap.
    cfg_sentinels = [h for h in (dem_building_height, dem_outside_watershed_height) if h is not None]
    if cfg_sentinels:
        # Subtract `ep.wall_threshold_buffer_m` so coarsened-but-still-building
        # cells (DEM cells whose elevation falls below the strict sentinel due
        # to spatial resampling) are also flagged as walls. The default buffer,
        # 40 m on ElevationPanelStyle, yields a 40 m threshold for Norfolk's 80 m
        # building-height sentinel.
        wall_threshold = float(min(cfg_sentinels)) - float(ep.wall_threshold_buffer_m)

    # Two-heatmap overlay, sharing matplotlib's `cmap.set_over` MECHANISM (a
    # uniform over-color layer above a threshold) but not its threshold, which
    # differs as `_resolve_dem_color_range` states:
    # bottom layer shows modeled-area gradient (sentinel cells masked NaN);
    # top layer shows sentinel cells as a uniform color (`ep.over_color`,
    # white by default).
    arr_modeled = np.where(arr < wall_threshold, arr, np.nan)
    arr_walls = np.where(arr >= wall_threshold, 1.0, np.nan)

    # Build x/y coordinate vectors for the heatmap (cell centers).
    xs = dem_squeezed[dem_squeezed.rio.x_dim].values
    # DEM is origin="upper" in matplotlib. Here the y vector is the raster's own
    # (cell-centre) y coordinate, decreasing for a north-up raster, so the
    # Plotly Heatmap rows render top-to-bottom to match matplotlib's `extent` +
    # `origin="upper"` behavior.
    ys = dem_squeezed[dem_squeezed.rio.y_dim].values

    cmap_plotly = _matplotlib_cmap_to_plotly_colorscale(ep.cmap)
    with prov.artist(
        axes_id="ax_dem_plotly",
        kind="image",
        note="DEM elevation raster",
    ) as a:
        a.add_xarray_channel(
            "z",
            dem_squeezed,
            source_path=dem_source,
            transform=f"modeled-area vmin/vmax clipping (walls → {ep.over_color} overlay)",
        )
        a.add_xarray_channel(
            "color",
            dem_squeezed,
            source_path=dem_source,
            transform=f"modeled-area vmin/vmax clipping (walls → {ep.over_color} overlay)",
            cmap=ep.cmap,
            vmin=vmin,
            vmax=vmax,
            set_over=ep.over_color,
        )
        fig.add_trace(
            go.Heatmap(
                z=arr_modeled,
                x0=float(xs[0]),
                dx=float(xs[1] - xs[0]),
                y0=float(ys[0]),
                dy=float(ys[1] - ys[0]),
                colorscale=cmap_plotly,
                zmin=vmin,
                zmax=vmax,
                zauto=False,
                showscale=True,
                colorbar=dict(
                    title=units.dem_elev_label(vertical_crs_epsg),
                    len=(cbar_len if cbar_len is not None else ep.cbar_shrink),
                    x=cbar_x,
                    **({"y": cbar_y, "yanchor": "middle"} if cbar_y is not None else {}),
                ),
                name="DEM elevation (modeled area)",
                hovertemplate=("Elevation: %{z:.2f} m<br>Easting: %{x:.1f} m<br>Northing: %{y:.1f} m<extra></extra>"),
            ),
            row=_prow,
            col=col,
        )
        fig.add_trace(
            go.Heatmap(
                z=arr_walls,
                x0=float(xs[0]),
                dx=float(xs[1] - xs[0]),
                y0=float(ys[0]),
                dy=float(ys[1] - ys[0]),
                colorscale=[[0, ep.over_color], [1, ep.over_color]],
                zmin=0.0,
                zmax=1.0,
                zauto=False,
                showscale=False,
                showlegend=False,
                name="DEM walls",
                hovertemplate=(
                    "Wall / out-of-range cell<br>Easting: %{x:.1f} m<br>Northing: %{y:.1f} m<extra></extra>"
                ),
            ),
            row=_prow,
            col=col,
        )

    # Black bounding box around the TRITON DEM modeled-area extent: a 5-point
    # Scatter path tracing dem_bounds. Sits ON TOP of
    # the Heatmaps but BELOW the BC line so the user can
    # always see where the gridded modeled region begins/ends.
    with prov.artist(
        axes_id="ax_dem_plotly",
        kind="scatter_path",
        note="TRITON DEM modeled-extent bounding box",
    ) as a:
        a.add_channel(
            "x",
            ref=ProvenanceRef(
                source_path=dem_source,
                transform="rio.bounds[xmin..xmax]",
            ),
        )
        a.add_channel(
            "y",
            ref=ProvenanceRef(
                source_path=dem_source,
                transform="rio.bounds[ymin..ymax]",
            ),
        )
        fig.add_trace(
            go.Scatter(
                x=[dem_bounds[0], dem_bounds[2], dem_bounds[2], dem_bounds[0], dem_bounds[0]],
                y=[dem_bounds[1], dem_bounds[1], dem_bounds[3], dem_bounds[3], dem_bounds[1]],
                mode="lines",
                line=dict(color="black", width=1.5),
                name="TRITON DEM extent",
                showlegend=False,
                hoverinfo="skip",
            ),
            row=_prow,
            col=col,
        )

    if bc_path is not None:
        from hhemt.report_renderers._provenance import (
            ProvenanceRef,
        )

        bc_gdf = gpd.read_file(bc_path)
        if bc_gdf.crs is not None:
            target_crs_str = target_crs.to_string() if hasattr(target_crs, "to_string") else str(target_crs)
            bc_ref = ProvenanceRef(
                source_path=bc_rel if bc_rel is not None else str(bc_path),
                variable="water_level_boundary",
                attrs={},
                transform=f"reproject to {target_crs_str}",
            )
            with prov.artist(
                axes_id="ax_dem_plotly",
                kind="scatter_path",
                note="water-level boundary line",
            ) as a:
                a.add_channel("x", bc_ref)
                a.add_channel("y", bc_ref)
                bc_proj = bc_gdf.to_crs(target_crs)
                bc_x: list[float | None] = []
                bc_y: list[float | None] = []
                for geom in bc_proj.geometry:
                    if geom is None or geom.is_empty:
                        continue
                    if geom.geom_type == "MultiLineString":
                        for sub in geom.geoms:
                            xs_, ys_ = sub.xy
                            bc_x.extend([float(v) for v in xs_])
                            bc_y.extend([float(v) for v in ys_])
                            bc_x.append(None)
                            bc_y.append(None)
                    elif geom.geom_type == "LineString":
                        xs_, ys_ = geom.xy
                        bc_x.extend([float(v) for v in xs_])
                        bc_y.extend([float(v) for v in ys_])
                        bc_x.append(None)
                        bc_y.append(None)
                fig.add_trace(
                    go.Scatter(
                        x=bc_x,
                        y=bc_y,
                        mode="lines",
                        line=dict(
                            color=map_cfg.bc_color,
                            width=ep.bc_line_width,
                        ),
                        name="Water-level BC",
                        legendgroup="dem",
                        hovertemplate=(
                            "Water-level boundary<br>Easting: %{x:.1f} m<br>Northing: %{y:.1f} m<extra></extra>"
                        ),
                    ),
                    row=_prow,
                    col=col,
                )


def _matplotlib_marker_to_plotly(matplotlib_marker: str) -> str:
    """Map matplotlib marker strings to Plotly marker symbol names.

    1:1 transcription for common matplotlib markers (`s` for square, `^` for
    triangle-up, etc.). Falls back to "circle" for unrecognized markers —
    Plotly's default. Nothing calls it: the Plotly branch writes its marker
    symbols as literals (the outfall marker is `"triangle-up"`).
    """
    mapping = {
        "o": "circle",
        "s": "square",
        "^": "triangle-up",
        "v": "triangle-down",
        "D": "diamond",
        "*": "star",
        "+": "cross-thin",
        "x": "x-thin",
    }
    return mapping.get(matplotlib_marker, "circle")


def _matplotlib_cmap_to_plotly_colorscale(
    cmap_name: str,
    n_samples: int = 32,
) -> list[list]:
    """Sample a matplotlib named colormap into a Plotly colorscale list.

    Returns a list of `[t, "rgb(r,g,b)"]` entries with `t` in [0, 1]. This
    preserves the matplotlib visual identity (used by the static branch of
    this renderer) instead of falling back to a Plotly-named approximation.
    Important for cmaps without a Plotly equivalent — e.g., `terrain`. (The
    elevation panel's default, `ElevationPanelStyle.cmap`, is `cividis`.)
    """
    try:
        cmap = plt.get_cmap(cmap_name)
    except (ValueError, KeyError):
        cmap = plt.get_cmap("viridis")
    ts = np.linspace(0.0, 1.0, n_samples)
    colorscale: list[list] = []
    for t in ts:
        r, g, b, _ = cmap(float(t))
        colorscale.append([float(t), f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"])
    return colorscale


def _resolve_dem_color_range(
    valid_values: np.ndarray,
    ep,
    vmax_percentile: float = 90.0,
) -> tuple[float, float, float]:
    """Resolve (vmin, vmax, overlay_threshold) for the DEM heatmap.

    Approach: the dominant DEM regime is real elevations (low values). Walls
    and bathtub fill cluster well above the elevation regime. In one UVA
    bundle, real elevations clustered near 0–10 m with some high-terrain spots
    up to 80 m, while walls spanned 3000–9000 m and the bathtub fill was
    9999 m (measured when this approach was chosen; not re-measured here).
    In the synth fixture real elevations max near 10 m and walls/bathtub are
    50 m. In the synth fixture, restricting to cells below the midpoint
    `(arr_min + arr_max) / 2` (`half_max`) isolates the real-elevation regime,
    and the `vmax_percentile` of that subset gives a tight color range that
    reveals inside-area variation. In that UVA bundle the isolation is only
    partial: the midpoint falls near 5000 m, so walls between about 3000 m and
    the midpoint fall into the low regime and the `vmax_percentile` is exposed
    to them. Cells above vmax but below the midpoint render at the colormap's
    max color via Plotly's `zmax` clip — informationally "elevated, exact
    value suppressed." That bundle's 43–80 m high-terrain spots were the
    original example of such cells; with walls in the low regime, whether
    they still exceed vmax there is not established.

    `overlay_threshold = (arr_min + arr_max) / 2` (decoupled from vmax) so the
    wall-overlay heatmap paints cells at or above the midpoint in
    `ep.over_color` (white by default) — every wall and the bathtub in the
    synth fixture, only the upper walls and the bathtub in that UVA bundle —
    and NOT high-but-real terrain below it. This differs from the
    matplotlib branch's strict `cmap.set_over` semantics (which would paint
    everything above vmax in the over-color) — the trade is intentional: with
    vmax tightened for inside-area contrast, equating "above vmax = walls"
    would smear high terrain into the wall category.
    """
    arr_max = float(valid_values.max())
    arr_min = float(valid_values.min())
    if arr_max <= arr_min:
        return arr_min, arr_min + 1.0, arr_max + 1.0

    half_max = (arr_min + arr_max) / 2.0
    low_regime = valid_values[valid_values < half_max]
    if low_regime.size == 0:
        # All cells lie in the upper half — pathological for a DEM. Fall
        # back to `arr_max * wall_threshold_fraction` for symmetry with the
        # matplotlib branch's defensive default.
        wall_threshold = arr_max * ep.wall_threshold_fraction if arr_max > 0 else 1.0
        modeled = valid_values[valid_values < wall_threshold]
        if modeled.size > 0:
            return float(modeled.min()), float(modeled.max()), wall_threshold
        return arr_min, arr_max, arr_max + 1.0

    vmin = float(low_regime.min())
    vmax = float(np.percentile(low_regime, vmax_percentile))
    if vmax <= vmin:
        vmax = float(low_regime.max())
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax, half_max
