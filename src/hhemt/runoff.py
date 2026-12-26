"""The one runoff-input interface, and today's SWMM hydrology role behind it (DR-6).

Every adapter reads its runoff hydrographs at the NEUTRAL ``ScenarioPaths`` fields
(``hyg_timeseries`` and ``hyg_locs``), so the stage that produces them belongs to the toolkit
and not to a solver: one interface, one implementation today, and a different runoff source
drives a 2D run through this seam with no adapter and no orchestration-core module edited to
accept it (TO-17).

Two entry points, and they are two only because the base's preparation wrote the external
boundary conditions between them: ``prepare_runoff`` writes the runoff model and runs it, and
``write_runoff_hydrographs`` writes the hydrographs the TRITON cfgs read, at the one call site
the gate that used to hold it sat. The SOURCE is one interface across both, so a substitute
supplies all three steps and inherits the order.

A scenario runs one source per hydrograph consumer (DR-3): :func:`runoff_sources_for` reads each enabled
surface adapter's descriptor ``runoff_sources`` entry (``hydrology`` unless it declares another) and returns each
named source once, in registration order. The hydrology source keeps its gate,
``system_config.toggle_use_swmm_for_hydrology``, read in :func:`runoff_sources_for` rather than at each call
site: with the switch off that source is absent, which is the supported configuration the preflight only warns
about, and nothing here writes a hydrograph for it. The ``flooding`` source (DR-4, :class:`SWMMFloodingRunoff`)
is not gated by that switch.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import pandas as pd

from hhemt.exceptions import ProcessingError

if TYPE_CHECKING:
    from hhemt.scenario import TRITONSWMM_scenario

#: The relative term of the flooding closure tolerance (DR-4): ``|V_hyg - V_rpt| <= max(rtol * V_rpt, 1 m3)``.
#: OI-2 is open: it is closed by a Rivanna-scratch run of the synthetic model and one Norfolk event that reports
#: ``|V_hyg - V_rpt| / V_rpt`` for each, after which this value is set above the larger of the two.
FLOODING_CLOSURE_RTOL = 0.05

#: The absolute floor of the closure tolerance, in m3: the ``.rpt`` Flooding Loss print resolution (0.001 x 10^6 L).
FLOODING_CLOSURE_FLOOR_M3 = 1.0


@runtime_checkable
class RunoffSource(Protocol):
    """A runoff source: write its model, run it, and write the hydrographs adapters read."""

    def write_model(self) -> None:
        """Write this source's runoff model at the path its scenario declares."""
        ...

    def run(self, *, rerun_if_exists: bool) -> None:
        """Run the model, reusing an existing run's outputs unless ``rerun_if_exists``."""
        ...

    def write_hydrographs(self) -> None:
        """Write the hydrographs at the neutral ``ScenarioPaths`` fields every adapter reads."""
        ...


class SWMMHydrologyRunoff:
    """Today's SWMM hydrology role behind the interface -- DR-6's one implementation.

    It owns no path arithmetic of its own: the model lands at
    ``scenario.scen_paths.swmm_hydro_inp`` and the hydrographs at ``hyg_timeseries`` /
    ``hyg_locs``, because those are the neutral fields the adapters read and the scenario
    declares.
    """

    def __init__(self, scenario: TRITONSWMM_scenario) -> None:
        self._scenario = scenario

    def write_model(self) -> None:
        self._scenario._write_runoff_model()

    def run(self, *, rerun_if_exists: bool) -> None:
        scenario = self._scenario
        scenario._runoff_modeler.run_swmm_hydro_model(rerun_if_exists=rerun_if_exists, verbose=False)
        scenario.log.inp_hydro_model_created_successfully.set(True)

    def write_hydrographs(self) -> None:
        self._scenario._runoff_modeler.write_hydrograph_files()


class SWMMFloodingRunoff:
    """The loose model's runoff source (DR-4): stock EPA SWMM routes the network and the flooding is the inflow.

    The full-role model is written with ponding switched off, so water that leaves a node is FLOODING the
    ``.out`` reports per node; each non-outfall node's flooding series, grouped by DEM cell, is the solver's
    hydrograph. The model lands at ``scen_paths.swmm_loose_inp`` and the hydrographs at ``hyg_loose_timeseries`` /
    ``hyg_loose_locs``; the source owns no other path. Those five paths are spelled by the core
    (``scenario.build_scenario_paths``) for any listed adapter that declares this source, so ``tritonloose`` and
    ``hecras2dloose`` listed together share one run of this source (``runoff_sources_for`` names it once).
    """

    def __init__(self, scenario: TRITONSWMM_scenario) -> None:
        self._scenario = scenario

    def write_model(self) -> None:
        """Write the full-role model with ``ALLOW_PONDING NO``; refuse a non-CMS unit and a REPORT_START past START."""
        from hhemt.swmm_runoff_modeling import refuse_non_cms_flow_units
        from hhemt.swmm_utils import write_swmm_role_model

        scenario = self._scenario
        assert scenario.scen_paths.swmm_loose_inp is not None  # set for every listed adapter of this source
        destination = Path(scenario.scen_paths.swmm_loose_inp)
        write_swmm_role_model(scenario, "full", destination)
        text = destination.read_text(encoding="utf-8")
        text = set_allow_ponding_no(text)
        with open(destination, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        refuse_non_cms_flow_units([destination])
        refuse_report_start_after_start(text, destination)
        scenario.log.inp_loose_model_created_successfully.set(True)

    def run(self, *, rerun_if_exists: bool) -> None:
        """Execute the loose model through pyswmm unless its completion is logged and ``rerun_if_exists`` is False."""
        from pyswmm import Simulation

        from hhemt.swmm_runoff_modeling import _assert_validated_swmm_stack, _refuse_swmm_in_undeclared_test_venue

        scenario = self._scenario
        if scenario.log.loose_swmm_sim_completed.get() is True and not rerun_if_exists:
            return
        scenario.log.loose_swmm_sim_completed.set(False)
        _assert_validated_swmm_stack()
        _refuse_swmm_in_undeclared_test_venue()
        with Simulation(str(scenario.scen_paths.swmm_loose_inp)) as sim:
            sim.execute()
        scenario.log.loose_swmm_sim_completed.set(True)

    def write_hydrographs(self) -> None:
        """Write the loose hydrograph pair from the flooding series and refuse it unless it closes on the ``.rpt``."""
        from hhemt.scenario import return_df_of_nodes_grouped_by_DEM_gridcell

        scenario = self._scenario
        paths = scenario.scen_paths
        # The core spells all five paths for every listed adapter that declares this source.
        assert paths.swmm_loose_inp is not None and paths.swmm_loose_out_file is not None
        assert paths.swmm_loose_rpt_file is not None
        assert paths.hyg_loose_timeseries is not None and paths.hyg_loose_locs is not None
        loose_inp = Path(paths.swmm_loose_inp)
        loose_out = Path(paths.swmm_loose_out_file)
        loose_rpt = Path(paths.swmm_loose_rpt_file)
        for produced in (loose_out, loose_rpt):
            if not produced.exists():
                raise ProcessingError(
                    operation="write_loose_hydrographs",
                    filepath=produced,
                    reason="the loose SWMM run has not produced this file, so there is no flooding to read",
                )
        dem_processed = scenario._system.sys_paths.dem_processed
        df_node_locs, lst_outfalls = return_df_of_nodes_grouped_by_DEM_gridcell(loose_inp, dem_processed)
        flooding_by_node, times_hr = read_flooding_by_node(loose_out, df_node_locs, lst_outfalls)
        frame = write_loose_hydrograph_files(
            flooding_by_node,
            df_node_locs,
            lst_outfalls,
            times_hr,
            hyg_timeseries=Path(paths.hyg_loose_timeseries),
            hyg_locs=Path(paths.hyg_loose_locs),
            header=f"%Runoff for sim {scenario.sim_id_str}",
        )
        scenario.log.loose_network_dry.set(check_flooding_closure(frame, loose_rpt))


class RainOnGridRunoff:
    """Gross rainfall by rain zone, handed to the solver with no runoff model between (DR-7).

    ``write_model`` rasterizes the ``SWMM_model`` subcatchment polygons onto the prepared DEM grid. A zone is one
    rain gauge of ``subcatchment_raingage_mapping``, its id the 0-based position of that gauge in the mapping's
    gauge column; a cell inside a subcatchment takes its gauge's id, and a cell inside none takes the one extra id,
    :func:`outside_zone_id`. Where polygons overlap the later ``[POLYGONS]`` subcatchment wins. ``run`` is a no-op.
    ``write_hydrographs`` writes one rate column per zone id in mm per hour, the outside-zone column holding
    ``system_config.rain_on_grid_outside_rate_mm_per_hr``. The rate is GROSS rainfall: no loss is applied here, so
    ``Descriptor.applies_rainfall_losses`` says whether the solver applies any.

    The files land at :func:`rain_on_grid_paths`, which the TRITON cfg writer reads for ``runoff_map`` and
    ``runoff_filename``.
    """

    def __init__(self, scenario: TRITONSWMM_scenario) -> None:
        self._scenario = scenario

    def write_model(self) -> None:
        """Write the zone raster: one integer zone id per DEM cell, as a bare grid with no header.

        TRITON reads ``runoff_map`` as a plain matrix of the DEM's dimensions, as it reads the Manning's file. Given the
        DEM's six-line ESRI ASCII header it stopped with ``Invalid dimension of .../zones.asc (row,col): (36,10)``
        (30 data rows plus 6 header rows), measured on Rivanna at TRITON commit ``deefa6e6``.
        """
        import numpy as np
        import rioxarray as rxr

        scenario = self._scenario
        cfg_system = scenario._system.cfg_system
        dem_processed = Path(scenario._system.sys_paths.dem_processed)
        zone_ids = {_fold_name(gauge): i for i, gauge in enumerate(rain_zone_gauges(cfg_system))}
        polygons = subcatchment_zone_polygons(Path(cfg_system.SWMM_model), zone_ids)
        import xarray as xr

        opened = rxr.open_rasterio(dem_processed)
        assert isinstance(opened, xr.DataArray)  # a single-file raster opens as one array
        with opened as rds_dem:
            xs, ys = rds_dem.x.values, rds_dem.y.values
        zones = zone_raster(xs, ys, polygons, outside_id=outside_zone_id(cfg_system))
        zone_file = rain_on_grid_paths(scenario).zone_raster
        zone_file.parent.mkdir(parents=True, exist_ok=True)
        with open(zone_file, "w") as f:
            np.savetxt(f, zones, fmt="%d")

    def run(self, *, rerun_if_exists: bool) -> None:
        """No model runs: the rain falls on the grid."""

    def write_hydrographs(self) -> None:
        """Write the rate file: ``%`` header lines, per timestep hours, and one rate per zone."""
        import numpy as np

        scenario = self._scenario
        cfg_system = scenario._system.cfg_system
        cfg_analysis = scenario._analysis.cfg_analysis
        gauges = rain_zone_gauges(cfg_system)
        ds = scenario.ds_event_ts
        tdim = cfg_analysis.weather_time_series_timestep_dimension_name
        rain = ds[gauges].reset_coords(drop=True).to_dataframe()
        if rain.isna().any().any():
            raise ProcessingError(
                operation="write_rain_on_grid_rates",
                filepath=Path(scenario.scen_paths.weather_timeseries),
                reason=f"the rain gauge column(s) {sorted(rain.columns[rain.isna().any()])} hold missing values",
            )
        time_index = pd.DatetimeIndex(ds[tdim].values)
        hours = ((time_index - time_index[0]) / pd.Timedelta(hours=1)).to_numpy(dtype="float64")
        if cfg_analysis.rainfall_units == "mm":
            from hhemt.scenario import _weather_step_seconds

            rates = rain.to_numpy(dtype="float64") / (_weather_step_seconds(ds, tdim) / 3600.0)
        else:
            rates = rain.to_numpy(dtype="float64")
        assert cfg_system.rain_on_grid_outside_rate_mm_per_hr is not None  # preflight requires it for rain on grid
        outside = np.full((len(rates), 1), float(cfg_system.rain_on_grid_outside_rate_mm_per_hr))
        table = np.column_stack([hours, rates, outside])
        rate_file = rain_on_grid_paths(scenario).rate_file
        rate_file.parent.mkdir(parents=True, exist_ok=True)
        with open(rate_file, "w") as f:
            f.write(f"%Rain on grid for sim {scenario.sim_id_str}\n")
            f.write("%Time(hr) Rainfall rate (mm/hr) per zone: " + ", ".join(gauges) + ", outside\n")
            np.savetxt(f, table, fmt="%.10g", delimiter=",")


class RainOnGridPaths(NamedTuple):
    """The two files a rain-on-grid run writes: the integer zone raster and the per-zone rate file."""

    zone_raster: Path
    rate_file: Path


def rain_on_grid_paths(scenario: TRITONSWMM_scenario) -> RainOnGridPaths:
    """Where ``scenario``'s zone raster and rate file live, under ``{sim_folder}/rain_on_grid``."""
    folder = Path(scenario.scen_paths.sim_folder) / "rain_on_grid"
    return RainOnGridPaths(zone_raster=folder / "zones.asc", rate_file=folder / "rain_rates.txt")


def rain_zone_gauges(cfg_system: Any) -> list[str]:
    """The gauge ids of ``subcatchment_raingage_mapping``, once each, in file order; a gauge's zone id is its index."""
    mapping = pd.read_csv(cfg_system.subcatchment_raingage_mapping)
    return [str(g) for g in mapping[cfg_system.subcatchment_raingage_mapping_gage_id_colname].unique()]


def outside_zone_id(cfg_system: object) -> int:
    """The id of the zone holding every cell inside no subcatchment: one past the last gauge's id."""
    return len(rain_zone_gauges(cfg_system))


def _fold_name(name: str) -> str:
    from hhemt.swmm_runnable import _fold

    return _fold(name)


def subcatchment_zone_polygons(
    swmm_model: Path, zone_ids: dict[str, int]
) -> list[tuple[int, list[tuple[float, float]]]]:
    """``(zone id, vertices)`` per subcatchment polygon of ``swmm_model``, in ``[POLYGONS]`` order.

    A subcatchment's zone is its ``[SUBCATCHMENTS]`` Raingage looked up in ``zone_ids`` (case-folded as SWMM folds
    names). A subcatchment without three vertices bounds no cell and is skipped. A Raingage absent from the mapping
    raises ``ProcessingError`` naming it.
    """
    from hhemt.swmm_runnable import _fold, _node_rows, _parse
    from hhemt.swmm_utils import _read_model_text

    sections = _parse(_read_model_text(Path(swmm_model)))
    gauge_of = {_fold(row[0]): row[1] for row in _node_rows(sections, "SUBCATCHMENTS") if len(row) > 1}
    vertices: dict[str, list[tuple[float, float]]] = {}
    for row in _node_rows(sections, "POLYGONS"):
        if len(row) >= 3:
            vertices.setdefault(_fold(row[0]), []).append((float(row[1]), float(row[2])))
    polygons: list[tuple[int, list[tuple[float, float]]]] = []
    for name, verts in vertices.items():
        if len(verts) < 3 or name not in gauge_of:
            continue
        gauge = _fold(gauge_of[name])
        if gauge not in zone_ids:
            raise ProcessingError(
                operation="subcatchment_zone_polygons",
                filepath=Path(swmm_model),
                reason=f"subcatchment {name!r} names rain gauge {gauge_of[name]!r}, which the gauge mapping lacks",
            )
        polygons.append((zone_ids[gauge], verts))
    return polygons


def zone_raster(xs, ys, polygons: list[tuple[int, list[tuple[float, float]]]], *, outside_id: int):
    """The integer zone raster over cell centres ``xs`` (columns), ``ys`` (rows): polygon zone id, else ``outside_id``.

    A cell centre on a polygon's edge belongs to it; of overlapping polygons the later one wins.
    """
    import numpy as np
    import shapely

    grid_x, grid_y = np.meshgrid(np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64"))
    zones = np.full(grid_x.shape, outside_id, dtype="int64")
    for zone_id, verts in polygons:
        zones[shapely.intersects_xy(shapely.Polygon(verts), grid_x, grid_y)] = zone_id
    return zones


def set_allow_ponding_no(driver_text: str) -> str:
    """The driver text with ``[OPTIONS] ALLOW_PONDING NO``: every existing row replaced in place, else one row inserted.

    ``swmm_runnable._set_option`` replaces the value of every ``ALLOW_PONDING`` row keeping the row's spacing and
    trailing comment, and inserts the row at the end of the first ``[OPTIONS]`` section when no section carries the
    key (``_ensure_section`` first, for a text with no ``[OPTIONS]`` section at all).
    """
    from hhemt.swmm_runnable import _all, _ensure_section, _parse, _render, _set_option

    sections = _parse(driver_text)
    eol = next((s.eol for s in sections if s.name is not None), "\n")
    _ensure_section(sections, "OPTIONS", eol)
    _set_option(_all(sections, "OPTIONS"), "ALLOW_PONDING", "NO", eol)
    return _render(sections)


def _option_value(driver_text: str, key: str) -> str | None:
    """The first value token of ``key`` in the ``[OPTIONS]`` rows of ``driver_text``, folded as SWMM folds, or None."""
    from hhemt.swmm_runnable import _all, _fold, _is_data_row, _parse, _tokens

    for section in _all(_parse(driver_text), "OPTIONS"):
        for line in section.lines:
            tokens = _tokens(line)
            if _is_data_row(line) and len(tokens) >= 2 and _fold(tokens[0]) == key:
                return tokens[1]
    return None


def refuse_report_start_after_start(driver_text: str, driver_path: Path) -> None:
    """Refuse a driver whose REPORT_START differs from its START (DR-4's window rule).

    The ``.rpt`` Flow Routing Continuity accumulates from START and the ``.out`` holds report periods only from
    REPORT_START, so the closure check compares like with like only when the two coincide. ``write_swmm_role_model``
    rewrites both pairs to the same values; a differing pair means the rewrite did not hold, and preparation stops
    here rather than surfacing later as a closure miss.
    """
    pairs = (("START_DATE", "REPORT_START_DATE"), ("START_TIME", "REPORT_START_TIME"))
    for start_key, report_key in pairs:
        start, report = _option_value(driver_text, start_key), _option_value(driver_text, report_key)
        if start != report:
            raise ProcessingError(
                operation="refuse_report_start_after_start",
                filepath=Path(driver_path),
                reason=(
                    f"[OPTIONS] {report_key} is {report!r} but {start_key} is {start!r}; the loose flooding "
                    "closure check compares the .out (from REPORT_START) with the .rpt (from START), so they "
                    "must be equal"
                ),
            )


def read_flooding_by_node(loose_out, df_node_locs, lst_outfalls) -> tuple[dict, object]:
    """Every non-outfall node's flooding series of the loose ``.out``, converted once to m3/s, and the hour axis.

    The series is the one ``swmm_output_parser`` stores as ``flooding_losses`` (SWMM's ``NODE_OVERFLOW``). The
    read window and the time axis go through the parser's ``_out_series_values`` and ``_out_time_axis``, so every
    report period is read under either pyswmm version. ``times_hr`` maps the first report period to t=0, the axis
    ``write_hydrograph_files`` uses. The time axis is read whether or not a node exists, so a dry network still has one.
    """
    from pyswmm import Output

    from hhemt.swmm_output_parser import _out_series_values, _out_time_axis
    from hhemt.swmm_runoff_modeling import flow_unit_factor_to_cms

    flooding_by_node: dict = {}
    with Output(str(loose_out)) as out:
        to_cms = flow_unit_factor_to_cms(out.units["flow"], loose_out)
        node_index = out.nodes
        absent = [k for k in dict.fromkeys(df_node_locs.node_key) if k not in lst_outfalls and k not in node_index]
        if absent:
            raise ProcessingError(
                operation="read_flooding_by_node",
                filepath=Path(loose_out),
                reason=(
                    f"node(s) {absent} are not in the .out's node list; the model's [REPORT] section must list "
                    "NODES ALL (or each node) for loose.out to carry node results"
                ),
            )
        seconds = pd.Series(_out_time_axis(out, loose_out)).diff().dt.total_seconds() / 60 / 60
        seconds.iloc[0] = 0
        times_hr = seconds.cumsum().values
        for key in dict.fromkeys(df_node_locs.node_key):
            if key in lst_outfalls:
                continue
            series = pd.Series(_out_series_values(out, "node", key, node_index[key], "flooding_losses"))
            flooding_by_node[key] = (series * to_cms).values if to_cms != 1.0 else series.values
    return flooding_by_node, times_hr


def write_loose_hydrograph_files(
    flooding_by_node, df_node_locs, lst_outfalls, times_hr, *, hyg_timeseries: Path, hyg_locs: Path, header: str
) -> pd.DataFrame:
    """Write the loose hydrograph pair in the ``tseries.hyg`` / ``loc.txt`` format and return the table written.

    One summed column per DEM cell that received flooding, so a dry event writes a pair with zero source columns.
    """
    from hhemt.swmm_runoff_modeling import hydrograph_frame

    frame = hydrograph_frame(flooding_by_node, df_node_locs, lst_outfalls, times_hr)
    hyg_timeseries.parent.mkdir(parents=True, exist_ok=True)
    with open(hyg_timeseries, "w") as f:
        f.write(f"{header}\n" + "%Time(hr) Discharge (m3/s)\n")
    frame.to_csv(hyg_timeseries, mode="a", index=False, header=False)
    with open(hyg_locs, "w") as f:
        f.write("%X-Location,Y-Location\n")
        for column in frame.columns:
            if "time" in column:
                continue
            f.write(f"{column[0]},{column[1]}\n")
    return frame


def hydrograph_volume_m3(frame: pd.DataFrame) -> float:
    """``V_hyg``: trapezoidal integral of Q over the written ``timestep`` column (hours x 3600), summed over cells."""
    import numpy as np

    if "timestep" not in frame.columns:
        return 0.0
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    hours = frame["timestep"].to_numpy(dtype="float64")
    return float(
        sum(
            trapezoid(frame[column].to_numpy(dtype="float64"), x=hours) * 3600.0
            for column in frame.columns
            if column != "timestep"
        )
    )


def rpt_flooding_volume_m3(rpt_path: Path) -> float:
    """``V_rpt``: the ``.rpt`` Flow Routing Continuity ``Flooding Loss`` in m3 (printed in 10^6 L, times 1000)."""
    from hhemt.swmm_output_parser import return_swmm_system_outputs

    with open(rpt_path, encoding="latin-1") as rpt:
        results = return_swmm_system_outputs(rpt.readlines())
    return float(results["system_flooding"]) * 1000.0


def check_flooding_closure(
    frame: pd.DataFrame, rpt_path: Path, *, rtol: float | None = None, floor_m3: float | None = None
) -> bool:
    """Refuse a hydrograph whose volume does not close on the ``.rpt``; return whether the event was dry.

    The check runs on the hydrograph AS WRITTEN, the volume TRITON is given. When ``V_rpt`` is above the floor the
    test is ``|V_hyg - V_rpt| <= max(rtol * V_rpt, floor)``. When ``V_rpt`` is at or below the floor it asserts
    ``V_hyg <= floor`` and returns True, so a dry event is recorded (``loose_network_dry``) and not passed silently.
    Raises ``ProcessingError`` naming ``V_hyg``, ``V_rpt`` and the tolerance on a miss, and never exits.
    """
    rtol = FLOODING_CLOSURE_RTOL if rtol is None else rtol
    floor_m3 = FLOODING_CLOSURE_FLOOR_M3 if floor_m3 is None else floor_m3
    v_hyg = hydrograph_volume_m3(frame)
    v_rpt = rpt_flooding_volume_m3(rpt_path)
    dry = v_rpt <= floor_m3
    tolerance = floor_m3 if dry else max(rtol * v_rpt, floor_m3)
    if (v_hyg > floor_m3) if dry else (abs(v_hyg - v_rpt) > tolerance):
        raise ProcessingError(
            operation="check_flooding_closure",
            filepath=Path(rpt_path),
            reason=(
                f"the loose hydrograph does not close on the report: V_hyg={v_hyg:.3f} m3, V_rpt={v_rpt:.3f} m3, "
                f"tolerance={tolerance:.3f} m3 (rtol={rtol}, floor={floor_m3} m3)"
            ),
        )
    return dry


#: Source name -> implementation. ``runoff.py`` names no adapter key: an adapter selects its source by this name.
_SOURCES = {"hydrology": SWMMHydrologyRunoff, "flooding": SWMMFloodingRunoff, "rain_on_grid": RainOnGridRunoff}


def selected_runoff_source(cfg_analysis: object) -> str:
    """The ``runoff_source`` one analysis config selects.

    A module-level reader, like ``enabled_keys``, so a stand-in config that states no selection reads as the
    default, ``swmm_hydrographs``, which is what every analysis ran before the selection existed.
    """
    return getattr(cfg_analysis, "runoff_source", "swmm_hydrographs")


def runoff_sources_for(scenario: TRITONSWMM_scenario) -> tuple[RunoffSource, ...]:
    """The runoff sources ``scenario`` runs: one per distinct source name of its enabled surface adapters.

    Each enabled in-tree adapter that accepts the surface products names its source through its
    descriptor's ``runoff_sources`` entry for the analysis's ``runoff_source``; an adapter with no entry for it is
    refused (preflight refuses it first). The result holds each named source once, in registration order.
    ``hydrology`` keeps the ``toggle_use_swmm_for_hydrology`` gate: with the switch off that source is absent, the
    supported configuration the preflight warns about, whose hydrograph assertion fails where it always did.
    ``flooding`` is not gated by that switch. An empty tuple means the scenario runs no runoff stage.

    A different source is installed by replacing this function (the TO-17 seam), so nothing in this module, in an
    adapter or in ``scenario.py`` names the implementation.
    """
    from hhemt.adapters import ScenarioInput, registry
    from hhemt.config.analysis import model_enabled

    selection = selected_runoff_source(getattr(getattr(scenario, "_analysis", None), "cfg_analysis", None))
    names: list[str] = []
    for key in registry.ADAPTER_MODULES:
        if not model_enabled(scenario._system, key):
            continue
        descriptor = registry.descriptor(key)
        if not descriptor.accepts_input(ScenarioInput.SURFACE_PRODUCTS):
            continue
        if selection not in descriptor.runoff_sources:
            raise ProcessingError(
                operation="runoff_sources_for",
                reason=f"adapter {key!r} declares no runoff source for runoff_source={selection!r}; "
                f"it declares {sorted(descriptor.runoff_sources)}",
            )
        name = descriptor.runoff_sources[selection]
        if name not in names:
            names.append(name)
    sources: list[RunoffSource] = []
    for name in names:
        if name not in _SOURCES:
            raise ProcessingError(
                operation="runoff_sources_for",
                reason=f"an enabled adapter names the runoff source {name!r}; the known sources are {sorted(_SOURCES)}",
            )
        if name == "hydrology" and not getattr(scenario._system.cfg_system, "toggle_use_swmm_for_hydrology", True):
            continue
        sources.append(_SOURCES[name](scenario))
    return tuple(sources)


def prepare_runoff(scenario: TRITONSWMM_scenario, *, rerun_if_exists: bool) -> None:
    """Write and run each runoff model, at the base's site ahead of the boundary conditions."""
    for source in runoff_sources_for(scenario):
        source.write_model()
        source.run(rerun_if_exists=rerun_if_exists)


def write_runoff_hydrographs(scenario: TRITONSWMM_scenario) -> None:
    """Write the hydrographs the adapters read, at the base's site after the boundary conditions."""
    for source in runoff_sources_for(scenario):
        source.write_hydrographs()
