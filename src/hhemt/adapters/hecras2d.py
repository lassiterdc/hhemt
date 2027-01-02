"""The `hecras2d` adapter: HEC-RAS 7.0.2 2D on the prepared surface, fed by the SWMM hydrology hydrographs.

DR-1 registers it under one key. What it declares is the measured outcome of the Rivanna measurement
(``tests/fixtures/hecras/measurement_record.json``, ``hecras_7_0_2``), and each branch is a descriptor value, so
preflight refuses before any run is queued:

* mesh modes ``{grid_matched, variable}``: HEC-RAS's own mesher FAILED (pythonnet does not start under Wine, DR-12),
  so ``variable`` is hhemt's own seed-point placement written into the geometry text (DR-7); whether HEC-RAS accepts
  such a non-uniform point set is unmeasured;
* initial-water sources ``{seed_from_open_water}``: the initial-condition results file is accepted silently and
  IGNORED by the solver, so DR-10's measured fallback (one Initial Conditions Point per open-water polygon) applies and
  a supplied raster is refused;
* runoff sources ``{swmm_hydrographs}``: rain on the grid FAILED, so OD-35 closes as not accepted;
* boundary kinds ``{water_level, normal_slope}`` (DR-8) and no open edge (DR-14).

The input writer of an event is :meth:`Hecras2dAdapter.build_inputs`; the rest of the adapter is the family's
(:mod:`hhemt.adapters._hecras_family`).
"""

from __future__ import annotations

import dataclasses
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import _hecras_results, base, registry
from hhemt.adapters._triton_family import FOOTPRINT_TREATMENTS
from hhemt.exceptions import ConfigurationError

KEY = "hecras2d"
LABEL = "HEC-RAS 2D"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE the shared build (DR-5), as TRITON's provision
#: compiles when asked.
COMPILE_FLAG = "--build-hecras2d"
#: The per-scenario hydrograph pair each runoff source writes (DR-7): the hydrology pair, or the loose flooding pair.
_HYDROGRAPH_ATTRS = {
    "hydrology": ("hyg_timeseries", "hyg_locs"),
    "flooding": ("hyg_loose_timeseries", "hyg_loose_locs"),
}


class Hecras2dAdapter(family.HecrasAdapter):
    """The seam's adapter for plain 2D HEC-RAS."""

    KEY = KEY
    COMPILE_FLAG = COMPILE_FLAG

    def declare(self) -> base.Descriptor:
        """DR-4, DR-8, DR-10, DR-11, DR-14 and DR-12's values, as measured."""
        return base.Descriptor(
            key=KEY,
            label=LABEL,
            license_declaration=family.hecras_license_declaration(),
            # DR-4: every prepared cell carries a ground height; the user fills gaps by the configured methods.
            realizes_masked_cells=False,
            footprint_treatments=FOOTPRINT_TREATMENTS,
            prebuilt_contents=frozenset(),
            initial_water_sources=frozenset({"seed_from_open_water"}),
            reads_initial_discharge=False,
            external_boundary_kinds=frozenset({"water_level", "normal_slope"}),
            gives_open_edge=False,
            mesh_modes=frozenset({"grid_matched", "variable"}),
            runoff_sources={"swmm_hydrographs": "hydrology"},
            applies_rainfall_losses=False,
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SURFACE_PRODUCTS}),
            consolidated_groups={family.MESH_SUMMARY_RENDERER: family.mesh_summary_group(self.KEY)},
            translated_swmm_sections={},
            output_dir="out_hecras2d",
            compile_refusal="the HEC-RAS shared build does not exist",
            resource_reader=family.resource_evidence,
            vocabulary_extension=_hecras_results.VOCABULARY_EXTENSION,
        )

    def event_inputs(self, scenario) -> family.EventInputs | None:
        """The record of this event's input files (DR-2), from the hydrograph pair this key's runoff source writes."""
        timeseries_attr, locs_attr = _HYDROGRAPH_ATTRS[self.inflow_source()]
        return self._event_inputs(scenario, hyg_timeseries_attr=timeseries_attr, hyg_locs_attr=locs_attr)

    def _write_event_inputs(self, scenario, *, hyg_timeseries_attr: str, hyg_locs_attr: str) -> None:
        """The event writer both keys of the pair share: they differ in the descriptor and the hydrograph pair read."""
        self.write_event_inputs(
            scenario, self._event_inputs(scenario, hyg_timeseries_attr=hyg_timeseries_attr, hyg_locs_attr=hyg_locs_attr)
        )

    def _event_inputs(self, scenario, *, hyg_timeseries_attr: str, hyg_locs_attr: str) -> family.EventInputs:
        """Read the shared build, the event's hydrographs and boundaries, and render the plan and unsteady text.

        Nothing is written: the record is every value the files take (DR-2), and its stamp is the model's input stamp.
        """
        system, analysis = scenario._system, scenario._analysis
        cfg_system, cfg_analysis = system.cfg_system, analysis.cfg_analysis
        mesh = family._mesh_settings(cfg_system)
        grid = family.prepared_grid(system)
        shared = family.shared_build_dir(
            system, mesh, grid, self.inflow_source(), self.shared_stamp_extra(system, analysis)
        )
        if not family.shared_build_complete(shared):
            raise ValueError(f"the HEC-RAS shared build does not exist at {shared}; run setup with {self.COMPILE_FLAG}")
        self._refuse_unmeasured(scenario)
        equation_sets = family.expected_equation_texts(cfg_analysis, pipe=False)
        hyg_timeseries = Path(getattr(scenario.scen_paths, hyg_timeseries_attr))
        hyg_locs = Path(getattr(scenario.scen_paths, hyg_locs_attr))
        inflow = [hp.InflowPoint(*row) for row in json.loads((shared / "inflow_points.json").read_text())]
        boundaries, series = self._boundaries(scenario)
        settings = hp.UnsteadySettings(
            hydrograph_interval_s=_interval_s(hyg_timeseries),
            computation_interval_s=_computation_interval_s(cfg_analysis),
            output_interval_s=int(cfg_analysis.TRITON_reporting_timestep_s),
        )
        start, end = _simulation_window(scenario)
        end = _clip_to_series(
            start,
            end,
            hydrograph_rows=len(pd.read_csv(hyg_timeseries, comment="%", header=None)),
            interval_s=settings.hydrograph_interval_s,
        )
        return family.EventInputs(
            shared_build=shared.name,
            unsteady_settings=dataclasses.asdict(settings),
            start=start.isoformat(),
            end=end.isoformat(),
            files={
                "hydrograph_timeseries": family.file_sha256(hyg_timeseries),
                "hydrograph_locations": family.file_sha256(hyg_locs),
            },
            unsteady_text=hp.write_unsteady_text(
                settings, _inflow_series(hyg_timeseries, hyg_locs, grid, inflow), inflow, boundaries, series
            ),
            plan_text=hp.write_plan_text(
                start, end, settings, title=names.PROJECT_STEM, equation_set=cfg_analysis.hecras_equation_set
            ),
            prepare_params=family.event_prepare_params(equation_sets),
            script_sha256=hp.preparation_script_sha256(),
        )

    @staticmethod
    def _refuse_unmeasured(scenario) -> None:
        """DR-12: the measured branches, refused again where the writer would otherwise write them."""
        from hhemt import runoff

        cfg_analysis = scenario._analysis.cfg_analysis
        if runoff.selected_runoff_source(cfg_analysis) == "rain_on_grid":
            raise ConfigurationError(field="analysis.runoff_source", message=family.RAIN_ON_GRID_REFUSAL)
        stanza = getattr(cfg_analysis, "initial_condition", None)
        if stanza is not None and stanza.source == "supplied_raster":
            raise ConfigurationError(field="analysis.initial_condition", message=family.INITIAL_RASTER_REFUSAL)
        if stanza is not None and stanza.source == "seed_from_open_water":
            raise ConfigurationError(field="analysis.initial_condition", message=family.INITIAL_POINTS_REFUSAL)

    @staticmethod
    def _boundaries(scenario):
        from hhemt import water_level_boundary as wlb

        records, _ = wlb.boundary_records_for(scenario._analysis.cfg_analysis, scenario._system.cfg_system)
        series = {
            record.index: [float(v) for v in wlb.boundary_level_series(scenario, record).meters]
            for record in records
            if record.kind == "water_level"
        }
        return list(records), series


def _interval_s(hyg_timeseries: Path) -> int:
    """The uniform step of a ``tseries.hyg`` time column (hours), in seconds; a ragged column is refused."""
    frame = pd.read_csv(hyg_timeseries, comment="%", header=None)
    steps = np.unique(np.round(np.diff(frame.iloc[:, 0].to_numpy(dtype=float)) * 3600.0, 3))
    if steps.size != 1 or steps[0] < 1:
        raise ConfigurationError(
            field="hyg_timeseries",
            message=f"HEC-RAS reads one hydrograph interval; {hyg_timeseries} has {steps.tolist()} s",
        )
    return int(round(float(steps[0])))


def _inflow_series(
    hyg_timeseries: Path, hyg_locs: Path, grid: hp.PreparedGrid, inflow: list[hp.InflowPoint]
) -> dict[str, list[float]]:
    """A series for every inflow line: the event's hydrograph in its cell, zeros where it sends no water (DR-7)."""
    frame = pd.read_csv(hyg_timeseries, comment="%", header=None)
    # A dry loose event writes a header-only location file; naming the columns reads it as no sources.
    locs = pd.read_csv(hyg_locs, comment="%", header=None, names=["x", "y"])
    n = len(frame)
    series = {point.name: np.zeros(n) for point in inflow}
    cells = {grid.cell_of(p.x, p.y): p.name for p in inflow}
    for column, (x, y) in enumerate(locs.itertuples(index=False, name=None), start=1):
        name = cells.get(grid.cell_of(float(x), float(y)))
        if name is None:
            raise ConfigurationError(
                field="hyg_locs",
                message=f"the hydrograph at ({x}, {y}) lies in a cell the shared geometry has no inflow line for",
            )
        series[name] += frame.iloc[:, column].to_numpy(dtype=float)
    return {name: values.tolist() for name, values in series.items()}


def _computation_interval_s(cfg_analysis) -> int:
    """The unsteady plan's computation interval, in whole seconds, floored at 1 s.

    The HEC-RAS writer takes whole seconds and refuses 0, but ``hydraulic_timestep_s`` is TRITON's initial step
    (0.01 s in the Norfolk ensemble), which truncates to 0. The 1 s floor is a PROVISIONAL choice: the 0.01 s
    TRITON step has no HEC-RAS meaning, so no value derived from it is physically justified.
    """
    return max(1, round(cfg_analysis.hydraulic_timestep_s))


def _clip_to_series(start, end, *, hydrograph_rows: int, interval_s: int):
    """The plan end, no later than the last time the event's hydrograph covers.

    HEC-RAS refuses a plan whose inflow series ends before the plan does: preprocessing exits 0, writes no plan HDF
    and logs the refusal only in ``proj.pNN.data_errors.txt``. PROVISIONAL: the plan is shortened to the hydrograph's
    coverage, ``start + (rows - 1) * interval``; the alternative is to pad the series with zero flow to the SWMM end.
    """
    return min(end, start + timedelta(seconds=(hydrograph_rows - 1) * interval_s))


def _simulation_window(scenario):
    import warnings

    import swmmio

    model = swmmio.Model(str(scenario._swmm_inp_for_sim_duration()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        options = model.inp.options
    start = pd.to_datetime(options.Value.START_DATE + " " + options.Value.START_TIME).to_pydatetime()
    end = pd.to_datetime(options.Value.END_DATE + " " + options.Value.END_TIME).to_pydatetime()
    return start, max(end, start + timedelta(seconds=1))


def scenario_paths(
    *, sim_folder, processed_output_folder, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """The per-scenario paths of ``hecras2d``: one run directory, and no ``ScenarioPaths`` field.

    Every file of a run lives under ``out_hecras2d`` and is named by :mod:`hhemt.adapters._hecras_family`, so the
    adapter claims no field of the shared path record.
    """
    if not enabled:
        return registry.AdapterScenarioPaths()
    return registry.AdapterScenarioPaths(directories=(Path(sim_folder) / "out_hecras2d",))


registry.register(Hecras2dAdapter())
