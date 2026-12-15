"""The `hecras2dpipe` adapter: HEC-RAS 7.0.2 2D coupled to a pipe network translated from the SWMM description.

DR-9 registers it as a coupled subclass of :class:`hhemt.adapters.hecras2d.Hecras2dAdapter`, under the key
``hecras2dpipe`` (never in ``DEFAULT_ADAPTER_KEYS``, SR-1). The descriptor is ``hecras2d``'s replaced field by field;
the launch chain, the judge and the shared build are the family's (:mod:`hhemt.adapters._hecras_family`).

What differs from plain 2D:

* The shared build (DR-3) writes the pipe network into the geometry HDF with h5py
  (:func:`hhemt.adapters._hecras_pipe.write_pipe_network_hdf`), after the geometry text is written and before the
  preparation stage compiles it, and its directory stamp carries the SHA-256 of the SWMM file, of every supplementary
  CSV and of the translator's source, so a changed network or translator is a new build. The shared geometry carries
  no 2D inflow line: runoff enters at pipe nodes (ADR-24).
* After preparation (DR-4), the node type HEC-RAS holds for every node is read from the compiled geometry HDF and the
  post-preparation rules of ADR-24 are applied; a refusal names the node and its type and leaves the shared build
  incomplete, so no event prepares.
* An event's unsteady file carries one flow hydrograph per runoff-receiving node and each outfall's boundary.
* The translator maps a multi-barrel conduit to parallel conduits, an orifice to a short equivalent conduit and a
  depth-varying storage node to a volume-equivalent base area (the approximations are in the
  :mod:`hhemt.adapters._hecras_pipe` docstring); the link summary is still keyed by the SWMM names.

The solve route (DR-1) is the one ``tests/fixtures/hecras/pipe_measurement_record.json`` records for HEC's Davis pipe
example: ``native`` (``RasUnsteady`` outside Wine). ``wine`` runs Ras.exe's own full compute under Wine; ``none``
refuses the adapter, naming the solve stage, at resolution and in preflight. ``SOLVE_ROUTE`` is that record's
``route``; a test pins the two together, because the record lives with the tests and the package reads no test file.

The pipe-node boundary location line of the unsteady text (:func:`_pipe_node_location`) is MEASURED: Ras.exe 7.0.2
under Wine accepted the form of seven blank leading fields, a blank 32-character BC Line field and the node as
``<system> [<node>]`` in a 32-character field, and preprocessed a member whose 829 runoff and 2 outfall blocks all
carry it; the earlier 16- and 32-wide trailing-field variants were refused with "needs a downstream boundary
condition". HEC's Davis example has no pipe-node boundary, so the ground truth is that measurement and Davis's
``Pump Station From`` naming ``Davis [O13-SDS03]``. A solver run on a pipe member is not yet measured.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shlex
from pathlib import Path

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_pipe as pipe
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import _swmm_family as swmm_family
from hhemt.adapters import base, registry
from hhemt.adapters.hecras2d import Hecras2dAdapter, _clip_to_series, _computation_interval_s, _simulation_window
from hhemt.adapters.license import LicenseDeclaration, ProgramLicense
from hhemt.exceptions import ConfigurationError
from hhemt.swmm_runnable import SECTION_ROLE_TABLE

KEY = "hecras2dpipe"
LABEL = "HEC-RAS 2D with pipe network"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this key's shared build (DR-5).
COMPILE_FLAG = "--build-hecras2dpipe"

#: The solve stage this key ships (DR-1): the ``route`` of ``pipe_measurement_record.json``.
SOLVE_ROUTE = "native"
ROUTES = ("native", "wine", "none")

#: The Ras.exe full-compute timeout the wine route allows (the Davis example solved in 1441 s).
WINE_COMPUTE_TIMEOUT_S = 6 * 3600
#: The parameter file the wine route's solve stage reads; the script beside it is the preparation script.
COMPUTE_PARAMETERS = "hecras_compute.json"
#: Written beside the shared build once the node types passed: node name to the type HEC-RAS holds (DR-4).
NODE_TYPES_RECORD = "pipe_node_types.json"

#: The consolidation modes of the two pipe summaries and the per-scenario store stems they read (DR-7). They are the
#: rows ``processing_analysis`` carries; ``tests/test_adapter_conformance.py`` holds the two equal.
NODE_MODE = "hecras2dpipe_swmm_node"
LINK_MODE = "hecras2dpipe_swmm_link"
NODE_SUMMARY_STEM = "HECRAS2DPIPE_SWMM_node_summary"
LINK_SUMMARY_STEM = "HECRAS2DPIPE_SWMM_link_summary"

_UNRESOLVED_SOLVE = ProgramLicense(
    program="hecras2dpipe solve stage",
    terms_name="pipe_measurement_record.json route none",
    terms_version="route none",
    date_read="2026-12-12",
    status="unresolved",
    permitted_routes=frozenset(),
    acceptance_required=False,
    conditions=(
        "Neither HEC-RAS 7.0.2's native Linux solver nor its Wine compute produced usable pipe results on HEC's "
        "Davis pipe example, so this adapter has no solve stage.",
    ),
)

#: Every SWMM section the hydraulics role carries, which a coupled adapter that reads that role declares whole (DR-8
#: of the seam). The translator reads the SWMM file itself and refuses each object of a section it cannot translate,
#: naming it (table T-SECTIONS).
_HYDRAULICS_SECTIONS = frozenset(
    name for name, cells in SECTION_ROLE_TABLE.items() if not cells["hydraulics"].startswith("D")
)


class Hecras2dPipeAdapter(Hecras2dAdapter):
    """The seam's adapter for HEC-RAS 2D coupled to a translated SWMM pipe network."""

    KEY = KEY
    COMPILE_FLAG = COMPILE_FLAG

    def __init__(self, route: str = SOLVE_ROUTE) -> None:
        if route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}; got {route!r}")
        self.route = route

    def declare(self) -> base.Descriptor:
        """DR-9's values: ``hecras2d``'s descriptor, replaced field by field; its native-mesh group stays beside the
        pipe network's conduit-flow group (DR-3)."""
        parent = super().declare()
        license_declaration = family.hecras_license_declaration()
        if self.route == "none":
            license_declaration = LicenseDeclaration((*license_declaration.programs, _UNRESOLVED_SOLVE))
        return dataclasses.replace(
            parent,
            key=KEY,
            label=LABEL,
            license_declaration=license_declaration,
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SWMM_NETWORK, base.ScenarioInput.SURFACE_PRODUCTS}),
            translated_swmm_sections={"hydraulics": _HYDRAULICS_SECTIONS},
            consolidated_groups={**parent.consolidated_groups, "conduit_flow": f"/{KEY}/swmm_link/summary"},
            output_dir="out_hecras2dpipe",
            supplementary_inputs=(pipe.PIPE_SUPPLEMENTARY_INPUT,),
            vocabulary_extension={**parent.vocabulary_extension, **swmm_family.REPORT_VOCABULARY},
        )

    # --- the solve route (DR-1) ----------------------------------------------------------------------------------

    def _require_route(self) -> None:
        if self.route == "none":
            raise ConfigurationError(
                field=f"solver_images.{KEY}.{family.SOLVE_STAGE}",
                message=(
                    f"adapter {KEY!r} has no solve stage: neither the native Linux solver nor the Wine compute "
                    "produced usable pipe results on HEC's Davis pipe example (pipe_measurement_record.json, "
                    "route none)"
                ),
                fix_hint=f"remove {KEY!r} from adapter_keys",
            )

    def results_hdf(self, folder: Path) -> Path:
        """The plan HDF the solve stage fills: ``tmp.hdf`` for the native solver, ``.p01.hdf`` for Ras.exe's compute."""
        if self.route == "wine":
            return family.project_file(folder, f"p{family.PLAN_NUMBER}.hdf")
        return family.tmp_hdf(folder)

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """The family's chain on route native; on route wine the solve stage is Ras.exe's full compute under Wine."""
        self._require_route()
        stages = super().compose_launch(
            run, pickup_where_leftoff=pickup_where_leftoff, debug=debug, verbose=verbose, executable=executable
        )
        if self.route != "wine":
            return stages
        prepare, solve = stages
        folder = family.run_dir(run, self.declare().output_dir)
        entry = family.stage_entries(run._analysis._system.cfg_system, KEY)[family.SOLVE_STAGE]
        if entry.engine_dir is not None:
            raise ConfigurationError(
                field=f"solver_images.{KEY}.{family.SOLVE_STAGE}",
                message=f"adapter {KEY!r}: the wine route's solve stage runs in the Wine image and takes no engine",
            )
        return (
            prepare,
            base.LaunchStage(
                name=family.SOLVE_STAGE,
                executable="bash",
                arguments=("-c", shlex.quote(family.prepare_stage_script(folder, COMPUTE_PARAMETERS))),
                image=entry.sha256,
            ),
        )

    # --- the shared build (DR-3, DR-4) ---------------------------------------------------------------------------

    def provision(self, system) -> None:
        self._require_route()
        super().provision(system)

    @staticmethod
    def _pipe_inputs(system) -> tuple[Path, dict[str, Path | None]]:
        cfg = system.cfg_system
        configured = (getattr(cfg, "supplementary_inputs", None) or {}).get(KEY) or {}
        csvs = configured.get(pipe.SUPPLEMENTARY_INPUT_NAME) or {}
        paths = {kind.name: (Path(csvs[kind.name]) if kind.name in csvs else None) for kind in pipe.ELEMENT_KINDS}
        return Path(cfg.SWMM_model), paths

    @staticmethod
    def _min_node_areas(system) -> dict[str, float]:
        """The system's pipe-node minimum-area table (DR-3): node name to minimum base area in m2."""
        return dict(getattr(system.cfg_system, "hecras_pipe_node_min_area_m2", None) or {})

    @staticmethod
    def _translator_digest() -> str:
        """The SHA-256 of the translator's source, so a translator change is a new build."""
        return hashlib.sha256(Path(pipe.__file__).read_bytes()).hexdigest()

    def shared_stamp_extra(self, system) -> list[str]:
        """The SHA-256 of the SWMM file, of every supplementary CSV the analysis supplies and of the translator's
        source, and the pipe-node minimum-area table (DR-3, DR-1)."""
        swmm_model, csvs = self._pipe_inputs(system)
        digests = [
            f"SWMM_model:{hashlib.sha256(swmm_model.read_bytes()).hexdigest()}",
            f"translator:{self._translator_digest()}",
            f"min_node_area_m2:{json.dumps(self._min_node_areas(system), sort_keys=True)}",
        ]
        digests += [
            f"{name}:{hashlib.sha256(path.read_bytes()).hexdigest()}" for name, path in csvs.items() if path is not None
        ]
        return digests

    def _translate(self, system) -> pipe.PipeNetwork:
        swmm_model, csvs = self._pipe_inputs(system)
        translation = pipe.translate_pipe_network(swmm_model, csvs, self._min_node_areas(system))
        if translation.network is None:
            raise ConfigurationError(
                field="SWMM_model",
                message="the SWMM network cannot be translated to a HEC-RAS pipe network: "
                + "; ".join(f"{finding.field}: {finding.message}" for finding in translation.findings),
                fix_hint="; ".join(dict.fromkeys(finding.fix_hint for finding in translation.findings)),
            )
        return translation.network

    def shared_build_options(self, system) -> dict:
        def write_network(folder: Path) -> None:
            network = self._translate(system)
            dem = Path(system.sys_paths.dem_processed)
            elevation = family.sample_dem(dem, [n.x for n in network.nodes], [n.y for n in network.nodes])
            outside = [n.name for n, z in zip(network.nodes, elevation, strict=True) if not math.isfinite(float(z))]
            if outside:
                raise ConfigurationError(
                    field="SWMM_model",
                    message=f"pipe node(s) {outside[:5]} lie where the prepared DEM {dem.name} has no value",
                    fix_hint="move the node onto the DEM or fill its gap",
                )
            pipe.write_pipe_network_hdf(
                network,
                family.project_file(folder, f"g{family.GEOMETRY_NUMBER}.hdf"),
                terrain_elevation_m={n.name: float(z) for n, z in zip(network.nodes, elevation, strict=True)},
            )

        def check_types(folder: Path) -> None:
            network = self._translate(system)
            types = family.refuse_pipe_node_types(
                family.project_file(folder, f"g{family.GEOMETRY_NUMBER}.hdf"),
                outfall_kinds={o.node: o.kind for o in network.outfalls},
                inlet_nodes=[n.name for n in network.nodes if n.top_inlet or n.side_inlet],
                storage_nodes=[n.name for n in network.nodes if n.swmm_kind == "storage"],
                runoff_nodes=list(network.runoff_nodes),
            )
            (folder / NODE_TYPES_RECORD).write_text(json.dumps(types, sort_keys=True))

        return {"inflow_lines": False, "after_text": write_network, "after_prepare": check_types}

    # --- the event's inputs: the record and its writer (DR-2) ---------------------------------------------------------

    def event_inputs(self, scenario) -> family.EventInputs | None:
        """The record of the event's unsteady file (pipe-node hydrographs, outfall boundaries), plan and parameters
        (DR-3, DR-9); ``None`` when this key is not switched on."""
        self._require_route()
        system = scenario._system
        # The core runs a coupled adapter's act whenever any surface adapter runs (the TRITON-SWMM cfg rule), so the
        # act keeps its own gate: this key writes inputs only when the analysis lists it.
        if not registry.model_switched_on(KEY, system):
            return None
        cfg_analysis = scenario._analysis.cfg_analysis
        mesh = family._mesh_settings(system.cfg_system)
        grid = family.prepared_grid(system)
        shared = family.shared_build_dir(system, mesh, grid, self.inflow_source(), self.shared_stamp_extra(system))
        if not family.shared_build_complete(shared):
            raise ValueError(f"the HEC-RAS shared build does not exist at {shared}; run setup with {self.COMPILE_FLAG}")
        self._refuse_unmeasured(scenario)
        network = self._translate(system)
        types = json.loads((shared / NODE_TYPES_RECORD).read_text())
        hyg_timeseries, hyg_locs = Path(scenario.scen_paths.hyg_timeseries), Path(scenario.scen_paths.hyg_locs)
        hydrographs = pipe.node_hydrographs(
            network,
            hyg_timeseries,
            hyg_locs,
            cell_centre_of=lambda x, y: grid.cell_centre(*grid.cell_of(x, y)),
        )
        boundaries, series = self._boundaries(scenario)
        settings = hp.UnsteadySettings(
            hydrograph_interval_s=hydrographs.interval_s,
            computation_interval_s=_computation_interval_s(cfg_analysis),
            output_interval_s=int(cfg_analysis.TRITON_reporting_timestep_s),
        )
        start, end = _simulation_window(scenario)
        steps = (
            len(next(iter(hydrographs.series.values())))
            if hydrographs.series
            else math.ceil((end - start).total_seconds() / settings.hydrograph_interval_s) + 1
        )
        if hydrographs.series:
            end = _clip_to_series(start, end, hydrograph_rows=steps, interval_s=settings.hydrograph_interval_s)
        text = hp.write_unsteady_text(settings, {}, [], boundaries, series)
        text += "\n".join(_pipe_blocks(network, types, hydrographs, settings, start, steps)) + "\n"
        prepare_params = family.event_prepare_params()
        return family.EventInputs(
            shared_build=shared.name,
            unsteady_settings=dataclasses.asdict(settings),
            start=start.isoformat(),
            end=end.isoformat(),
            files={
                "hydrograph_timeseries": family.file_sha256(hyg_timeseries),
                "hydrograph_locations": family.file_sha256(hyg_locs),
            },
            unsteady_text=text,
            plan_text=hp.write_plan_text(start, end, settings, title=family.PROJECT_STEM),
            prepare_params=prepare_params,
            script_sha256=hp.preparation_script_sha256(),
            compute_params=(
                {**prepare_params, "stage": "full_compute", "ras_timeout_s": WINE_COMPUTE_TIMEOUT_S}
                if self.route == "wine"
                else None
            ),
        )

    def write_event_inputs(self, scenario, record: family.EventInputs) -> None:
        """The family's writer, and on route wine the full-compute parameters the solve stage reads."""
        super().write_event_inputs(scenario, record)
        if record.compute_params is not None:
            folder = family.run_dir(scenario, self.declare().output_dir)
            compute = {**record.compute_params, **family._run_paths(folder, "compute_result.json")}
            (folder / COMPUTE_PARAMETERS).write_text(json.dumps(compute, indent=2, sort_keys=True) + "\n")

    # --- consolidate: the pipe summaries (DR-7) ---------------------------------------------------------------------

    def consolidate(self, scenario) -> None:
        """Write this scenario's node and link summaries, read from the solved plan HDF, under the SWMM names.

        Each store is written through the one write choke point of the per-scenario summaries, and its successful write
        is recorded in this key's own log (``processing_log.outputs``, under the store's file name), which is the
        record the analysis consolidation reads to tell a complete store from a partial one. No clearing record is
        written here: that record belongs to the analysis's own clearing step, which writes it after it has verified
        the consolidated slice.
        """
        import time

        from hhemt.adapters._hecras_pipe_results import read_pipe_results
        from hhemt.exceptions import ProcessingError
        from hhemt.process_simulation import TRITONSWMM_sim_post_processing
        from hhemt.utils import get_file_size_MiB

        paths = scenario.scen_paths
        # The core runs a coupled adapter's act whenever any surface adapter runs, so the act keeps its own gate: the
        # paths are None unless the analysis lists this key.
        if paths.output_hecras2dpipe_node_summary is None:
            return
        self._require_route()
        plan = self.results_hdf(family.run_dir(scenario, self.declare().output_dir))
        if not family.has_results(plan):
            raise ProcessingError(
                "consolidate a HEC-RAS pipe network run", plan, "the plan HDF holds no results to read"
            )
        nodes, links = read_pipe_results(plan)
        log = scenario.get_log(KEY)
        writer = TRITONSWMM_sim_post_processing(scenario.run, model_log=log)
        for mode, summary, target in (
            (NODE_MODE, nodes, paths.output_hecras2dpipe_node_summary),
            (LINK_MODE, links, paths.output_hecras2dpipe_link_summary),
        ):
            started = time.time()
            summary = summary.assign_coords(event_iloc=scenario.event_iloc).expand_dims("event_iloc")
            writer._write_output(summary, Path(target), 5, False, mode=mode)
            log.add_sim_processing_entry(Path(target), get_file_size_MiB(Path(target)), time.time() - started, True)
        # The coupled plan also solved the 2D area, so its peaks on the native mesh are consolidated as plain 2D's are
        # (DR-3): the same store, which the analysis consolidation reads into the key's mesh group.
        super().consolidate(scenario)


def _pipe_node_location(system_name: str, node: str) -> str:
    """The boundary location of a pipe node: seven blank leading fields, a blank BC Line field, then the node's name."""
    return (
        f"Boundary Location={'':16},{'':16},{'':8},{'':8},{'':16},{'':16},{'':16},{'':32},"
        f"{f'{system_name} [{node}]':32}"
    )


def _pipe_blocks(network, types, hydrographs, settings, start, steps) -> list[str]:
    """The pipe network's unsteady-file blocks: runoff hydrographs at nodes and each outfall's boundary (ADR-24)."""
    interval = hp._interval_text(settings.hydrograph_interval_s)
    tail = ["DSS Path=", "Use DSS=False", "Use Fixed Start Time=False"]
    lines: list[str] = []
    for name, values in hydrographs.series.items():
        hp._require_finite(f"pipe node hydrograph {name!r}", values)
        lines += [
            _pipe_node_location(network.node(name).system_name, name),
            f"Interval={interval}",
            f"Flow Hydrograph= {len(values)} ",
            *hp._rows(values, 8, 10),
            "Stage Hydrograph TW Check=0",
            f"Flow Hydrograph Slope= {settings.energy_slope:g}",
            *tail,
        ]
    for outfall in network.outfalls:
        # A Culvert Opening accepts no boundary condition; the type checks already refused a stage series there.
        if types[outfall.node] != family.EXTERNAL_NODE_TYPE:
            continue
        lines.append(_pipe_node_location(network.node(outfall.node).system_name, outfall.node))
        if outfall.kind == "normal_depth":
            lines.append(f"Friction Slope={outfall.friction_slope:g},0")
        else:
            stage = outfall.stage_series_m(start, steps, settings.hydrograph_interval_s)
            hp._require_finite(f"outfall {outfall.node!r} stage series", stage)
            lines += [f"Interval={interval}", f"Stage Hydrograph= {len(stage)} ", *hp._rows(stage, 8, 10)]
        lines += tail
    return lines


def scenario_paths(
    *, sim_folder, processed_output_folder, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """The per-scenario paths of ``hecras2dpipe``: its run directory and, under the processed folder, the node and link
    summaries it consolidates (DR-7), each ``None`` when the key is not listed."""
    if not enabled:
        return registry.AdapterScenarioPaths(
            fields={"output_hecras2dpipe_node_summary": None, "output_hecras2dpipe_link_summary": None}
        )
    return registry.AdapterScenarioPaths(
        fields={
            "output_hecras2dpipe_node_summary": processed_output_folder / f"{NODE_SUMMARY_STEM}.{out_type}",
            "output_hecras2dpipe_link_summary": processed_output_folder / f"{LINK_SUMMARY_STEM}.{out_type}",
        },
        directories=(Path(sim_folder) / "out_hecras2dpipe",),
    )


registry.register(Hecras2dPipeAdapter())
