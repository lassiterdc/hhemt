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
example: ``native`` (``RasUnsteady`` outside Wine). ``wine`` names Ras.exe's own full compute under Wine, which has
no completion contract, so its launch is refused; ``none`` refuses the adapter, naming the solve stage, at resolution
and in preflight. ``SOLVE_ROUTE`` is that record's ``route``; a test pins the two together, because the record lives
with the tests and the package reads no test file.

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
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path

import numpy as np

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import _hecras_names as names
from hhemt.adapters import _hecras_pipe as pipe
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import _swmm_family as swmm_family
from hhemt.adapters import base, registry
from hhemt.adapters.hecras2d import Hecras2dAdapter, _clip_to_series, _computation_interval_s, _simulation_window
from hhemt.adapters.license import LicenseDeclaration, ProgramLicense
from hhemt.exceptions import ConfigurationError, ProcessingError
from hhemt.swmm_runnable import SECTION_ROLE_TABLE, _fold

KEY = "hecras2dpipe"
LABEL = "HEC-RAS 2D with pipe network"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this key's shared build (DR-5).
COMPILE_FLAG = "--build-hecras2dpipe"

#: The solve stage this key ships (DR-1): the ``route`` of ``pipe_measurement_record.json``.
SOLVE_ROUTE = "native"
ROUTES = ("native", "wine", "none")

#: The Ras.exe full-compute timeout the wine route allows (the Davis example solved in 1441 s).
WINE_COMPUTE_TIMEOUT_S = 6 * 3600
#: The full-compute parameter file the event writer puts beside the preparation script on route wine.
COMPUTE_PARAMETERS = "hecras_compute.json"
#: Written beside the shared build once the node types passed: node name to the type HEC-RAS holds (DR-4).
NODE_TYPES_RECORD = "pipe_node_types.json"

#: The consolidation modes of the two pipe summaries and the per-scenario store stems they read (DR-7). They are the
#: rows ``processing_analysis`` carries; ``tests/test_adapter_conformance.py`` holds the two equal.
NODE_MODE = "hecras2dpipe_swmm_node"
LINK_MODE = "hecras2dpipe_swmm_link"
#: Written beside the shared build when a node's storage is on the 2D surface: each node's crest and both volumes.
SURFACE_STORAGE_RECORD = "pipe_surface_storage.json"
#: How far a mapped node's crest may lie above the lowest ground of its connected cell.
SURFACE_STORAGE_CREST_TOLERANCE_M = 0.05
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
            network_holds_storage=True,
            network_storage_moved_by=pipe.SURFACE_STORAGE_FIELD,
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
        """The plan HDF a finished solve leaves: the published name for the native solver, ``.p01.hdf`` for Ras.exe."""
        if self.route == "wine":
            return names.project_file(folder, f"p{names.PLAN_NUMBER}.hdf")
        return names.solved_hdf(folder)

    def refuse_prepare_launch_inputs(self) -> None:
        """Route wine has no completion contract, so the prepare-only launch operation is refused."""
        if self.route == "wine":
            raise ConfigurationError(
                field="analysis.prepare_launch_inputs",
                message=(
                    f"adapter {KEY!r} route 'wine' has no completion contract, so it refuses "
                    "the prepare-launch-inputs operation"
                ),
                fix_hint="Use route 'native'",
            )

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """The family's chain on route native. Route wine is refused: nothing says when its solve has finished."""
        self._require_route()
        if self.route == "wine":
            raise ConfigurationError(
                field=f"solver_images.{KEY}.{family.SOLVE_STAGE}",
                message=(
                    f"adapter {KEY!r} route 'wine' has no completion contract: nothing defines when Ras.exe's full "
                    "compute under Wine has finished a solve, so it refuses to launch"
                ),
                fix_hint="Use route 'native'",
            )
        return super().compose_launch(
            run, pickup_where_leftoff=pickup_where_leftoff, debug=debug, verbose=verbose, executable=executable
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
    def _node_location_overrides(system) -> dict[str, tuple[float, float]]:
        """The system's pipe-node location override table (DR-4): node name to (x, y) in the system CRS."""
        table = getattr(system.cfg_system, "hecras_pipe_node_location_override_m", None) or {}
        return {str(name): (float(coords[0]), float(coords[1])) for name, coords in table.items()}

    @staticmethod
    def _top_inlet_burial_limit(system) -> float | None:
        """The system's top-inlet burial limit in m, or ``None`` when no burial check runs."""
        limit = getattr(system.cfg_system, "hecras_pipe_top_inlet_burial_limit_m", None)
        return None if limit is None else float(limit)

    @staticmethod
    def _top_inlet_burial_exempt_nodes(system) -> list[str]:
        """The node names the top-inlet burial check skips, in the system's order."""
        return [
            str(name) for name in getattr(system.cfg_system, "hecras_pipe_top_inlet_burial_exempt_nodes", None) or []
        ]

    @staticmethod
    def _surface_storage_node_areas(system) -> dict[str, float]:
        """The storage nodes whose pond the 2D surface holds, each with the base area of its small node."""
        return dict(getattr(system.cfg_system, pipe.SURFACE_STORAGE_FIELD, None) or {})

    @staticmethod
    def _translator_digest() -> str:
        """The SHA-256 of the translator's source, so a translator change is a new build."""
        return hashlib.sha256(Path(pipe.__file__).read_bytes()).hexdigest()

    def shared_stamp_extra(self, system, analysis=None) -> list[str]:
        """The family's terrain entry, then the SHA-256 of the SWMM file, of every supplementary CSV the analysis
        supplies and of the translator's source, the pipe-node minimum-area and location-override tables (DR-3, DR-1,
        DR-4), the top-inlet burial limit when one is set, and the burial exemption list and the surface-storage node
        map when they are not empty."""
        swmm_model, csvs = self._pipe_inputs(system)
        overrides = {name: list(coords) for name, coords in self._node_location_overrides(system).items()}
        digests = [
            *super().shared_stamp_extra(system, analysis),
            f"SWMM_model:{hashlib.sha256(swmm_model.read_bytes()).hexdigest()}",
            f"translator:{self._translator_digest()}",
            f"min_node_area_m2:{json.dumps(self._min_node_areas(system), sort_keys=True)}",
            f"node_location_override_m:{json.dumps(overrides, sort_keys=True)}",
        ]
        burial_limit = self._top_inlet_burial_limit(system)
        if burial_limit is not None:
            digests.append(f"top_inlet_burial_limit_m:{json.dumps(burial_limit)}")
        exempt = self._top_inlet_burial_exempt_nodes(system)
        if exempt:
            digests.append(f"top_inlet_burial_exempt_nodes:{json.dumps(sorted(exempt))}")
        surface_areas = self._surface_storage_node_areas(system)
        if surface_areas:
            digests.append(f"surface_storage_node_area_m2:{json.dumps(surface_areas, sort_keys=True)}")
        digests += [
            f"{name}:{hashlib.sha256(path.read_bytes()).hexdigest()}" for name, path in csvs.items() if path is not None
        ]
        return digests

    def _translate(self, system, *, apply_location_overrides: bool = False) -> pipe.PipeNetwork:
        swmm_model, csvs = self._pipe_inputs(system)
        translation = pipe.translate_pipe_network(
            swmm_model, csvs, self._min_node_areas(system), self._surface_storage_node_areas(system)
        )
        if translation.network is None:
            raise ConfigurationError(
                field="SWMM_model",
                message="the SWMM network cannot be translated to a HEC-RAS pipe network: "
                + "; ".join(f"{finding.field}: {finding.message}" for finding in translation.findings),
                fix_hint="; ".join(dict.fromkeys(finding.fix_hint for finding in translation.findings)),
            )
        return _apply_node_location_overrides(
            translation.network,
            self._node_location_overrides(system),
            apply=apply_location_overrides,
        )

    def shared_build_options(self, system) -> dict:
        def write_network(folder: Path) -> None:
            network = self._translate(system, apply_location_overrides=True)
            dem_name = family.terrain_file(system, KEY).name
            terrain = family.adapter_terrain(system, KEY)
            elevation = family.sample_dem(terrain, [n.x for n in network.nodes], [n.y for n in network.nodes])
            outside = [n.name for n, z in zip(network.nodes, elevation, strict=True) if not math.isfinite(float(z))]
            if outside:
                raise ConfigurationError(
                    field="SWMM_model",
                    message=f"pipe node(s) {outside[:5]} lie where the prepared DEM {dem_name} has no value",
                    fix_hint="move the node onto the DEM or fill its gap",
                )
            _refuse_buried_top_inlets(
                network,
                elevation,
                self._top_inlet_burial_limit(system),
                dem_name,
                exempt_nodes=self._top_inlet_burial_exempt_nodes(system),
            )
            pipe.write_pipe_network_hdf(
                network,
                names.project_file(folder, f"g{names.GEOMETRY_NUMBER}.hdf"),
                terrain_elevation_m={n.name: float(z) for n, z in zip(network.nodes, elevation, strict=True)},
            )

        def check_types(folder: Path) -> None:
            network = self._translate(system)
            types = family.refuse_pipe_node_types(
                names.project_file(folder, f"g{names.GEOMETRY_NUMBER}.hdf"),
                outfall_kinds={o.node: o.kind for o in network.outfalls},
                inlet_nodes=[n.name for n in network.nodes if n.top_inlet or n.side_inlet],
                storage_nodes=[n.name for n in network.nodes if n.swmm_kind == "storage"],
                runoff_nodes=list(network.runoff_nodes),
            )
            (folder / NODE_TYPES_RECORD).write_text(json.dumps(types, sort_keys=True))
            # The network here has no location override applied, so each node sits at its published point.
            if network.surface_storage:
                record = _check_surface_storage(
                    names.project_file(folder, f"g{names.GEOMETRY_NUMBER}.hdf"),
                    network,
                    family.adapter_terrain(system, KEY),
                )
                (folder / SURFACE_STORAGE_RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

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
        shared = family.shared_build_dir(
            system, mesh, grid, self.inflow_source(), self.shared_stamp_extra(system, scenario._analysis)
        )
        if not family.shared_build_complete(shared):
            raise ValueError(f"the HEC-RAS shared build does not exist at {shared}; run setup with {self.COMPILE_FLAG}")
        self._refuse_unmeasured(scenario)
        equation_sets = family.expected_equation_texts(cfg_analysis, pipe=True)
        network = self._translate(system)
        types = json.loads((shared / NODE_TYPES_RECORD).read_text())
        hyg_timeseries, hyg_locs = Path(scenario.scen_paths.hyg_timeseries), Path(scenario.scen_paths.hyg_locs)
        hydrographs = pipe.node_hydrographs(
            network,
            hyg_timeseries,
            hyg_locs,
            cell_centre_of=lambda x, y: grid.cell_centre(*grid.cell_of(x, y)),
        )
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
        outlet_stages = _outlet_stage_series(
            scenario, network, start=start, steps=steps, interval_s=settings.hydrograph_interval_s
        )
        boundaries, series = self._boundaries(scenario)
        text = hp.write_unsteady_text(settings, {}, [], boundaries, series)
        text += "\n".join(_pipe_blocks(network, types, hydrographs, settings, start, steps, outlet_stages)) + "\n"
        prepare_params = family.event_prepare_params(equation_sets)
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
            plan_text=hp.write_plan_text(
                start,
                end,
                settings,
                title=names.PROJECT_STEM,
                equation_set=cfg_analysis.hecras_equation_set,
                pipe_systems=network.system_names,
                pipe_equation_set=cfg_analysis.hecras_pipe_equation_set,
            ),
            prepare_params=prepare_params,
            script_sha256=hp.preparation_script_sha256(),
            compute_params=(
                {**prepare_params, "stage": "full_compute", "ras_timeout_s": WINE_COMPUTE_TIMEOUT_S}
                if self.route == "wine"
                else None
            ),
        )

    def write_event_inputs(self, scenario, record: family.EventInputs) -> None:
        """The family's writer, and on route wine the full-compute parameter file."""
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


def _apply_node_location_overrides(
    network: pipe.PipeNetwork,
    overrides: Mapping[str, tuple[float, float]],
    *,
    apply: bool,
) -> pipe.PipeNetwork:
    """Refuse unknown override names; when ``apply``, move the named nodes to their override coordinates (DR-4).

    Each SWMM conduit joined to a moved node takes the length of its moved path
    (:func:`hhemt.adapters._hecras_pipe.relocated_conduit_lengths`, which refuses a path of length 0).
    A name that is not a node of the translated network is refused whatever ``apply`` says, so a misspelled node
    fails the shared build and the event record alike instead of being silently ignored. The returned network is
    the translated one when ``apply`` is false, so only the geometry write uses the moved coordinates and lengths.
    """
    known = {node.name for node in network.nodes}
    unknown = sorted(name for name in overrides if name not in known)
    if unknown:
        named = ", ".join(repr(name) for name in unknown)
        raise ConfigurationError(
            field="hecras_pipe_node_location_override_m",
            message=(
                f"hecras_pipe_node_location_override_m names {named}, which is not a node of the translated pipe "
                "network"
            ),
            fix_hint=f"Correct or remove {named}",
        )
    if not apply or not overrides:
        return network
    moved = dataclasses.replace(
        network,
        nodes=tuple(
            dataclasses.replace(node, x=overrides[node.name][0], y=overrides[node.name][1])
            if node.name in overrides
            else node
            for node in network.nodes
        ),
    )
    return pipe.relocated_conduit_lengths(moved, overrides.keys())


def _refuse_buried_top_inlets(
    network: pipe.PipeNetwork,
    terrain_m: Sequence[float],
    limit_m: float | None,
    dem_name: str,
    *,
    exempt_nodes: Sequence[str] = (),
) -> None:
    """Refuse every node whose top inlet lies more than ``limit_m`` below its sampled terrain; ``None`` checks nothing.

    ``terrain_m`` is the prepared DEM sampled at each node's final, override-applied position, in node order. Side
    inlets are not checked: their elevation has its own semantics, and no measurement supports a rule for them. A node
    named in ``exempt_nodes`` is skipped and printed with its terrain and top inlet elevation; a name that is not a node
    of the network is refused, so a misspelled exemption cannot silently exempt nothing.
    """
    if limit_m is None:
        return
    known = {node.name for node in network.nodes}
    unknown = sorted(name for name in exempt_nodes if name not in known)
    if unknown:
        named = ", ".join(repr(name) for name in unknown)
        raise ConfigurationError(
            field="hecras_pipe_top_inlet_burial_exempt_nodes",
            message=(
                f"hecras_pipe_top_inlet_burial_exempt_nodes names {named}, which is not a node of the translated pipe "
                "network"
            ),
            fix_hint=f"Correct or remove {named}",
        )
    exempt = set(exempt_nodes)
    buried = []
    for node, z in zip(network.nodes, terrain_m, strict=True):
        inlet = node.top_inlet.elevation_m if node.top_inlet is not None else None
        if node.name in exempt:
            shown = "no top inlet" if inlet is None else f"top inlet {inlet:.3f} m"
            print(
                f"[hecras2dpipe] top-inlet burial check skips exempt node {node.name!r}: "
                f"terrain {float(z):.3f} m, {shown}",
                flush=True,
            )
        elif inlet is not None and float(z) - inlet > limit_m:
            buried.append((node.name, float(z), inlet))
    if not buried:
        return
    named = "; ".join(
        f"{name!r} (terrain {terrain:.3f} m, top inlet {inlet:.3f} m, {terrain - inlet:.3f} m below)"
        for name, terrain, inlet in buried
    )
    raise ConfigurationError(
        field="hecras_pipe_top_inlet_burial_limit_m",
        message=(
            f"{len(buried)} pipe node(s) carry a top inlet more than {limit_m} m below the prepared DEM {dem_name} "
            f"terrain at the node: {named}"
        ),
        fix_hint=(
            "For each node, give it a hecras_pipe_node_location_override_m entry onto the surface its inlet drains, "
            "or remove its row from the top_inlet supplementary CSV"
        ),
    )


def _decode_hdf_text(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    return str(value)


def _connectivity_field(dtype: np.dtype, *candidates: str) -> str | None:
    """The first field of ``dtype`` matching a candidate name exactly, else by case-insensitive substring."""
    names = list(dtype.names or ())
    folded = {name.casefold(): name for name in names}
    for candidate in candidates:
        if candidate.casefold() in folded:
            return folded[candidate.casefold()]
    for candidate in candidates:
        needle = candidate.casefold()
        for name in names:
            if needle in name.casefold():
                return name
    return None


def _check_surface_storage(geometry_hdf: Path, network: pipe.PipeNetwork, terrain) -> dict[str, dict[str, float]]:
    """Check that each surface-storage node's opening reaches its pond; return both volumes per node.

    The pond is the connected ground of ``terrain`` at or below the node's full level that holds the node's published
    point, or that lies nearest to it when the point is on higher ground. ``network`` must hold the published points.
    Refused, naming every node: a one-way (``surcharge_only``) opening, a crest more than
    ``SURFACE_STORAGE_CREST_TOLERANCE_M`` above the lowest ground of the connected cell, a crest below the invert, and a
    connected cell that holds none of the pond. The returned ``surface_volume_m3`` is the pond's volume between the
    crest and the full level.
    """
    from rasterio.features import geometry_mask
    from scipy import ndimage
    from shapely.geometry import Polygon

    ground = terrain.values
    transform = terrain.rio.transform()
    pixel_area = abs(transform.a * transform.e)
    record: dict[str, dict[str, float]] = {}
    refusals: list[str] = []
    for storage in network.surface_storage:
        node = network.node(storage.name)
        inlet = node.top_inlet
        assert inlet is not None, "the translator refuses a surface-storage node with no top inlet"
        cell, cell_minimum, outline = _connected_cell(geometry_hdf, storage.name)
        crest, full = inlet.elevation_m, storage.full_level_m
        if inlet.surcharge_only:
            refusals.append(f"{storage.name!r} has a surcharge_only opening, which lets no pond water into the pipes")
        if crest > cell_minimum + SURFACE_STORAGE_CREST_TOLERANCE_M:
            refusals.append(
                f"{storage.name!r} has its crest at {crest:.3f} m, above the lowest ground {cell_minimum:.3f} m of its "
                f"connected cell {cell}"
            )
        if crest < node.invert_m:
            refusals.append(f"{storage.name!r} has its crest at {crest:.3f} m, below its invert {node.invert_m:.3f} m")
        pond = ground <= full
        if pond.any():
            rows, cols = np.nonzero(pond)
            xs, ys = transform * (cols + 0.5, rows + 0.5)
            nearest = np.argmin((xs - node.x) ** 2 + (ys - node.y) ** 2)
            labels, _ = ndimage.label(pond)
            pond = labels == labels[rows[nearest], cols[nearest]]
        polygon = Polygon(outline)
        in_cell = geometry_mask([polygon], ground.shape, transform, invert=True)
        if not in_cell.any():  # a cell smaller than a terrain pixel holds no pixel centre
            in_cell = geometry_mask([polygon], ground.shape, transform, invert=True, all_touched=True)
        if not (in_cell & pond).any():
            refusals.append(
                f"{storage.name!r} connects to cell {cell}, which holds none of the ground that fills to its full "
                f"level {full:.3f} m"
            )
        depth = np.clip(full - np.maximum(ground[pond], crest), 0.0, None)
        record[storage.name] = {
            "cell": cell,
            "crest_m": crest,
            "cell_minimum_m": cell_minimum,
            "full_level_m": full,
            "surface_volume_m3": float(depth.sum(dtype="float64")) * pixel_area,
            "swmm_volume_m3": storage.swmm_volume_m3,
        }
    if refusals:
        raise ConfigurationError(
            field=pipe.SURFACE_STORAGE_FIELD,
            message="a surface-storage node does not reach its pond: " + "; ".join(refusals),
            fix_hint=(
                "Set the node's top_inlet_elevation to the lowest ground of its connected cell, make the opening "
                "two-way, or move the node onto the pond with hecras_pipe_node_location_override_m"
            ),
        )
    return record


def read_back_node_connection(geometry_hdf, node: str) -> tuple[int, float]:
    """The cell HEC-RAS connects pipe ``node`` to and that cell's ``Cells Minimum Elevation`` (DR-4).

    Read from a compiled HEC-RAS geometry HDF. ``Node ID`` in ``Node Surface Connectivity`` is the node's zero-based
    row in ``Geometry/Pipe Nodes/Attributes`` (the stored schema has ``Node ID`` equal to ``Node Indices``
    elementwise as a permutation of the row indices, so neither the row's position in the connectivity table nor
    ``Node Indices[row]`` identifies the node). The matching record's ``Sublayer ID`` is the cell index in
    ``Geometry/2D Flow Areas/<area>/Cells Minimum Elevation``. Returns
    ``(connected_cell, cells_minimum_elevation)``.
    """
    _area, cell, minimum = _node_connection(geometry_hdf, node)
    return cell, minimum


def _connected_cell(geometry_hdf, node: str) -> tuple[int, float, np.ndarray]:
    """:func:`read_back_node_connection` and the corner coordinates of the connected cell."""
    import h5py

    area, cell, minimum = _node_connection(geometry_hdf, node)
    path = Path(geometry_hdf)
    with h5py.File(path, "r") as hdf:
        group = hdf[f"Geometry/2D Flow Areas/{area}"]
        try:
            corners = group["Cells FacePoint Indexes"][cell]
            points = group["FacePoints Coordinate"][:]
        except KeyError:
            raise ProcessingError(
                "read back a HEC-RAS mesh cell",
                path,
                f"2D flow area {area!r} has no Cells FacePoint Indexes and FacePoints Coordinate",
            ) from None
    return cell, minimum, points[corners[corners >= 0]]


def _node_connection(geometry_hdf, node: str) -> tuple[str, int, float]:
    """The 2D flow area, cell and cell minimum elevation of pipe ``node``'s surface connection."""
    import h5py

    path = Path(geometry_hdf)
    operation = "read back a HEC-RAS pipe node surface connection"
    try:
        hdf = h5py.File(path, "r")
    except OSError as exc:
        raise ProcessingError(operation, path, f"the file does not open as an HDF5 geometry file: {exc}") from exc
    with hdf:
        try:
            table = hdf["Geometry/Pipe Nodes/Attributes"][:]
        except KeyError:
            raise ProcessingError(
                operation, path, "the geometry HDF has no Geometry/Pipe Nodes/Attributes table"
            ) from None
        names = [_decode_hdf_text(name).strip() for name in table["Name"]]
        if node not in names:
            raise ProcessingError(operation, path, f"the geometry HDF has no pipe node {node!r}")
        row = names.index(node)
        table_fields = table.dtype.names or ()
        system_name = _decode_hdf_text(table["System Name"][row]).strip() if "System Name" in table_fields else None
        networks = hdf.get("Geometry/Pipe Networks")
        if networks is None:
            raise ProcessingError(operation, path, "the geometry HDF holds no Geometry/Pipe Networks group")
        candidates: list[tuple[str, h5py.Group]] = []
        if system_name and system_name in networks and isinstance(networks[system_name], h5py.Group):
            candidates.append((system_name, networks[system_name]))
        candidates += [
            (name, obj) for name, obj in networks.items() if isinstance(obj, h5py.Group) and name != system_name
        ]
        sublayer_id: int | None = None
        for network_name, group in candidates:
            if "Node Surface Connectivity" not in group:
                continue
            data = group["Node Surface Connectivity"][:]
            node_field = _connectivity_field(data.dtype, "Node ID", "NodeID")
            sublayer_field = _connectivity_field(data.dtype, "Sublayer ID", "Sublayer")
            if node_field is None or sublayer_field is None:
                continue
            node_ids = np.asarray(data[node_field]).reshape(-1).astype("int64")
            sublayers = np.asarray(data[sublayer_field]).reshape(-1).astype("int64")
            # Node ID is the node's zero-based attribute row; the connectivity table is permuted, so match the
            # record whose Node ID equals the row. A missing or duplicated record is refused, never guessed from
            # a neighbouring row or from Node Indices[row].
            matches = np.flatnonzero(node_ids == row)
            if matches.size > 1:
                raise ProcessingError(
                    operation,
                    path,
                    f"pipe node {node!r} (attribute row {row}) has {matches.size} Node Surface Connectivity records "
                    f"in pipe network {network_name!r}",
                )
            if matches.size == 1:
                sublayer_id = int(sublayers[int(matches[0])])
                break
        if sublayer_id is None:
            raise ProcessingError(operation, path, f"the geometry HDF has no surface connection for pipe node {node!r}")
        areas = hdf.get("Geometry/2D Flow Areas")
        if areas is None:
            raise ProcessingError(operation, path, "the geometry HDF holds no Geometry/2D Flow Areas group")
        area_names: list[str] = []
        attributes = areas.get("Attributes")
        if attributes is not None:
            try:
                table_areas = attributes[:]
                if "Name" in (table_areas.dtype.names or ()):
                    area_names = [_decode_hdf_text(name).strip() for name in table_areas["Name"]]
            except (AttributeError, TypeError):
                area_names = []
        if not area_names:
            area_names = [name for name, obj in areas.items() if isinstance(obj, h5py.Group)]
        areas_with_elevation: list[tuple[str, np.ndarray]] = []
        for area in area_names:
            group = areas.get(area)
            if not isinstance(group, h5py.Group):
                continue
            dataset = group.get("Cells Minimum Elevation")
            if dataset is None:
                dataset = group.get("Cells Minimum Elevations")
            if dataset is None:
                continue
            areas_with_elevation.append((area, np.asarray(dataset[:]).reshape(-1)))
        if not areas_with_elevation:
            raise ProcessingError(operation, path, "the geometry HDF holds no 2D flow area Cells Minimum Elevation")
        if len(areas_with_elevation) > 1:
            in_range = [pair for pair in areas_with_elevation if 0 <= sublayer_id < pair[1].size]
            if len(in_range) != 1:
                named = [pair[0] for pair in areas_with_elevation]
                raise ProcessingError(
                    operation,
                    path,
                    f"the geometry HDF holds {len(named)} 2D flow areas {named} and the connected cell does not "
                    "identify one",
                )
            areas_with_elevation = in_range
        area_name, elevations = areas_with_elevation[0]
        if not 0 <= sublayer_id < elevations.size:
            raise ProcessingError(
                operation,
                path,
                f"pipe node {node!r} connects to cell {sublayer_id}, outside 2D flow area {area_name!r}'s "
                f"{elevations.size} cells",
            )
        return area_name, sublayer_id, float(elevations[sublayer_id])


def _pipe_node_location(system_name: str, node: str) -> str:
    """The boundary location of a pipe node: seven blank leading fields, a blank BC Line field, then the node's name."""
    return (
        f"Boundary Location={'':16},{'':16},{'':8},{'':8},{'':16},{'':16},{'':16},{'':32},"
        f"{f'{system_name} [{node}]':32}"
    )


def _pipe_blocks(network, types, hydrographs, settings, start, steps, outlet_stages) -> list[str]:
    """The pipe network's unsteady-file blocks: runoff hydrographs at nodes and each outfall's boundary (ADR-24).

    ``outlet_stages`` maps each mapped outlet to its stage series on the hydrograph clock (DR-2); that series
    replaces the translated template boundary, including a normal-depth template, and is never a fallback.
    """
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
        mapped = outlet_stages.get(outfall.node)
        if mapped is not None:
            stage = [float(v) for v in mapped]
            hp._require_finite(f"outfall {outfall.node!r} stage series", stage)
            lines += [f"Interval={interval}", f"Stage Hydrograph= {len(stage)} ", *hp._rows(stage, 8, 10)]
        elif outfall.kind == "normal_depth":
            lines.append(f"Friction Slope={outfall.friction_slope:g},0")
        else:
            stage = outfall.stage_series_m(start, steps, settings.hydrograph_interval_s)
            hp._require_finite(f"outfall {outfall.node!r} stage series", stage)
            lines += [f"Interval={interval}", f"Stage Hydrograph= {len(stage)} ", *hp._rows(stage, 8, 10)]
        lines += tail
    return lines


def _outlet_stage_series(scenario, network, *, start, steps: int, interval_s: int) -> dict[str, list[float]]:
    """Every mapped outlet's stage series on the hydrograph clock (DR-2).

    A mapped outlet is one the analysis names in ``water_level_boundary_outfall_variables``, or one a
    ``water_level`` record of the external-boundary layer names. Its stage is built from its record through
    :func:`_sampled_record_stage`; a mapped outlet with no record raises a :class:`ConfigurationError` naming it.
    An outfall outside the map and the records is absent from the result, so its translated template boundary is
    written unchanged.
    """
    from hhemt import water_level_boundary as wlb

    cfg_analysis = scenario._analysis.cfg_analysis
    records, _problems = wlb.boundary_records_for(cfg_analysis, scenario._system.cfg_system)
    variables = getattr(cfg_analysis, "water_level_boundary_outfall_variables", None) or {}
    by_outlet: dict[str, object] = {}
    for record in records:
        if record.kind != "water_level":
            continue
        for name in record.outfalls:
            by_outlet.setdefault(_fold(name), record)
    mapped = set(by_outlet) | {_fold(name) for name in variables}
    stages: dict[str, list[float]] = {}
    for outfall in network.outfalls:
        key = _fold(outfall.node)
        if key not in mapped:
            continue
        record = by_outlet.get(key)
        if record is None:
            raise ConfigurationError(
                field="analysis.water_level_boundary_outfall_variables",
                message=f"mapped outlet {outfall.node!r} has no water_level record",
                fix_hint="Add the outlet to a water_level record of external_boundary_gis, or remove it from the map",
            )
        stages[outfall.node] = _sampled_record_stage(
            scenario, record, outfall.node, start=start, steps=steps, interval_s=interval_s
        )
    return stages


def _sampled_record_stage(scenario, record, outlet: str, *, start, steps: int, interval_s: int) -> list[float]:
    """One mapped outlet's stage on the hydrograph clock from its water-level record (DR-2).

    The record is resolved through :func:`hhemt.water_level_boundary.boundary_level_series`, the same function
    that feeds TRITON and SWMM, and sampled by linear interpolation at ``start + k * interval_s`` for
    ``k = 0..steps-1``. An unresolved record, a series that does not cover the solver clock, or a non-finite value
    raises a :class:`ConfigurationError` naming the outlet: there is no clamping and no template fallback.
    """
    from hhemt import water_level_boundary as wlb

    cfg_analysis = scenario._analysis.cfg_analysis
    if getattr(cfg_analysis, "water_level_boundary_series_source", None) == "weather_time_series":
        variables = getattr(cfg_analysis, "water_level_boundary_outfall_variables", None) or {}
        if _fold(outlet) not in {_fold(name) for name in variables}:
            raise ConfigurationError(
                field="analysis.water_level_boundary_outfall_variables",
                message=(
                    f"outlet {outlet!r}, record {record.index} is named by the record but missing from "
                    "water_level_boundary_outfall_variables"
                ),
                fix_hint=(
                    f"Add {outlet!r} to analysis.water_level_boundary_outfall_variables, mapping it to its weather "
                    "variable"
                ),
            )
    clock_span_s = max(steps - 1, 0) * interval_s
    clock_end = start + timedelta(seconds=clock_span_s)
    try:
        level = wlb.boundary_level_series(scenario, record)
    except ProcessingError as exc:
        raise ConfigurationError(
            field="analysis.external_boundary_gis",
            message=f"outlet {outlet!r}, record {record.index}: {exc.reason or exc}",
            fix_hint="Give the record a series that covers the event's simulation window",
        ) from exc
    except KeyError as exc:
        raise ConfigurationError(
            field="analysis.water_level_boundary_outfall_variables",
            message=f"outlet {outlet!r}, record {record.index}: water-level series could not be resolved ({exc})",
            fix_hint=(
                f"Add {outlet!r} to analysis.water_level_boundary_outfall_variables and give its variable a unit and "
                "datum offset"
            ),
        ) from exc
    meters = [float(v) for v in level.meters]
    if not meters or len(level.times) != len(meters):
        raise ConfigurationError(
            field="analysis.external_boundary_gis",
            message=f"outlet {outlet!r}, record {record.index} holds no water-level series",
        )
    if not all(math.isfinite(v) for v in meters):
        raise ConfigurationError(
            field="analysis.external_boundary_gis",
            message=f"outlet {outlet!r}, record {record.index} holds a non-finite water level",
            fix_hint="Fill or remove the missing values in the water-level record",
        )
    seconds = [(t - start).total_seconds() for t in level.times]
    if seconds[0] > 0.0 or seconds[-1] < clock_span_s:
        raise ConfigurationError(
            field="analysis.external_boundary_gis",
            message=(
                f"outlet {outlet!r}, record {record.index} covers {level.times[0].isoformat()} to "
                f"{level.times[-1].isoformat()}, which does not span the simulation window "
                f"{start.isoformat()} to {clock_end.isoformat()}"
            ),
            fix_hint="Give the record a series that spans the event's simulation window",
        )
    order = np.argsort(seconds, kind="stable")
    xs = np.asarray([seconds[i] for i in order], dtype="float64")
    ys = np.asarray([meters[i] for i in order], dtype="float64")
    clock = np.arange(steps, dtype="float64") * interval_s
    stage = np.interp(clock, xs, ys)
    return [float(v) for v in stage]


def _outlet_block_matches(location_line: str, outlet: str) -> bool:
    """Whether a ``Boundary Location=`` line names ``outlet`` as a pipe node (``<system> [<node>]``)."""
    field = location_line.split(",", 8)[-1].strip()
    match = re.search(r"\[([^\[\]]+)\]\s*$", field)
    node = match.group(1).strip() if match is not None else field
    return _fold(node) == _fold(outlet)


def _stage_row_tokens(line: str) -> list[str]:
    """Split one hydrograph row: eight-character fixed fields, or whitespace tokens when it is not fixed-width."""
    text = line.rstrip("\r\n")
    if text.strip() and len(text) % 8 == 0:
        chunks = [text[i : i + 8] for i in range(0, len(text), 8)]
        if all(chunk.strip() for chunk in chunks):
            try:
                for chunk in chunks:
                    float(chunk)
            except ValueError:
                pass
            else:
                return chunks
    return text.split()


def _stage_values(lines: Sequence[str], count: int) -> list[float]:
    """The first ``count`` numeric values of a stage-hydrograph block, refusing a short or malformed block."""
    values: list[float] = []
    for line in lines:
        if len(values) >= count:
            break
        if not line.strip():
            continue
        if line.lstrip().startswith(("DSS Path=", "Use DSS=", "Use Fixed Start Time=", "Friction Slope=")):
            break
        try:
            values.extend(float(token) for token in _stage_row_tokens(line))
        except ValueError as exc:
            raise ValueError(f"stage hydrograph row {line!r} is not numeric") from exc
    if len(values) < count:
        raise ValueError(f"Stage Hydrograph declares {count} values but only {len(values)} were read")
    return values[:count]


def read_back_outlet_stage(unsteady_text: str, outlet: str) -> list[float] | None:
    """The stage hydrograph HEC-RAS reads for ``outlet`` in ``unsteady_text``, or ``None`` when there is none.

    The pipe network writes each outfall's block after a ``Boundary Location=`` line whose node field is
    ``<system> [<node>]``, with ``Interval=`` and ``Stage Hydrograph= N`` followed by N values in eight-character
    fields (ten per row, as :func:`hhemt.adapters._hecras_project._rows` writes them). A normal-depth block carries
    ``Friction Slope=`` instead and gives ``None``. A short or malformed stage block raises :class:`ValueError`.
    """
    lines = unsteady_text.splitlines()
    for index, line in enumerate(lines):
        if not (line.startswith("Boundary Location=") and _outlet_block_matches(line, outlet)):
            continue
        block_end = index + 1
        while block_end < len(lines) and not lines[block_end].startswith("Boundary Location="):
            block_end += 1
        block = lines[index + 1 : block_end]
        for k, block_line in enumerate(block):
            match = re.match(r"^\s*Stage Hydrograph\s*=\s*(\d+)\s*$", block_line)
            if match is not None:
                return _stage_values(block[k + 1 :], int(match.group(1)))
        return None
    return None


def _series_floats(values) -> list[float]:
    for attr in ("meters", "series", "stage_series"):
        if hasattr(values, attr):
            values = getattr(values, attr)
            break
    return [float(v) for v in values]


def _outlet_series_pairs(records) -> list[tuple[str, list[float]]]:
    """The ``(outlet, expected stage series)`` pairs of ``records``, in the container forms the checks accept."""
    if isinstance(records, Mapping):
        return [(str(outlet), _series_floats(values)) for outlet, values in records.items()]
    pairs: list[tuple[str, list[float]]] = []
    for item in records:
        if isinstance(item, tuple) and len(item) == 2 and hasattr(item[0], "outfalls"):
            expected = _series_floats(item[1])
            pairs.extend((str(name), list(expected)) for name in item[0].outfalls)
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            pairs.append((item[0], _series_floats(item[1])))
        elif hasattr(item, "outfalls") and any(hasattr(item, a) for a in ("meters", "series", "stage_series")):
            expected = _series_floats(item)
            pairs.extend((str(name), list(expected)) for name in item.outfalls)
        else:
            raise TypeError(
                "records must map each outlet to its expected stage series, or give (outlet, series) pairs; "
                f"got {item!r}"
            )
    return pairs


def check_outlet_blocks(unsteady_path, records, tol_m: float = 0.001) -> dict[str, dict[str, str]]:
    """The DR-1 launch gate: read each outlet's written stage block back and compare it with its record.

    ``records`` gives each outlet's expected stage series on the hydrograph clock: a mapping outlet to series, a
    sequence of ``(outlet, series)`` pairs, ``(record, series)`` pairs with the record's ``outfalls`` names, or
    record-like objects carrying ``outfalls`` and ``meters``. An outlet passes when its written block has as many
    steps as the record and every written value is finite and within ``tol_m`` meters of the expected value.
    Returns ``{outlet: {"verdict": "pass"|"fail", "sha256": <sha256 of unsteady_path>}}``.
    """
    path = Path(unsteady_path)
    text = path.read_text(encoding="utf-8")
    digest = family.file_sha256(path)
    results: dict[str, dict[str, str]] = {}
    for outlet, expected in _outlet_series_pairs(records):
        try:
            written = read_back_outlet_stage(text, outlet)
        except ValueError:
            written = None
        passed = (
            written is not None
            and bool(expected)
            and len(written) == len(expected)
            and all(
                math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol_m
                for a, b in zip(written, expected, strict=True)
            )
        )
        results[outlet] = {"verdict": "pass" if passed else "fail", "sha256": digest}
    return results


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
