"""The one adapter of the seam's conformance suite that wraps no compiled executable.

TO-3 requires one conformance suite run against the three adapters *and* one test double
that wraps no compiled executable, so ASR-6 is exercised and not asserted. This is that
double: a plain class implementing the six acts under the key ``double``, whose launch
stages start the session's Python on :mod:`tests.adapter_double.double_launch`. Importing
this module registers nothing; :mod:`tests.adapter_double.registered_double` registers it.

It is also DR-8's fixture. Its descriptor declares a strict subset of the ``[RAINGAGES]``
and ``[TIMESERIES]`` sections the hydrology role needs, which is what lets the
translatability preflight's refusal be exercised by a translator-free adapter.

The double's ``DoubleScenario`` / ``DoubleRun`` stand in for the core's scenario and run
objects. The seam being tested is the act set and the two returned records, not the core's
object graph: a double that could only be called with a prepared TRITON-SWMM scenario
would compile a solver and stop being a double.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from hhemt.adapters import base, registry
from hhemt.adapters.license import LicenseDeclaration

DOUBLE_KEY = "double"
#: The launch script reads the same variable name and must not import this module (it is a
#: launched program, so it may not need hhemt), so the name is spelled twice. A drift fails
#: the lifecycle test: the script would raise ``KeyError`` and exit non-zero.
SEED_ENV = "HHEMT_DOUBLE_SEED"
SEED = 7
INPUTS_FILENAME = "double_inputs.json"
DEPTH_FILENAME = "depth.csv"
DONE_FILENAME = ".done"
PREPARED_FILENAME = "prepared.txt"
#: The second stage names an image (DR-1), so the suite exercises an image-bearing stage without a container.
SOLVE_IMAGE = "d" * 64
CELLS = 4
INFLOW = 1.0
#: The products the double takes from a prebuilt model directory (DR-15): both ``ScenarioInput`` values.
PREBUILT_CONTENTS = frozenset({"surface_products", "swmm_network"})

#: The double's consolidated group, by renderer kind. The leading segment is the tree family
#: ``registry.family_for("double")`` -- a new key defaults to its own name.
CONSOLIDATED_GROUPS: dict[str, str] = {"peak_flood_depth": "/double/double/summary"}

#: A strict subset of the sections the hydrology role needs (DR-8).
TRANSLATED_SECTIONS: dict[str, frozenset[str]] = {
    "hydrology": frozenset({"RAINGAGES", "TIMESERIES"}),
}

LAUNCH_SCRIPT = Path(__file__).with_name("double_launch.py")

#: The double's supplementary input (DR-11, DR-12): one keyed element kind (rows of ``[JUNCTIONS]``, whose first
#: token names the element) and one unkeyed kind (no SWMM counterpart).
SUPPLEMENTARY_INPUT_NAME = "double_geometry"
KEYED_KIND = base.SupplementaryElementKind(name="node", value_kinds=("rim_elevation", "area"), swmm_section="JUNCTIONS")
UNKEYED_KIND = base.SupplementaryElementKind(name="boundary", value_kinds=("stage_offset",))
SUPPLEMENTARY_INPUTS = (
    base.SupplementaryInput(name=SUPPLEMENTARY_INPUT_NAME, element_kinds=(KEYED_KIND, UNKEYED_KIND)),
)

#: The double accepts both runoff-source selections (DR-6, DR-12); each reads one source name.
RUNOFF_SOURCES: dict[str, str] = {"swmm_hydrographs": "hydrology", "rain_on_grid": "rain_on_grid"}


@dataclass(frozen=True, slots=True)
class DoubleScenario:
    """The double's per-scenario paths, under one root directory."""

    root: Path
    #: A prebuilt model directory (DR-15): ``build_inputs`` copies its files into ``prebuilt_dir`` instead of
    #: building the products the double declares as prebuilt.
    prebuilt: Path | None = None
    #: The effective DEM file this scenario's run reads (DR-9). When set with ``analysis_dir``, ``build_inputs``
    #: names and hashes it in ``{analysis_dir}/adapter_inputs/{key}/terrain.json``, as every adapter does.
    terrain: Path | None = None
    analysis_dir: Path | None = None

    @property
    def inputs_file(self) -> Path:
        return self.root / INPUTS_FILENAME

    @property
    def prebuilt_dir(self) -> Path:
        return self.root / "prebuilt"

    @property
    def output_dir(self) -> Path:
        return self.root / "sim" / "out"

    @property
    def depth_file(self) -> Path:
        return self.output_dir / DEPTH_FILENAME

    @property
    def done_marker(self) -> Path:
        return self.output_dir / DONE_FILENAME

    @property
    def prepared_marker(self) -> Path:
        return self.root / PREPARED_FILENAME


@dataclass(frozen=True, slots=True)
class DoubleRun:
    """The double's per-run stand-in: one scenario, launched once."""

    scenario: DoubleScenario


def _has_rows(path: Path) -> bool:
    return any(line.strip() for line in path.read_text().splitlines())


def resource_evidence(analysis, scen, event_iloc: int, key: str) -> dict:
    """The double requests one serial Python process and emits no hardware measurements."""
    return {
        "run_mode": "serial",
        "n_mpi_procs": 1,
        "n_omp_threads": 1,
        "n_gpus": 0,
        "backend_used": "python",
        "n_nodes": 1,
        "actual_nTasks": None,
        "actual_omp_threads": None,
        "actual_gpus": None,
        "actual_total_gpus": None,
        "actual_gpu_backend": None,
        "actual_distinct_gpus": None,
        "gpu_binding_verdict": None,
        "actual_build_type": None,
        "actual_cpu": None,
        "actual_gpu": None,
    }


class DoubleAdapter:
    """An adapter over a Python script instead of a solver binary."""

    #: The double writes no ``config_NNNN.cfg`` checkpoint, so the core's resume branch is a
    #: no-op for it. Declared here because the runner asks every adapter this question.
    WRITES_CHECKPOINTS = False

    def declare(self) -> base.Descriptor:
        return base.Descriptor(
            key=DOUBLE_KEY,
            label="Test Double",
            license_declaration=LicenseDeclaration(),
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            accepted_scenario_inputs=frozenset(),
            prebuilt_contents=PREBUILT_CONTENTS,
            translated_swmm_sections=TRANSLATED_SECTIONS,
            consolidated_groups=CONSOLIDATED_GROUPS,
            # The double's per-scenario output is its scenario root, and it keeps no
            # checkpoints, so the descriptor names no hotstart directory.
            output_dir="",
            hotstart_cfg_dir=None,
            in_sif_executable="",
            writes_checkpoints=False,
            # No build lifecycle, so nothing to refuse (ASR-6).
            compile_refusal="",
            performance_summary_path=None,
            performance_summary_reader=None,
            performance_summary_mode=None,
            compilation_success_attr=None,
            compilation_label="",
            gpu_compile_path_attr=None,
            software_source=None,
            raw_binary_attr="depth_file",
            raw_binary_name=DEPTH_FILENAME,
            resource_reader=resource_evidence,
            defect_triggers=frozenset(),
            resume_schedule_evidence=None,
            coupling_diagnostics_group=None,
            runoff_sources=RUNOFF_SOURCES,
            supplementary_inputs=SUPPLEMENTARY_INPUTS,
        )

    def provision(self, system) -> None:
        """Nothing to provision: the double has no build lifecycle (ASR-6)."""

    def build_inputs(self, scenario: DoubleScenario) -> None:
        scenario.root.mkdir(parents=True, exist_ok=True)
        scenario.inputs_file.write_text(json.dumps({"inflow": INFLOW, "cells": CELLS}) + "\n")
        if scenario.prebuilt is not None:
            shutil.copytree(scenario.prebuilt, scenario.prebuilt_dir, dirs_exist_ok=True)
        if scenario.terrain is not None:
            from hhemt.comparison import write_terrain_record

            write_terrain_record(scenario.analysis_dir, self.declare().key, scenario.terrain)

    def compose_launch(
        self,
        run: DoubleRun,
        *,
        pickup_where_leftoff: bool,
        debug: bool = False,
        verbose: bool = True,
        executable: str | None = None,
    ) -> tuple[base.LaunchStage, ...]:
        """Two stages on the launch script: ``prepare``, then the image-bearing ``solve``; no checkpoints."""
        script, root = str(LAUNCH_SCRIPT), str(run.scenario.root)
        return (
            base.LaunchStage(
                name="prepare",
                executable=executable or sys.executable,
                arguments=(script, root, "prepare"),
                environment={SEED_ENV: str(SEED)},
                sim_start_reporting_tstep=0,
                # Serial only, so no GPU guard record applies (DR-5).
                gpu_guard_record_key=None,
            ),
            base.LaunchStage(
                name="solve",
                executable=executable or sys.executable,
                arguments=(script, root, "solve"),
                environment={SEED_ENV: str(SEED)},
                sim_start_reporting_tstep=0,
                gpu_guard_record_key=None,
                image=SOLVE_IMAGE,
            ),
        )

    def launch_input_names(self) -> tuple[str, ...]:
        """The files the preparation stage records, relative to the double's output directory."""
        return (INPUTS_FILENAME, PREPARED_FILENAME)

    def judge_completion(self, run: DoubleRun, stage: int) -> base.CompletionVerdict:
        """Read the files of stage ``stage``: a marker without its outputs is a failure, not a completion."""
        scenario = run.scenario
        if stage == 0:
            if not scenario.prepared_marker.exists():
                return base.CompletionVerdict.INCOMPLETE
            if not scenario.prepared_marker.read_text().strip():
                return base.CompletionVerdict.FAILED
            return base.CompletionVerdict.COMPLETE
        if not scenario.done_marker.exists():
            return base.CompletionVerdict.INCOMPLETE
        if not scenario.depth_file.exists() or not _has_rows(scenario.depth_file):
            return base.CompletionVerdict.FAILED
        return base.CompletionVerdict.COMPLETE

    # --- the per-scenario reads and resume acts the core makes of an adapter ---------------

    def host_executable(self, run: DoubleRun) -> Path | None:
        """The double launches the session's own Python interpreter."""
        return Path(sys.executable)

    def output_dir(self, run: DoubleRun) -> Path | None:
        """The double's per-scenario output directory is its scenario root."""
        return run.scenario.root

    def container_output_dir(self, run: DoubleRun) -> Path | None:
        """Nothing is bound for the double: it runs no container."""
        return None

    def hotstart_cfg_dir(self, run: DoubleRun) -> Path | None:
        """The double writes no checkpoint, so it has no hotstart cfg directory."""
        return None

    def complete_hotstart_cfgs(self, run: DoubleRun) -> list[tuple[int, Path]]:
        """The double writes no checkpoint, so nothing is complete."""
        return []

    def retrieve_hotstart_cfg(self, run: DoubleRun) -> Path | None:
        """The double always starts clean."""
        return None

    def prune_hotstart_cfgs_above_step(self, run: DoubleRun, *, target_step: int) -> int:
        """The double has no checkpoint to prune."""
        return 0

    def consolidate(self, scenario: DoubleScenario) -> None:
        """Write the one declared group, under this adapter's tree family."""
        values = np.loadtxt(scenario.depth_file, dtype=float, ndmin=1)
        for renderer_kind, group in CONSOLIDATED_GROUPS.items():
            target = scenario.root / "consolidated" / group.lstrip("/")
            target = target.with_suffix(".nc")
            target.parent.mkdir(parents=True, exist_ok=True)
            xr.Dataset(
                {"max_flood_depth": ("cell", values)},
                attrs={"tree_family": registry.family_for(DOUBLE_KEY), "renderer_kind": renderer_kind},
            ).to_netcdf(target)
