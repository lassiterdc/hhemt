"""The `swmm` adapter: the standalone drainage network, run by SWMM.

ADR-2 puts every solver-specific act behind this class; ADR-3 registers it under the key
``swmm``, unchanged, so every persisted name survives. DR-4's values:

- it accepts the SWMM network and not the 2D surface products, so it is not a coupled
  adapter;
- it reads the SWMM ``full`` role (the standalone comparison model), so it declares every
  section that role model carries;
- it writes one consolidated group, its link arm, under the pinned ``swmm_only`` family;
- it accepts the serial form only. SWMM is CPU-only and its command is never wrapped in
  srun or mpirun, which is why its launch stage declares one form and (DR-5) the core
  gives it the bind-only container environment, no GPU guard, no srun and a reporting start
  step of 0.

DR-6's per-scenario paths are declared by ``scenario_paths`` below, spelled exactly as
``scenario.py`` spelled them before the split. The standalone executable is the system's
compiled ``runswmm``, which the system already resolves; the scenario does not spell it.
"""

from __future__ import annotations

from pathlib import Path

from hhemt.adapters import _swmm_family, base, registry
from hhemt.adapters.license import SWMM_LICENSE, LicenseDeclaration
from hhemt.swmm_runnable import SECTION_ROLE_TABLE

KEY = "swmm"
LABEL = "SWMM"
#: The outputs this adapter consolidates, in the per-scenario reader's ``which`` vocabulary:
#: it reads only a SWMM model, so only the SWMM arm is processed.
WHICH = "SWMM"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this adapter's build
#: (see ``adapters.triton.COMPILE_FLAG``).
COMPILE_FLAG = "--compile-swmm"
#: The SWMM role this adapter's solver reads.
SWMM_ROLE = "full"


def _sections_the_role_carries(role: str) -> frozenset[str]:
    """Every SWMM section ``role``'s derived model carries: the table does not drop it.

    A cell's first character is its code (K keep, D drop, R rewrite, F filter, C convert),
    so "carried" is "not D". Derived from the one closed section table rather than typed.
    """
    return frozenset(name for name, cells in SECTION_ROLE_TABLE.items() if not cells[role].startswith("D"))


class SWMMAdapter:
    """The seam's adapter for the standalone SWMM model."""

    #: Whether this solver's resume reads the coupled SWMM exchange-replay side-file. This is
    #: internal to the adapter's own pick, not a read the core makes, so it stays a class fact.
    EXCHANGE_REPLAY_AWARE = False

    def declare(self) -> base.Descriptor:
        """DR-4's values for ``swmm``."""
        return base.Descriptor(
            key=KEY,
            label=LABEL,
            license_declaration=LicenseDeclaration((SWMM_LICENSE,)),
            vocabulary_extension=_swmm_family.REPORT_VOCABULARY,
            launch_capabilities=base.LaunchCapabilities(frozenset({base.ParallelForm.SERIAL})),
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SWMM_NETWORK}),
            # Standalone SWMM starts from the network's own initial conditions and has no surface to seed (DR-5).
            initial_water_sources=frozenset(),
            reads_initial_discharge=False,
            runoff_sources={"swmm_hydrographs": "hydrology"},
            # SWMM's own hydrology applies the infiltration the subcatchments declare.
            applies_rainfall_losses=True,
            translated_swmm_sections={SWMM_ROLE: _sections_the_role_carries(SWMM_ROLE)},
            consolidated_groups={"conduit_flow": "/swmm_only/swmm_link/summary"},
            # SWMM carries no ``out_swmm`` field on ScenarioPaths: its report and binary output
            # are the two declared files under this directory name, resolved under sim_folder.
            output_dir="out_swmm",
            hotstart_cfg_dir=None,
            in_sif_executable="runswmm",
            writes_checkpoints=False,
            compile_refusal="SWMM has not been compiled",
            compilation_success_attr="compilation_swmm_successful",
            compilation_label="SWMM",
            software_source="swmm",
            raw_binary_attr="swmm_full_out_file",
            raw_binary_name="full.out",
            resource_reader=_swmm_family.resource_evidence,
        )

    def provision(self, system) -> None:
        """Obtain a runnable standalone-SWMM build for ``system`` (DR-6's compile lifecycle).

        Compiles and verifies when this invocation was asked to produce the build
        (``system.requested_builds``), and asserts the tier otherwise; the two-halves rule and
        its D84 ground are ``adapters.triton.provision``'s.
        """
        requested = getattr(system, "requested_builds", frozenset())
        if KEY in requested:
            system.compile_SWMM(
                recompile_if_already_done_successfully=getattr(system, "recompile_if_already_done", False),
                verbose=True,
            )
            if not system.compilation_swmm_successful:
                raise ValueError("SWMM compilation failed")
            return
        if not system.compilation_swmm_successful:
            raise ValueError("SWMM has not been compiled")

    def build_inputs(self, scenario) -> None:
        """Write the standalone SWMM model for ``scenario`` (DR-6).

        The flow-unit refusal is part of writing this input, not a separate check: a full
        model in the wrong unit runs to completion and yields a comparison nobody can use, so
        the write and its unit are one act. The writer lives on the scenario, like the two
        TRITON cfg writers, because every line reads its object graph; the act owns the fact
        that a standalone-SWMM scenario has exactly this one input.
        """
        scenario._write_standalone_swmm_model()

    def host_executable(self, run) -> Path | None:
        """The standalone SWMM binary this run launches, before any container closure."""
        return getattr(run._scenario.scen_paths, "sim_swmm_executable", None)

    def output_dir(self, run) -> Path | None:
        """This adapter's per-scenario output directory: ``{sim_folder}/out_swmm``."""
        scen_paths = run._scenario.scen_paths
        name = self.declare().output_dir
        if hasattr(scen_paths, name):
            return getattr(scen_paths, name)
        return scen_paths.sim_folder / name

    def container_output_dir(self, run) -> Path | None:
        """Nothing is bound for SWMM: its executable writes the .rpt and .out it is handed."""
        return None

    def hotstart_cfg_dir(self, run) -> Path | None:
        """SWMM writes no checkpoint, so it has no hotstart cfg directory."""
        return None

    def complete_hotstart_cfgs(self, run) -> list[tuple[int, Path]]:
        """SWMM writes no checkpoint, so nothing is complete."""
        return []

    def retrieve_hotstart_cfg(self, run) -> Path | None:
        """SWMM always starts clean: it has no checkpoint to resume from."""
        return None

    def prune_hotstart_cfgs_above_step(self, run, *, target_step: int) -> int:
        """SWMM has no checkpoint to prune."""
        return 0

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """Return the launch stages for one standalone SWMM run.

        SWMM takes an ``.inp`` and writes an ``.rpt`` and a binary ``.out`` -- there is no cfg,
        so its three paths are the launch arguments. ``pickup_where_leftoff`` and ``debug``
        reach nothing here: the standalone model has no checkpoint and writes no cfg line.
        """
        from hhemt.run_simulation import container_executable

        scen_paths = run._scenario.scen_paths
        if executable is None:
            executable = container_executable(
                run,
                getattr(scen_paths, "sim_swmm_executable", None),
                in_sif_key=self.declare().key,
                in_sif_default=self.declare().in_sif_executable,
                output_dir=self.container_output_dir(run),
            )
        arguments = (
            str(scen_paths.swmm_full_inp),
            str(scen_paths.swmm_full_rpt_file),
            str(scen_paths.swmm_full_out_file),
        )
        stage = base.LaunchStage(
            name="solve",
            executable=executable,
            arguments=arguments,
            environment={},
            sim_start_reporting_tstep=0,
            gpu_guard_record_key=None,
        )
        return (stage,)

    def judge_completion(self, run, stage: int):
        """Read this run's files and report whether the standalone SWMM run completed."""
        key = self.declare().key
        if getattr(run._scenario, "_removed", False):
            from hhemt.scenario_records import recorded_run_completed

            recorded = bool(recorded_run_completed(run._analysis, run._scenario.event_id, key))
            return base.CompletionVerdict.COMPLETE if recorded else base.CompletionVerdict.INCOMPLETE

        terminal = base.CompletionVerdict.COMPLETE if run._coupled_swmm_report_finalized(key) else None
        try:
            completed = run._scenario.get_log(key).simulation_completed.get()
            if completed:
                return terminal or base.CompletionVerdict.INCOMPLETE
        except (AttributeError, FileNotFoundError):
            pass  # log not yet written — fall through to raw-file check

        log_file = run._analysis_level_model_logfile(key)
        if not log_file.exists():
            return base.CompletionVerdict.INCOMPLETE
        from hhemt.run_simulation import SWMM_COMPLETION_MARKER, SWMM_ERROR_MARKER, _warn_if_swmm_producer_drifted

        log_content = log_file.read_text(errors="replace")
        # `... EPA SWMM completed in %.2f seconds.` is printed UNCONDITIONALLY by EPA SWMM's
        # main.c:91 AFTER swmm_run returns -- it marks the BINARY reaching the end of main(),
        # not the ANALYSIS succeeding. main.c:92 then appends ` There are errors.` on the SAME
        # LINE when swmm_getError() > 0, so matching only the first clause would mark a run
        # that aborted in under a second with fatal ERROR 361s as COMPLETE. WARNINGS are NOT
        # failures (main.c:93 is a separate branch), so only the errors clause disqualifies.
        #
        # Every line number in the comment above is a claim about THIRD-PARTY source, selected
        # by `SWMM_tag_key`. `_warn_if_swmm_producer_drifted` reads the source tree the image
        # retains and warns when a literal has moved, so the silent failure -- every standalone
        # SWMM run reading INCOMPLETE -- acquires a named cause. It deliberately does NOT
        # change the verdict: a drifted marker is upstream's to fix, and refusing here would
        # fail runs whose log an operator can still read.
        _warn_if_swmm_producer_drifted()
        success = SWMM_COMPLETION_MARKER in log_content and SWMM_ERROR_MARKER not in log_content
        return terminal if (success and terminal) else base.CompletionVerdict.INCOMPLETE

    def consolidate(self, scenario) -> None:
        """Write this scenario's summary datasets in this adapter's tree family (DR-7).

        The standalone model writes node, link and system summaries; the per-scenario
        reader finds which stores that means from this adapter's ``_swmm_family``
        declaration, so the act passes only its own key.
        """
        from hhemt.process_simulation import TRITONSWMM_sim_post_processing

        TRITONSWMM_sim_post_processing(scenario.run, model_log=scenario.get_log(KEY)).write_summary_outputs(
            which=WHICH,
            model_type=KEY,
            verbose=True,
        )


def scenario_paths(
    *, sim_folder: Path, processed_output_folder: Path, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """DR-6's per-scenario paths for ``swmm``, spelled and gated as before the split.

    ``enabled`` is the shared switch read (``registry.model_switched_on``); a switched-off
    model's fields are ``None``, as the base's ``if cfg_sys.toggle_swmm_model else None``
    wrote -- including ``sim_swmm_executable``, whose ``system.swmm_executable`` probe reads
    the filesystem and is therefore evaluated only when SWMM is on.
    """
    if not enabled:
        return registry.AdapterScenarioPaths(
            fields={
                "swmm_full_rpt_file": None,
                "swmm_full_out_file": None,
                "sim_swmm_executable": None,
                "output_swmm_only_link_time_series": None,
                "output_swmm_only_link_summary": None,
                "output_swmm_only_node_time_series": None,
                "output_swmm_only_node_summary": None,
                "output_swmm_only_system_time_series": None,
            }
        )
    out_swmm = sim_folder / "out_swmm"
    return registry.AdapterScenarioPaths(
        fields={
            # The standalone model's report and binary output, under its own output dir.
            "swmm_full_rpt_file": out_swmm / "full.rpt",
            "swmm_full_out_file": out_swmm / "full.out",
            "sim_swmm_executable": system.swmm_executable,
            "output_swmm_only_link_time_series": processed_output_folder / f"SWMM_only_link_tseries.{out_type}",
            "output_swmm_only_link_summary": processed_output_folder / f"SWMM_only_link_summary.{out_type}",
            "output_swmm_only_node_time_series": processed_output_folder / f"SWMM_only_node_tseries.{out_type}",
            "output_swmm_only_node_summary": processed_output_folder / f"SWMM_only_node_summary.{out_type}",
            "output_swmm_only_system_time_series": processed_output_folder / f"SWMM_only_system_tseries.{out_type}",
        },
        directories=(out_swmm,),
    )


registry.register(SWMMAdapter())

#: What this adapter reads and writes in a scenario, declared here beside the key (DR-3).
_swmm_family.register(
    _swmm_family.SwmmFamily(
        key=KEY,
        capacity_name="capacity",
        report_required=False,
        cms_only=False,
        runoff_continuity=True,
        include_runoff_quality=True,
        output_note="SWMM-only",
        summary_note="SWMM-only",
        inp_attr="swmm_full_inp",
        rpt_attr="swmm_full_rpt_file",
        binary_attr="swmm_full_out_file",
        node_series_attr="output_swmm_only_node_time_series",
        link_series_attr="output_swmm_only_link_time_series",
        system_series_attr="output_swmm_only_system_time_series",
        node_summary_attr="output_swmm_only_node_summary",
        link_summary_attr="output_swmm_only_link_summary",
        node_mode="swmm_only_node",
        link_mode="swmm_only_link",
        series_attrs=(
            "output_swmm_only_node_time_series",
            "output_swmm_only_link_time_series",
            # The system series store has no summary store of its own: its reductions are the `system_*` variables
            # of the node summary, so this model holds three series stores against two summary stores.
            "output_swmm_only_system_time_series",
        ),
        summary_stems=("SWMM_only_node_summary", "SWMM_only_link_summary"),
    )
)
