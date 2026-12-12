"""The `triton` adapter: TRITON alone, on the prepared surface.

ADR-2 puts every solver-specific act behind this class; ADR-3 registers it under one key,
``triton``, so no persisted name changes. DR-4's values are declared here and nowhere else:

- it is the standalone surface model, so it accepts the 2D surface products and not the
  SWMM network (it is therefore not a coupled adapter);
- it reads no SWMM role, so it translates no SWMM section;
- it writes one consolidated group, the peak flood depth arm of its own tree family;
- it accepts every parallel form the toolkit launches (serial, OpenMP, MPI, GPU), and
  writes nothing outside the analysis tree.

DR-5's launch cut puts the two TRITON launch stages here and in ``tritonswmm``. Those
two adapters share the checkpoint pick and the verdict skeleton, so the TRITON family's
shared launch helpers live in this module -- the family's first -- and ``tritonswmm``
imports them at its call sites. The SWMM family imports nothing from here: its launch form,
its terminal artifact and its completion marker are its own.

DR-6's per-scenario paths are declared by ``scenario_paths`` below, spelled exactly as
``scenario.py`` spelled them before the split. The declaration is a sibling of ``declare``
rather than a seventh act: ADR-2 fixes the interface at six acts, and a path is data the
adapter owns rather than work it does.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from hhemt.adapters import _triton_family, base, registry
from hhemt.adapters.license import TRITON_LICENSE, LicenseDeclaration
from hhemt.utils import read_text_file_as_list_of_strings

KEY = "triton"
LABEL = "TRITON"
#: The outputs this adapter consolidates, in the per-scenario reader's ``which`` vocabulary:
#: it reads only a TRITON model, so only the TRITON arm is processed.
WHICH = "TRITON"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this adapter's build.
#: Declared here, beside the key it names, so no core module spells a solver's name (DR-3):
#: ``setup_workflow`` generates one argument per adapter from this attribute. A generated
#: Snakefile emits none of them -- the setup rule asserts the tier instead (D84).
COMPILE_FLAG = "--compile-triton-only"

logger = logging.getLogger(__name__)


def complete_hotstart_cfgs(
    run, output_dir: Path | None, *, ignored_line_prefixes: tuple[str, ...] = ()
) -> list[tuple[int, Path]]:
    """Every COMPLETE ``config_NNNN.cfg`` checkpoint under ``output_dir``, oldest first.

    "Complete" is the modal-line-count rule the resume picker has always used: a cfg the
    solver was killed while writing is shorter than its siblings. ``ignored_line_prefixes``
    names the toolkit-written lines the caller's solver copies into later cfgs (the coupled
    adapter's failed-replay opt-in), which are not counted: counting them would make cfgs
    from before and after an opt-in resume differ in length and the modal rule would drop
    one group as "incomplete". Returns ``[]`` where the picker returns ``None``.
    """
    from hhemt.run_simulation import return_the_reporting_step_from_a_cfg

    if output_dir is None:
        return []

    cfg_dir = output_dir / "cfg"
    if not cfg_dir.exists():
        return []

    cfgs = list(cfg_dir.glob("*.cfg"))
    if len(cfgs) == 0:
        return []

    # Find latest complete CFG checkpoint
    dic_cfgs = {"step": [], "f_cfg": []}
    for f_cfg in cfgs:
        step = return_the_reporting_step_from_a_cfg(f_cfg)
        dic_cfgs["step"].append(step)
        dic_cfgs["f_cfg"].append(f_cfg)

    df_cfgs = pd.DataFrame(dic_cfgs).set_index("step").sort_index()
    df_cfgs["file_line_length"] = -1
    for step, cfg in df_cfgs.iloc[::-1].iterrows():
        file_as_list = read_text_file_as_list_of_strings(cfg["f_cfg"])
        df_cfgs.loc[step, "file_line_length"] = len(
            [line for line in file_as_list if not line.strip().startswith(ignored_line_prefixes)]
        )

    typical_length = df_cfgs["file_line_length"][df_cfgs["file_line_length"] > 0].mode().iloc[0]
    latest_complete = df_cfgs[df_cfgs["file_line_length"] == typical_length]
    return [(int(step), Path(row["f_cfg"])) for step, row in latest_complete.iterrows()]


def retrieve_hotstart_cfg(
    run,
    output_dir: Path | None,
    *,
    exchange_replay_aware: bool,
    ignored_line_prefixes: tuple[str, ...] = (),
) -> Path | None:
    """The newest complete checkpoint cfg a resume should launch at, or ``None``.

    Returns None if no hotstart files found (simulation never started or CFGs cleared), and
    for a coupled run also when its exchange-replay side-file covers no checkpoint (the next
    launch then starts clean).

    For the coupled adapter (``exchange_replay_aware``) the picker reads the exchange-replay
    side-file's coverage (``exchange_replay_coverage_s``) and walks the complete checkpoints
    newest first, returning the first the solver would accept: the first whose
    ``sim_start_time`` ``t`` satisfies ``t <= coverage + 1e-6``. That tolerance is the
    solver's own ``EPS`` in ``swmm_triton.h``; its acceptance rule is the negation of the
    refusal ``cum < up_to_time - EPS``, so the tolerance is copied and not chosen. A cfg
    whose ``sim_start_time`` cannot be read is not provably uncovered and is accepted, as
    the refusal fallback does. Where coverage is unknown (``None``: no side-file, or one in
    a layout this toolkit does not read, or more than one side-file) and for the standalone
    adapter the newest complete cfg is returned, whatever a side-file holds.
    """
    from hhemt.run_simulation import _EXCHANGE_REPLAY_EPS_S, _checkpoint_time_s, exchange_replay_coverage_s

    complete = complete_hotstart_cfgs(run, output_dir, ignored_line_prefixes=ignored_line_prefixes)
    if not complete:
        return None
    if not exchange_replay_aware:
        return complete[-1][1]
    side_files = sorted(output_dir.glob("**/swmm/*_exchange_replay.bin")) if output_dir is not None else []
    coverage_s = exchange_replay_coverage_s(side_files[0]) if len(side_files) == 1 else None
    if coverage_s is None:
        return complete[-1][1]
    for _, cfg in reversed(complete):
        t = _checkpoint_time_s(cfg)
        if t is None or t <= coverage_s + _EXCHANGE_REPLAY_EPS_S:
            return cfg
    return None


def prune_hotstart_cfgs_above_step(adapter, run, *, target_step: int) -> int:
    """Delete every ``config_NNNN.cfg`` whose reporting step EXCEEDS ``target_step``.

    Purpose: a deterministic same-timestep interruption. The multi-resume harness kills on a
    POLL (``wait_with_deterministic_checkpoint_kill``, 2 s), so a fast config (rank-8
    OpenMP/Hybrid, GPU: sub-2 s reporting periods) writes several more checkpoints between the
    threshold being met and the SIGTERM landing. The picker returns the HIGHEST complete step,
    so that overshoot became the realized resume boundary and it VARIED PER CONFIG. The b4b
    hotstart-resume experiment is only valid if every config resumes at the SAME reporting
    step, so this prune runs BEFORE the picker and removes the overshoot.

    MUST be called before the launch stages are composed (which invokes the picker
    internally). Calling it after is a silent no-fix: the cfg is already chosen and the launch
    command already built, so the sim still resumes from the overshoot while the log reads
    correct.

    Numbering contract (measured, not assumed): TRITON writes ``config_N.cfg`` 1-based,
    contiguous, unpadded, so ``len(cfgs) == max(step)`` identically -- which is why deleting
    only the TOP preserves the count-based arming predicate in
    ``wait_with_deterministic_checkpoint_kill`` EXACTLY. Do NOT extend this to delete interior
    files: that would break the count/step identity the watcher relies on.

    Size-mutating, so the whole prune routes through ``du_sentinels.delete_and_account`` in ONE
    accounting call -- NOT ``# EXEMPT-DU``: these cfgs live inside the scenario scope and ARE
    DU-counted.

    Returns the number of cfg files removed (0 when nothing was above ``target_step``).
    """
    from hhemt.du_sentinels import delete_and_account
    from hhemt.run_simulation import return_the_reporting_step_from_a_cfg

    cfg_dir = adapter.hotstart_cfg_dir(run)
    if cfg_dir is None or not cfg_dir.exists():
        return 0
    scenario_dir = run._scenario.scen_paths.sim_folder
    to_remove: list[Path] = []
    for f_cfg in sorted(cfg_dir.glob("*.cfg")):
        try:
            step = return_the_reporting_step_from_a_cfg(f_cfg)
        except (ValueError, IndexError):
            continue  # unparseable name: leave it alone rather than guess
        if step <= target_step:
            continue
        to_remove.append(f_cfg)
    # ONE accounting call for the whole prune; the prior form restamped
    # the analysis scope once PER cfg file inside this loop.
    delete_and_account(to_remove, scope_dir=scenario_dir, scope="scenario")
    return len(to_remove)


def judge_completion_verdict(run, key: str, *, marker_succeeded, terminal, after_fallback=None):
    """The completion verdict both TRITON adapters share, from this run's own records.

    Authoritative source: the per-model ``TRITONSWMM_model_log`` ``simulation_completed``
    field. ONLY a POSITIVE (True) record is authoritative: a False/None record means "not
    known to be complete" and falls through to the raw log-marker scan, which is what
    preserves first-run correctness when the log exists but the field has not been written.
    The runner writes this field with the value this verdict returned, so a bare truthiness
    read would latch False forever (empirically: a completed, rpt-finalized coupled resume
    recorded False and burned every retry).

    ``marker_succeeded(text)`` is the per-solver raw-log rule; ``terminal(run)`` is the
    per-solver artifact gate; ``after_fallback(run, log_file)`` is the optional divergence
    diagnostic the coupled adapter emits on the fallback path only.
    """
    if getattr(run._scenario, "_removed", False):
        from hhemt.scenario_records import recorded_run_completed

        recorded = bool(recorded_run_completed(run._analysis, run._scenario.event_id, key))
        return base.CompletionVerdict.COMPLETE if recorded else base.CompletionVerdict.INCOMPLETE

    try:
        completed = run._scenario.get_log(key).simulation_completed.get()
        if completed:
            return base.CompletionVerdict.COMPLETE if terminal(run) else base.CompletionVerdict.INCOMPLETE
    except (AttributeError, FileNotFoundError):
        pass  # log not yet written — fall through to raw-file check

    log_file = run._analysis_level_model_logfile(key)
    if not log_file.exists():
        return base.CompletionVerdict.INCOMPLETE
    success = bool(marker_succeeded(log_file.read_text(errors="replace")))
    if success and after_fallback is not None:
        after_fallback(run)
    return base.CompletionVerdict.COMPLETE if success and terminal(run) else base.CompletionVerdict.INCOMPLETE


class TritonAdapter:
    """The seam's adapter for TRITON run on its own."""

    #: Whether this solver's resume reads the coupled SWMM exchange-replay side-file. This is
    #: internal to the adapter's own pick, not a read the core makes, so it stays a class fact.
    EXCHANGE_REPLAY_AWARE = False

    #: The ``ScenarioPaths`` fields ``compose_launch`` and ``host_executable`` read, so a sibling adapter that
    #: runs the same TRITON-only binary on its own cfg subclasses this adapter and sets them (G5 Q2).
    CFG_FIELD = "triton_cfg"
    EXECUTABLE_FIELD = "sim_triton_executable"

    def declare(self) -> base.Descriptor:
        """DR-4's values for ``triton``."""
        return base.Descriptor(
            key=KEY,
            label=LABEL,
            license_declaration=LicenseDeclaration((TRITON_LICENSE,)),
            # TRITON's no_data_value_ is commented "not working now" (dem_utils.h:153, triton-custom 5557064).
            realizes_masked_cells=False,
            footprint_treatments=_triton_family.FOOTPRINT_TREATMENTS,
            prebuilt_contents=_triton_family.PREBUILT_CONTENTS,
            # TRITON reads an initial water depth through its h_infile cfg key and its discharge rasters (DR-10).
            initial_water_sources=frozenset({"seed_from_open_water", "supplied_raster"}),
            reads_initial_discharge=True,
            # Under ``swmm_hydrographs`` TRITON reads the hydrology hydrographs; under ``rain_on_grid``, its rain zones.
            runoff_sources={"swmm_hydrographs": "hydrology", "rain_on_grid": "rain_on_grid"},
            # TRITON applies no infiltration or interception: its rain-on-grid input is gross rainfall (DR-7).
            applies_rainfall_losses=False,
            launch_capabilities=base.LaunchCapabilities(
                frozenset(
                    {
                        base.ParallelForm.SERIAL,
                        base.ParallelForm.OPENMP,
                        base.ParallelForm.MPI,
                        base.ParallelForm.GPU,
                    }
                )
            ),
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SURFACE_PRODUCTS}),
            # It runs no SWMM model, so it translates no SWMM section.
            translated_swmm_sections={},
            consolidated_groups={"peak_flood_depth": "/triton_only/surface/summary"},
            output_dir="out_triton",
            hotstart_cfg_dir="cfg",
            in_sif_executable="triton_only.exe",
            writes_checkpoints=True,
            compile_refusal="TRITON-only has not been compiled",
            performance_summary_path="output_triton_only_performance_summary",
            performance_summary_reader="TRITON_only_performance_summary",
            performance_summary_mode="triton_only_performance",
            compilation_success_attr="compilation_triton_only_successful",
            compilation_label="TRITON-only",
            gpu_compile_path_attr="TRITON_build_dir_gpu",
            software_source="triton",
            resource_reader=_triton_family.resource_evidence,
            defect_triggers=frozenset({"resumed_any", "always"}),
            resume_schedule_evidence="count",
        )

    def provision(self, system) -> None:
        """Obtain a runnable TRITON-only build for ``system`` (DR-6's compile lifecycle).

        Two halves, and the caller's intent picks one. When this invocation was asked to
        PRODUCE the build (``system.requested_builds``, which only ``setup_workflow`` sets,
        from its compile flags), the act compiles and verifies the result. Otherwise it
        asserts the tier -- which is what a generated setup rule wants, because a rule that
        built would race another node's build into one tree (D84), and what the analysis's
        per-run gate wants, because it only asks whether the binary is there.

        The intent is read through ``getattr`` because the act also runs against the test
        stand-ins that carry only the compile surface.
        """
        requested = getattr(system, "requested_builds", frozenset())
        if self.declare().key in requested:
            system.compile_TRITON_only(
                recompile_if_already_done_successfully=getattr(system, "recompile_if_already_done", False),
                verbose=True,
            )
            if not system.compilation_triton_only_cpu_successful:
                raise ValueError("TRITON-only CPU compilation failed")
            if system.gpu_compilation_backend and not system.compilation_triton_only_gpu_successful:
                raise ValueError("TRITON-only GPU compilation failed")
            return
        if not system.compilation_triton_only_successful:
            raise ValueError("TRITON-only has not been compiled")

    def build_inputs(self, scenario) -> None:
        """Write the TRITON-only cfg for ``scenario`` (DR-6), and copy a prebuilt surface when one is named (DR-15).

        What this act decides is that a TRITON-only scenario has exactly one solver input --
        the cfg -- and where it lands; the writer itself stays on the scenario, because every
        field it renders is the scenario's own object graph (its paths, the processed DEM and
        Manning's raster, the hydrographs, the external-boundary list), and the runner hands
        the act that object. When the analysis names a prebuilt model directory covering the surface products,
        its DEM and Manning's files are copied into the scenario and the cfg is pointed at the copies.
        """
        scenario._generate_TRITON_cfg()
        _triton_family.stage_prebuilt_surface(scenario, KEY)

    def host_executable(self, run) -> Path | None:
        """The TRITON-only binary this run launches, before any container closure."""
        return getattr(run._scenario.scen_paths, self.EXECUTABLE_FIELD, None)

    def output_dir(self, run) -> Path | None:
        """This adapter's per-scenario output directory, from the descriptor's name."""
        scen_paths = run._scenario.scen_paths
        name = self.declare().output_dir
        if hasattr(scen_paths, name):
            return getattr(scen_paths, name)
        return scen_paths.sim_folder / name

    def container_output_dir(self, run) -> Path | None:
        """The host output directory the container closure binds: this adapter's own."""
        return self.output_dir(run)

    def hotstart_cfg_dir(self, run) -> Path | None:
        """Directory of the ``config_NNNN.cfg`` checkpoints this solver writes, or None."""
        subdirectory = self.declare().hotstart_cfg_dir
        output_dir = self.output_dir(run)
        if not subdirectory or output_dir is None:
            return None
        return output_dir / subdirectory

    def complete_hotstart_cfgs(self, run) -> list[tuple[int, Path]]:
        """Every complete checkpoint cfg of this run, ``(reporting_step, path)``, oldest first."""
        return complete_hotstart_cfgs(run, self.output_dir(run))

    def retrieve_hotstart_cfg(self, run) -> Path | None:
        """The newest complete checkpoint cfg a resume should launch at, or ``None``."""
        return retrieve_hotstart_cfg(run, self.output_dir(run), exchange_replay_aware=self.EXCHANGE_REPLAY_AWARE)

    def prune_hotstart_cfgs_above_step(self, run, *, target_step: int) -> int:
        """Delete every ``config_NNNN.cfg`` above ``target_step``; the rule is in the helper."""
        return prune_hotstart_cfgs_above_step(self, run, target_step=target_step)

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """Return the launch stages for one TRITON-only run.

        DR-5's split: this act owns the executable and cfg choice, the forced-rerun
        checkpoint pruning, the checkpoint pick, ``triton_launch_env`` and the container
        closure of the executable; the core owns the srun predicate, the OpenMP/MPI/GPU
        environment, the allocation guards, the launch forms, the module loads and the one
        library-path block. ``debug`` reaches no cfg line here -- the snapshot-retention line
        is the coupled adapter's.
        """
        # Function-local imports keep this module's import graph free of the core: the
        # registry imports this module at first use, so a module-level core import would
        # close a cycle through ``run_simulation -> adapters.registry``.
        from hhemt.run_simulation import (
            container_executable,
            record_hotstart_resume,
            return_the_reporting_step_from_a_cfg,
            triton_launch_env,
        )

        key = self.declare().key
        cfg = getattr(run._scenario.scen_paths, self.CFG_FIELD, None)
        sim_start_reporting_tstep = 0
        # THE CONTAINER CLOSURE RUNS FIRST, exactly where the base computed it: before the
        # forced-rerun prune, before the resume pick and before this adapter writes any cfg
        # line. `container_executable` is the only step that can REFUSE a launch (a wheel
        # install has no commit to derive the SIF identity from), and a refusal must leave
        # the checkpoint tree and the resume count untouched.
        if executable is None:
            executable = container_executable(
                run,
                getattr(run._scenario.scen_paths, self.EXECUTABLE_FIELD, None),
                in_sif_key=key,
                in_sif_default=self.declare().in_sif_executable,
                output_dir=self.output_dir(run),
            )

        # Consult the POSITIVE force marker before the resume pick: a forced run that merely
        # bypassed the completion gate would fall into the hotstart branch and RESUME from
        # the latest surviving checkpoint -- above the damage. The marker is consumed by the
        # runner right after Popen returns, not here.
        force_pending = run._scenario.get_log(key).force_rerun_pending.get() is True
        if force_pending:
            n_pruned = self.prune_hotstart_cfgs_above_step(run, target_step=0)
            if verbose:
                print(
                    f"force_rerun_pending set for {key}: bypassing the completion gate; "
                    f"pruned {n_pruned} hotstart checkpoint(s) so the solver starts at step 0",
                    flush=True,
                )

        if pickup_where_leftoff:
            hotstart_cfg = self.retrieve_hotstart_cfg(run)
            if hotstart_cfg is not None:
                cfg = hotstart_cfg
                sim_start_reporting_tstep = return_the_reporting_step_from_a_cfg(hotstart_cfg)
                record_hotstart_resume(run, key, hotstart_cfg, sim_start_reporting_tstep, verbose=verbose)

        analysis = run._analysis
        triton_env, launch_settings = triton_launch_env(
            analysis.cfg_analysis,
            analysis.cfg_hpc_system,
            analysis.cfg_analysis.run_mode,
            cray=bool(_cray_abi_module(analysis)),
        )
        run._scenario.get_log(key).triton_launch_settings.set({"cfg": launch_settings, "env": dict(triton_env)})

        arguments = () if cfg is None else (str(cfg),)
        stage = base.LaunchStage(
            name="solve",
            executable=executable,
            arguments=arguments,
            # Rendered to strings here because the launch stage validates its values and
            # the core exports each one through an f-string anyway, so the bytes are unchanged.
            environment={name: str(value) for name, value in triton_env.items()},
            sim_start_reporting_tstep=sim_start_reporting_tstep,
            gpu_guard_record_key=key,
        )
        return (stage,)

    def judge_completion(self, run, stage: int):
        """Read this run's files and report whether the TRITON-only run completed."""
        key = self.declare().key
        return judge_completion_verdict(
            run,
            key,
            marker_succeeded=lambda text: "Simulation ends" in text,
            terminal=lambda r: r._coupled_swmm_report_finalized(key),
        )

    def consolidate(self, scenario) -> None:
        """Write this scenario's summary datasets in this adapter's tree family (DR-7).

        The two levels DR-7 names: this act writes ONE scenario's summaries, in the family
        the descriptor pins (``triton_only``), and the core joins scenarios by reading that
        family from the registry. The per-scenario readers it drives are family-neutral now
        -- what this adapter reads, writes and stamps is its declaration in
        ``_triton_family`` -- so the act itself passes only what is this adapter's.
        """
        from hhemt.process_simulation import TRITONSWMM_sim_post_processing

        key = self.declare().key
        TRITONSWMM_sim_post_processing(scenario.run, model_log=scenario.get_log(key)).write_summary_outputs(
            which=WHICH,
            model_type=key,
            verbose=True,
        )


def _cray_abi_module(analysis):
    """The container spec's Cray-MPICH ABI module for this analysis, or ``None``.

    ``triton_launch_env`` only needs to know whether one is configured: the host Cray-MPICH
    ABI bind is what its ``cray`` argument turns on.
    """
    from hhemt.config.hpc_system import resolve_container_spec

    cspec = resolve_container_spec(analysis.cfg_hpc_system)
    return None if cspec is None else cspec.cray_mpich_abi_module


def scenario_paths(
    *, sim_folder: Path, processed_output_folder: Path, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """DR-6's per-scenario paths for ``triton``, spelled and gated as before the split.

    ``enabled`` is the shared switch read (``registry.model_switched_on``, overridable by the
    analysis's adapter list from chunk 3b.1). A switched-off model's fields are ``None``,
    which is exactly what the base's ``if cfg_sys.toggle_triton_model else None`` wrote.
    """
    if not enabled:
        return registry.AdapterScenarioPaths(
            fields={
                "out_triton": None,
                "triton_cfg": None,
                "sim_triton_executable": None,
                "output_triton_only_performance_timeseries": None,
                "output_triton_only_performance_summary": None,
                "output_triton_only_timeseries": None,
                "output_triton_only_summary": None,
            }
        )
    out_triton = sim_folder / "out_triton"
    return registry.AdapterScenarioPaths(
        fields={
            "out_triton": out_triton,
            "triton_cfg": sim_folder / "TRITON.cfg",
            "sim_triton_executable": sim_folder / "build_triton" / "triton.exe",
            "output_triton_only_performance_timeseries": processed_output_folder
            / f"TRITON_only_perf_tseries.{out_type}",
            "output_triton_only_performance_summary": processed_output_folder / f"TRITON_only_perf_summary.{out_type}",
            "output_triton_only_timeseries": processed_output_folder / f"TRITON_only_tseries.{out_type}",
            "output_triton_only_summary": processed_output_folder / f"TRITON_only_summary.{out_type}",
        },
        directories=(out_triton,),
    )


registry.register(TritonAdapter())

#: What this adapter reads and writes in a scenario, declared here beside the key (DR-3).
#: The per-scenario reader and the summary writer look these up through
#: ``_triton_family.family_for``, so neither compares a key with a literal.
_triton_family.register(
    _triton_family.TritonFamily(
        key=KEY,
        raw_out_dir_attr="out_triton",
        series_attr="output_triton_only_timeseries",
        summary_attr="output_triton_only_summary",
        summary_path_name="output_triton_only_summary",
        performance_attr="output_triton_only_performance_timeseries",
        mode="triton_only",
        export_method="_export_TRITON_only_outputs",
        performance_method="_export_TRITON_only_performance_tseries",
        performance_summary_method="_export_TRITON_only_performance_summary",
        summary_note="TRITON-only",
        series_attrs=("output_triton_only_timeseries", "output_triton_only_performance_timeseries"),
        performance_summary_attr="output_triton_only_performance_summary",
        summary_stems=("TRITON_only_summary", "TRITON_only_perf_summary"),
    )
)
