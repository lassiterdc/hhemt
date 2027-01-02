"""The `tritonswmm` adapter: TRITON coupled to the SWMM drainage network.

ADR-2 puts every solver-specific act behind this class; ADR-3 registers it under the key
``tritonswmm``, unchanged, so every persisted name survives. DR-4's values:

- it accepts BOTH the SWMM network and the 2D surface products, which is exactly what makes
  it a coupled adapter (``Descriptor.is_coupled``), and the only one of the three;
- it reads the SWMM hydraulics role (``hydraulics.inp``), so it declares every section that
  role model carries -- the translatability preflight refuses an adapter that under-declares
  a section its role needs (DR-8);
- it writes two consolidated groups, its depth arm and its link arm, under the pinned
  ``tritonswmm`` tree family;
- it accepts every parallel form the toolkit launches, and writes nothing outside the
  analysis tree.

DR-5's launch cut gives this module the coupled launch stage and the two snapshot cfg
lines it writes: the clean-start retention line and the failed-write replay opt-in. Both
spellings are CROSS-REPOSITORY CONTRACTS with the solver's ``argsd`` reads, so they live with
the launch that writes them rather than at scenario preparation, which is skipped once
complete and would therefore ignore ``--debug`` on every later run.

DR-6's per-scenario paths are declared by ``scenario_paths`` below, spelled exactly as
``scenario.py`` spelled them before the split.
"""

from __future__ import annotations

import logging
from pathlib import Path

from hhemt.adapters import _swmm_family, _triton_family, base, registry
from hhemt.adapters.license import SWMM_LICENSE, TRITON_LICENSE, LicenseDeclaration
from hhemt.swmm_runnable import SECTION_ROLE_TABLE

KEY = "tritonswmm"
LABEL = "TRITON-SWMM"
#: The outputs this adapter consolidates, in the per-scenario reader's ``which`` vocabulary:
#: it reads a TRITON model AND a SWMM model, so both arms are processed.
WHICH = "both"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this adapter's build
#: (see ``adapters.triton.COMPILE_FLAG``).
COMPILE_FLAG = "--compile-triton-swmm"
#: The SWMM role this adapter's solver reads.
SWMM_ROLE = "hydraulics"

logger = logging.getLogger(__name__)

#: The TRITON cfg key that asks a CLEAN START to keep the previous run's snapshot files instead
#: of removing them. The contract with the solver: at a clean start it disposes of every
#: earlier snapshot and its ``.part`` / ``.killed`` markers before the new run writes its first
#: checkpoint -- removing them without this key, renaming each to ``{name}.prev{k}`` and keeping
#: it with ``=1`` -- and it reads the key additively,
#: ``argsd("swmm_snapshot_keep_previous", argmap, "0")``, so an absent line means "remove". A
#: solver build older than that contract does not read the key and keeps today's behaviour.
#:
#: WHY THE DEFAULT REMOVES. The new run writes ``config_N.cfg`` and publishes snapshot N a
#: little later; in that gap an earlier run's snapshot N still sits at the published name, the
#: resume picker reads "published" from the name alone, and the solver loads whatever is there.
#: A run killed in that gap would resume from the EARLIER run's state with no error.
#:
#: SET PER INVOCATION, NOT PER SCENARIO, and that is why it is not appended at scenario
#: preparation like the snapshot-keeping siblings: preparation is skipped once complete, so a
#: value written there would ignore ``--debug`` on every later run. The coupled launch writes
#: it into the base cfg at each clean-start launch, so the base cfg always records whether the
#: last clean start was a debug run.
#:
#: THIS SPELLING IS A CROSS-REPOSITORY CONTRACT, not a local name: the solver's ``argsd`` read
#: must spell it identically, and a misspelled read defaults to "0" -- so ``--debug`` would
#: delete exactly the files it was asked to keep, with no error. Check the solver's read in
#: code-expression form (``argsd("swmm_snapshot_keep_previous"``) whenever the solver pin moves.
SWMM_SNAPSHOT_KEEP_PREVIOUS_KEY = "swmm_snapshot_keep_previous"


#: The TRITON cfg key that lets a coupled resume replay past a FAILED snapshot write instead of
#: stopping there. The solver reads it through `argsd("swmm_snapshot_failed_replay", argmap, "0")`
#: (fork `main`, commit `beb65a4`, "fix(swmm): a failed or refused snapshot save stops the restart;
#: opt-in replay"). The spelling is load-bearing in the solver.
SWMM_SNAPSHOT_FAILED_REPLAY_KEY = "swmm_snapshot_failed_replay"


def set_swmm_snapshot_keep_previous(cfg_path: Path, keep: bool) -> bool:
    """Make ``cfg_path`` carry exactly one ``swmm_snapshot_keep_previous=1`` line iff ``keep``.

    ``keep=True`` leaves one ``=1`` line (adding it if absent, collapsing duplicates or a
    different value); ``keep=False`` removes every line whose key is this one. COMPARE-AND-
    WRITE: the file is rewritten only when its text changes, so a launch whose flag matches the
    file leaves its bytes and modification time untouched. Returns whether it wrote.

    Unlike the append-only preparation siblings this one must also REMOVE, because the base cfg
    is reused across invocations: a debug run followed by a plain run must not inherit the key.
    """
    text = cfg_path.read_text()
    prefix = f"{SWMM_SNAPSHOT_KEEP_PREVIOUS_KEY}="
    kept = [line for line in text.splitlines(keepends=True) if not line.strip().startswith(prefix)]
    new = "".join(kept)
    if keep:
        separator = "" if (new == "" or new.endswith("\n")) else "\n"
        new = f"{new}{separator}{SWMM_SNAPSHOT_KEEP_PREVIOUS_KEY}=1\n"
    if new == text:
        return False
    cfg_path.write_text(new)
    return True


def set_swmm_snapshot_failed_replay(cfg_path: Path, enabled: bool) -> bool:
    """Make ``cfg_path`` carry exactly one ``swmm_snapshot_failed_replay=1`` line iff ``enabled``.

    ``enabled=True`` leaves one ``=1`` line (adding it if absent, collapsing duplicates or a
    different value); ``enabled=False`` removes every line whose key is this one. COMPARE-AND-
    WRITE: the file is rewritten only when its text changes, so a launch whose flag matches the
    file leaves its bytes and modification time untouched. Returns whether it wrote.

    Applied to the cfg each coupled launch passes to the solver -- the base cfg at a clean start,
    the chosen hotstart ``config_K.cfg`` at a resume -- because TRITON writes each hotstart cfg as
    a copy of the cfg it was launched with, so a key added only at preparation would never reach
    a resume of a run prepared without it.
    """
    text = cfg_path.read_text()
    prefix = f"{SWMM_SNAPSHOT_FAILED_REPLAY_KEY}="
    kept = [line for line in text.splitlines(keepends=True) if not line.strip().startswith(prefix)]
    new = "".join(kept)
    if enabled:
        separator = "" if (new == "" or new.endswith("\n")) else "\n"
        new = f"{new}{separator}{SWMM_SNAPSHOT_FAILED_REPLAY_KEY}=1\n"
    if new == text:
        return False
    cfg_path.write_text(new)
    return True


def _sections_the_role_carries(role: str) -> frozenset[str]:
    """Every SWMM section ``role``'s derived model carries: the table does not drop it.

    A cell's first character is its code (K keep, D drop, R rewrite, F filter, C convert),
    so "carried" is "not D". Derived from the one closed section table rather than typed, so
    a section added to SWMM's domain cannot be silently left undeclared.
    """
    return frozenset(name for name, cells in SECTION_ROLE_TABLE.items() if not cells[role].startswith("D"))


def _entry(units: str, long_name: str) -> dict[str, str | None]:
    return {"units": units, "long_name": long_name, "standard_name": None}


#: The variables the ``tritonswmm/coupling_diagnostics/{capture}`` groups carry beyond hhemt's CF tables (DR-8), one
#: block per capture reader of ``hhemt.coupling_diagnostics`` that ``process_simulation.COUPLING_CAPTURES`` names.
#: Their names are the keys those readers decode, which ``tests/test_vocabulary_gate.py`` re-derives from the reader
#: source, so a decoded name missing here, or listed here and decoded by no reader, fails there.
_COUPLING_DIAGNOSTICS_VOCABULARY: dict[str, dict[str, str | None]] = {
    # swmm_step
    "swmm_step_dt": _entry("s", "Length of the coupled SWMM step"),
    "swmm_step_trials": _entry("1", "Dynamic-wave trials the SWMM step used"),
    "swmm_step_nonconverged_nodes": _entry("1", "Non-outfall nodes left non-converged after the last trial"),
    "swmm_step_path3_volume_pos": _entry("m3", "Domain sum of the positive part of the path-3 flooding volume"),
    "swmm_step_path3_volume_neg": _entry("m3", "Domain sum of the negative part of the path-3 flooding volume"),
    "swmm_step_link_volume": _entry("m3", "Domain sum of link volume at the end of the step"),
    "swmm_step_n_substeps": _entry("1", "SWMM routing sub-steps the coupled step took"),
    "swmm_step_n_nonconv_substeps": _entry(
        "1", "Sub-steps of the coupled step that ended with any non-outfall node non-converged"
    ),
    "swmm_step_swmm_clock": _entry("s", "SWMM routing clock at the end of the coupled step"),
    "nonconverged_node_index": _entry("1", "SWMM node index of a node left non-converged, step by step"),
    # edge_flux
    "edge_flux": _entry("m3 s-1", "Mass flux through the domain edge in the step"),
    # domain_balance: one volume per print interval, signed positive into the domain
    "d_storage_m3": _entry("m3", "Change of surface storage over the print interval"),
    "runoff_m3": _entry("m3", "Runoff volume added to the surface over the print interval"),
    "inflow_m3": _entry("m3", "Boundary inflow volume over the print interval"),
    "extbc_m3": _entry("m3", "External boundary condition volume over the print interval"),
    "clamp_m3": _entry("m3", "Volume added by clamping depth over the print interval"),
    "swmm_exchange_m3": _entry("m3", "Volume exchanged with SWMM over the print interval"),
    "outfall_backflow_m3": _entry("m3", "Volume the backflow into driven open-water outfalls added to the surface"),
    "outfall_backflow_deficit_m3": _entry("m3", "Backflow volume the surface could not supply at driven outfalls"),
    "swmm_spill_return_m3": _entry("m3", "Volume the flood head limit returned from the sewer to the surface"),
    "edge_west_m3": _entry("m3", "Volume through the west domain edge over the print interval"),
    "edge_east_m3": _entry("m3", "Volume through the east domain edge over the print interval"),
    "edge_south_m3": _entry("m3", "Volume through the south domain edge over the print interval"),
    "edge_north_m3": _entry("m3", "Volume through the north domain edge over the print interval"),
    "residual_m3": _entry("m3", "Closure residual of the domain volume balance over the print interval"),
    # wet_cells
    "wet_cells_mean": _entry("1", "Mean over the interval's steps of interior wet cells"),
    "wet_cells_at_print": _entry("1", "Interior wet cells at the print instant"),
    # dt_limiter
    "dt_limiter_dt": _entry("s", "Time step the limiting cell set"),
    "dt_limiter_rank": _entry("1", "MPI rank of the step-limiting cell"),
    "dt_limiter_row": _entry("1", "Global grid row of the step-limiting cell"),
    "dt_limiter_col": _entry("1", "Global grid column of the step-limiting cell"),
    "dt_limiter_reason": _entry("1", "Code of the reason the cell limited the step"),
    "dt_limiter_depth": _entry("m", "Water depth in the step-limiting cell"),
    "dt_limiter_celerity": _entry("m s-1", "Wave celerity in the step-limiting cell"),
    # swmm_link_flow
    "link_flow": _entry("m3 s-1", "Link flow at the end of the SWMM step"),
}


class TritonSWMMAdapter:
    """The seam's adapter for TRITON coupled to SWMM."""

    #: Whether this solver's resume reads the coupled SWMM exchange-replay side-file. This is
    #: internal to the adapter's own pick, not a read the core makes, so it stays a class fact.
    EXCHANGE_REPLAY_AWARE = True

    def declare(self) -> base.Descriptor:
        """DR-4's values for ``tritonswmm``."""
        return base.Descriptor(
            key=KEY,
            label=LABEL,
            license_declaration=LicenseDeclaration((TRITON_LICENSE, SWMM_LICENSE)),
            vocabulary_extension={**_swmm_family.REPORT_VOCABULARY, **_COUPLING_DIAGNOSTICS_VOCABULARY},
            # The TRITON surface solver does not honour a nodata cell (dem_utils.h:153, triton-custom 5557064).
            realizes_masked_cells=False,
            footprint_treatments=_triton_family.FOOTPRINT_TREATMENTS,
            network_holds_storage=True,
            # TRITON-SWMM reads an initial water depth through its h_infile cfg key and its discharge rasters (DR-10).
            initial_water_sources=frozenset({"seed_from_open_water", "supplied_raster"}),
            reads_initial_discharge=True,
            runoff_sources={"swmm_hydrographs": "hydrology", "rain_on_grid": "rain_on_grid"},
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
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SWMM_NETWORK, base.ScenarioInput.SURFACE_PRODUCTS}),
            translated_swmm_sections={SWMM_ROLE: _sections_the_role_carries(SWMM_ROLE)},
            consolidated_groups={
                "peak_flood_depth": "/tritonswmm/surface/summary",
                "conduit_flow": "/tritonswmm/swmm_link/summary",
            },
            output_dir="out_tritonswmm",
            hotstart_cfg_dir="cfg",
            in_sif_executable="triton.exe",
            writes_checkpoints=True,
            compile_refusal="TRITON-SWMM has not been compiled",
            performance_summary_path="output_tritonswmm_performance_summary",
            performance_summary_reader="TRITONSWMM_performance_summary",
            performance_summary_mode="tritonswmm_performance",
            compilation_success_attr="compilation_successful",
            compilation_label="TRITON-SWMM",
            gpu_compile_path_attr="compilation_logfile_gpu",
            software_source="triton",
            resource_reader=_triton_family.resource_evidence,
            defect_triggers=frozenset({"resumed_coupled", "resumed_any", "always"}),
            resume_schedule_evidence="coupled_stamp",
            coupling_diagnostics_group="tritonswmm/coupling_diagnostics",
        )

    def provision(self, system) -> None:
        """Obtain a runnable coupled build for ``system`` (DR-6's compile lifecycle).

        Compiles and verifies when this invocation was asked to produce the build
        (``system.requested_builds``), and asserts the tier otherwise; the two-halves rule and
        its D84 ground are ``adapters.triton.provision``'s.
        """
        requested = getattr(system, "requested_builds", frozenset())
        if KEY in requested:
            system.compile_TRITON_SWMM(
                recompile_if_already_done_successfully=getattr(system, "recompile_if_already_done", False),
                verbose=True,
            )
            if len(system.available_backends) == 0:
                raise ValueError("TRITON-SWMM: No backends compiled successfully")
            return
        if not system.compilation_successful:
            raise ValueError("TRITONSWMM has not been compiled")

    def build_inputs(self, scenario) -> None:
        """Write the coupled scenario's solver inputs, each under its own gate (DR-6).

        Two steps, and the base gated them separately: the inflow-node selection (which
        rewrites the hydraulics model and writes ``_status/inflow_node_selection.json``) ran
        only while the coupled model itself was on, and the cfg ran for ANY surface model --
        a TRITON-only system keeps ``TRITONSWMM.cfg`` and its guards. This act therefore
        applies the selection only under its own switch, read through the registry's shared
        enablement, and then writes the cfg unconditionally.

        The cfg's guards read the coupling list the selection writes, and they skip their
        list-dependent refusals on a system that does not say it is coupled -- which is the
        base's own gate inside ``_generate_TRITON_SWMM_cfg``.
        """
        if registry.model_switched_on(KEY, scenario._system):
            scenario._input_generator.update_hydraulics_model_to_have_1_inflow_node_per_DEM_gridcell(verbose=False)
        scenario._generate_TRITON_SWMM_cfg()

    def host_executable(self, run) -> Path | None:
        """The coupled binary this run launches, before any container closure."""
        return getattr(run._scenario.scen_paths, "sim_tritonswmm_executable", None)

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
        from hhemt.adapters.triton import complete_hotstart_cfgs

        return complete_hotstart_cfgs(
            run, self.output_dir(run), ignored_line_prefixes=(SWMM_SNAPSHOT_FAILED_REPLAY_KEY,)
        )

    def retrieve_hotstart_cfg(self, run) -> Path | None:
        """The newest complete checkpoint cfg a resume should launch at, or ``None``."""
        from hhemt.adapters.triton import retrieve_hotstart_cfg

        return retrieve_hotstart_cfg(
            run,
            self.output_dir(run),
            exchange_replay_aware=self.EXCHANGE_REPLAY_AWARE,
            ignored_line_prefixes=(SWMM_SNAPSHOT_FAILED_REPLAY_KEY,),
        )

    def prune_hotstart_cfgs_above_step(self, run, *, target_step: int) -> int:
        """Delete every ``config_NNNN.cfg`` above ``target_step``; see the family's docstring.

        The rule, the numbering contract and the DU accounting are shared with ``triton``.
        """
        from hhemt.adapters.triton import prune_hotstart_cfgs_above_step

        return prune_hotstart_cfgs_above_step(self, run, target_step=target_step)

    def snapshot_path(self, run, checkpoint_id: int) -> Path:
        """The coupled SWMM state snapshot the solver publishes for one checkpoint.

        ``{out_tritonswmm}/swmm/{inp stem}_state_cp{K}.snapshot``, where the stem is the
        hydraulics ``.inp`` filename up to its LAST ``"."`` and ``K`` is the same id as the
        ``config_K.cfg`` written in that checkpoint block, unpadded. This mirrors the solver's
        own naming (``snapshot_path_for`` in ``swmm_triton.h``). Check that naming in
        code-expression form whenever the solver pin moves: a solver-side rename would
        otherwise make every snapshot read as absent here, with no error.
        """
        stem = run._scenario.scen_paths.swmm_hydraulics_inp.name.rsplit(".", 1)[0]
        return run._scenario.scen_paths.out_tritonswmm / "swmm" / f"{stem}_state_cp{checkpoint_id}.snapshot"

    def pick_resume_cfg_past_unusable_snapshot(self, run, newest_cfg: Path, *, verbose: bool = True) -> Path:
        """Choose the hotstart cfg for a COUPLED resume, stepping back past an unusable snapshot.

        THE PROBLEM. A coupled resume from ``config_N.cfg`` needs checkpoint N's SWMM state
        snapshot. If the solver was killed while writing it, N has a ``.part`` or ``.killed``
        marker and no published snapshot, and launching at N makes the solver abort -- every
        retry, forever. An intact snapshot at an earlier checkpoint M is usually on disk, and
        resuming from ``config_M.cfg`` loses only the work since M.

        THE RULE, applied after the newest complete cfg N is known (it deletes nothing):

        - GUARD. The step-back is only sound when the solver writes into the directory this
          method reads snapshots from. Among cfg N's trimmed lines, the FIRST whose text
          before its first ``=`` is exactly ``output_folder`` must have a right-hand side of
          exactly ``out_tritonswmm`` or ``"out_tritonswmm"``. Anything else -- no such line,
          a trailing comment, an absolute path, another name -- prints a warning naming the
          line (or its absence) and returns N. Deliberately a two-form whitelist rather than a
          port of the solver's parser: the solver erases only the ``#`` character of a
          trailing comment, so a natural Python port strips the comment and accepts a value
          the solver does not use.
        - STEP 1. N's snapshot is published: return N.
        - STEP 2. N's snapshot is not published and N has no ``.failed`` marker: let M be the
          newest complete checkpoint below N with a published snapshot, and F the newest
          checkpoint below N with a ``.failed`` marker that is above M (or any, when there is
          no M). If F exists, return F: a failed snapshot write is a stop condition, never a
          fall-back -- stepping past it would carry on beyond a writer that failed, often for a
          cause such as a full disk that recurs at the next write -- and the solver launched at
          F refuses with a clear error. When ``swmm_snapshot_failed_replay`` is True (the launch
          writes it into F's cfg), F is still returned: the solver replays the SWMM exchange
          history at F and continues (reason ``write-failed``), so the message says so. Else if M
          exists, return M and record the step-back. Else return N.
        - STEP 3. Otherwise (``.failed`` at N) return N, for the same reason: the solver
          refuses at N, or, under ``swmm_snapshot_failed_replay=1``, replays there.

        The step-back record ``{unusable_step, marker, reason, used_step}`` is left on
        ``run.stepback_record`` and printed; the runner writes it into the ledger row of the
        exec that resumes. ``marker`` is ``.killed``, ``.part`` or ``absent`` and ``reason`` is
        ``killed-write`` for the first two and ``absent`` for the third.
        """
        from hhemt.run_simulation import failed_write_resume_message, return_the_reporting_step_from_a_cfg

        n_step = return_the_reporting_step_from_a_cfg(newest_cfg)

        output_folder_line = None
        for raw in newest_cfg.read_text().splitlines():
            line = raw.strip()
            if "=" in line and line.split("=", 1)[0] == "output_folder":
                output_folder_line = line
                break
        if output_folder_line is None or output_folder_line.split("=", 1)[1] not in (
            "out_tritonswmm",
            '"out_tritonswmm"',
        ):
            named = output_folder_line if output_folder_line is not None else "(no output_folder line)"
            print(
                f"WARNING: snapshot step-back REFUSED for {newest_cfg.name}: its output_folder line "
                f'{named!r} is not exactly out_tritonswmm or "out_tritonswmm", so the snapshots '
                "this toolkit can see may not be the ones the solver reads. Resuming from "
                f"checkpoint {n_step} unchanged.",
                flush=True,
            )
            return newest_cfg

        s_n = self.snapshot_path(run, n_step)
        if s_n.exists():
            return newest_cfg
        if Path(f"{s_n}.failed").exists():
            return newest_cfg

        complete = self.complete_hotstart_cfgs(run)
        published_below = [
            (step, cfg) for step, cfg in complete if step < n_step and self.snapshot_path(run, step).exists()
        ]
        m = published_below[-1] if published_below else None

        cfg_dir = newest_cfg.parent
        failed_candidates = []
        for f_cfg in cfg_dir.glob("*.cfg"):
            step = return_the_reporting_step_from_a_cfg(f_cfg)
            if (
                step < n_step
                and (m is None or step > m[0])
                and Path(f"{self.snapshot_path(run, step)}.failed").exists()
            ):
                failed_candidates.append((step, f_cfg))
        if failed_candidates:
            f_step, f_cfg = max(failed_candidates)
            if verbose:
                print(
                    failed_write_resume_message(
                        f_step, n_step, bool(run._analysis.cfg_analysis.swmm_snapshot_failed_replay)
                    ),
                    flush=True,
                )
            return f_cfg
        if m is None:
            return newest_cfg

        killed = Path(f"{s_n}.killed").exists()
        part = Path(f"{s_n}.part").exists()
        marker = ".killed" if killed else (".part" if part else "absent")
        reason = "absent" if marker == "absent" else "killed-write"
        run.stepback_record = {"unusable_step": n_step, "marker": marker, "reason": reason, "used_step": m[0]}
        print(
            f"Snapshot step-back: checkpoint {n_step} unusable (marker {marker}, reason {reason}); "
            f"resuming from checkpoint {m[0]}.",
            flush=True,
        )
        return m[1]

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """Return the launch stages for one coupled run.

        DR-5's split: this act owns the executable and cfg choice, the forced-rerun checkpoint
        pruning, the checkpoint pick with the coupled snapshot step-back, the two snapshot cfg
        lines, ``triton_launch_env`` and the container closure of the executable; the core
        owns the srun predicate, the OpenMP/MPI/GPU environment, the allocation guards, the
        launch forms, the module loads and the one library-path block.
        """
        from hhemt.run_simulation import (
            container_executable,
            record_hotstart_resume,
            return_the_reporting_step_from_a_cfg,
            triton_launch_env,
        )

        key = self.declare().key
        base_cfg = run._scenario.scen_paths.triton_swmm_cfg
        cfg = base_cfg
        sim_start_reporting_tstep = 0
        # THE CONTAINER CLOSURE RUNS FIRST, exactly where the base computed it: before the
        # forced-rerun prune, before the resume pick, before the resume count and before either
        # snapshot cfg line. `container_executable` is the only step that can REFUSE a launch (a
        # wheel install has no commit to derive the SIF identity from), and a refusal must leave
        # the checkpoint tree, the cfg files and the log untouched.
        if executable is None:
            executable = container_executable(
                run,
                getattr(run._scenario.scen_paths, "sim_tritonswmm_executable", None),
                in_sif_key=key,
                in_sif_default=self.declare().in_sif_executable,
                output_dir=self.output_dir(run),
            )

        # RESET THE RESUME POINT IN-TOOLKIT. A forced run that merely bypassed the completion
        # gate would fall into the hotstart branch below and RESUME from the latest surviving
        # checkpoint -- above the damage, so the ragged raw group is never rewritten. The picker
        # then returns None so the solver starts at reporting step 0 and writes every timestep.
        # performance/ is deliberately NOT pruned: a completed fresh run rewrites every
        # performance{N}.txt by number, and the top-level performance.txt is a LIVE completion
        # predicate that must never be touched. The marker is CONSUMED by the runner immediately
        # after Popen returns, not here.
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
            # COUPLED SNAPSHOT STEP-BACK. Inside the hotstart branch and after the force branch,
            # never ahead of it: a forced run has pruned every cfg, so there is nothing to step
            # back from, and a step-back sited before the force branch would resume a run the
            # force exists to restart. ``_force_pending`` is tested as well as relied on, so the
            # ordering is not the only thing keeping the two apart.
            if hotstart_cfg is not None and not force_pending:
                hotstart_cfg = self.pick_resume_cfg_past_unusable_snapshot(run, hotstart_cfg, verbose=verbose)
            if hotstart_cfg is not None:
                cfg = hotstart_cfg
                sim_start_reporting_tstep = return_the_reporting_step_from_a_cfg(hotstart_cfg)
                record_hotstart_resume(run, key, hotstart_cfg, sim_start_reporting_tstep, verbose=verbose)

        # CLEAN-START SNAPSHOT RETENTION. A coupled launch still holding the base cfg here is a
        # clean start -- no hotstart cfg was chosen, whether because pickup is off, none exists,
        # or the force branch pruned them -- and the solver's clean start disposes of the
        # previous run's snapshot files according to this one cfg line. Written on EVERY such
        # launch, set or removed, so the line always matches this invocation's flag rather than
        # whichever run wrote it last; compare-and-write, so a matching file is not touched.
        # The isinstance/exists conjunct keeps a scenario stand-in whose paths are not paths
        # (several launch-form tests pass mocks) and a not-yet-generated base cfg out of the
        # write; a real coupled launch reaches this with the generated base cfg on disk.
        if isinstance(cfg, (str, Path)) and cfg == base_cfg and Path(cfg).exists():
            set_swmm_snapshot_keep_previous(Path(cfg), bool(debug))

        # FAILED-WRITE REPLAY OPT-IN. Written into the cfg THIS coupled launch passes to the
        # solver -- the base cfg at a clean start, the chosen hotstart cfg at a resume -- on EVERY
        # such launch, set or removed, so the line always matches this invocation's flag. A resume
        # launches TRITON's own config_K.cfg, which copies the cfg of the launch that wrote it, so a
        # key written only at preparation would never reach a resume of a run prepared without it.
        if isinstance(cfg, (str, Path)) and Path(cfg).exists():
            set_swmm_snapshot_failed_replay(Path(cfg), bool(run._analysis.cfg_analysis.swmm_snapshot_failed_replay))

        analysis = run._analysis
        from hhemt.adapters.triton import _cray_abi_module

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
            # Rendered to strings for the same reason as the standalone adapter: the record
            # validates, and the core's export renders each value through an f-string anyway.
            environment={name: str(value) for name, value in triton_env.items()},
            sim_start_reporting_tstep=sim_start_reporting_tstep,
            gpu_guard_record_key=key,
        )
        return (stage,)

    def judge_completion(self, run, stage: int):
        """Read this run's files and report whether the coupled run completed."""
        from hhemt.adapters.triton import judge_completion_verdict

        return judge_completion_verdict(
            run,
            KEY,
            marker_succeeded=lambda text: "Simulation ends" in text,
            terminal=lambda r: r._coupled_swmm_report_finalized(KEY),
            after_fallback=self._warn_missing_performance_artifact,
        )

    def _warn_missing_performance_artifact(self, run) -> None:
        """Diagnose a coupled completion marker that outlived this scenario's ``performance.txt``.

        The message asserts NO outcome, deliberately. This site does not read the artifact that
        decides one: the verdict turns on ``hydraulics.rpt``. A finalized, error-free rpt yields
        COMPLETE (and the downstream process rules then fail on the missing ``performance/``); an
        absent, unfinalized or error-carrying rpt yields INCOMPLETE (retried, and no process rule
        runs). Naming the deciding artifact instead of predicting a verdict is what keeps this
        true under a later change to that arm.
        """
        perf_file = run.performance_file(model_type=KEY)
        if perf_file.exists():
            return
        logger.warning(
            "judge_completion: the %s log reports completion but this scenario's performance.txt "
            "is absent at %s -- a completion marker has outlived the outputs it describes (stale "
            "evidence from a prior campaign, a file-level reclaim under out_tritonswmm/, or a "
            "failed rank-0 write). Whether this run is nonetheless reported COMPLETE is decided "
            "by the coupled rpt gate, which reads out_tritonswmm/swmm/hydraulics.rpt and NOT "
            "performance.txt: with a finalized, error-free rpt it is reported complete and the "
            "downstream process_* rules will fail on the missing performance/ directory; with an "
            "absent, unfinalized or error-carrying rpt it is reported incomplete and retried, and "
            "no process_* rule runs.",
            KEY,
            perf_file,
        )

    def consolidate(self, scenario) -> None:
        """Write this scenario's summary datasets in this adapter's tree family (DR-7).

        One act for both outputs this adapter reads: the coupled model writes a TRITON
        summary and a SWMM node/link summary, and the per-scenario reader takes them in one
        call. What it reads, writes and stamps is declared in ``_triton_family`` and
        ``_swmm_family``, so the act passes only its own key and which arms it owns.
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
    """DR-6's per-scenario paths for ``tritonswmm``, spelled and gated as before the split.

    ``enabled`` is the shared switch read (``registry.model_switched_on``); a switched-off
    model's cfg, report, executable and every output path are ``None``, which is what the
    base's ``if cfg_sys.toggle_tritonswmm_model else None`` wrote. Two fields are the
    exception the base made: ``triton_swmm_cfg`` and ``sim_tritonswmm_executable`` were set
    whatever the switches said (base ``scenario.py`` lines 1448 to 1450 and 1460), so they
    carry their path in both branches -- and ``triton_swmm_cfg`` is a required ``Path`` on
    ``ScenarioPaths``, which a ``None`` would contradict.
    """
    if not enabled:
        return registry.AdapterScenarioPaths(
            fields={
                "out_tritonswmm": None,
                "triton_swmm_cfg": sim_folder / "TRITONSWMM.cfg",
                "swmm_hydraulics_rpt": None,
                "sim_tritonswmm_executable": sim_folder / "build" / "triton.exe",
                "output_tritonswmm_performance_timeseries": None,
                "output_tritonswmm_performance_summary": None,
                "output_tritonswmm_triton_timeseries": None,
                "output_tritonswmm_triton_summary": None,
                "output_tritonswmm_link_time_series": None,
                "output_tritonswmm_link_summary": None,
                "output_tritonswmm_node_time_series": None,
                "output_tritonswmm_node_summary": None,
            }
        )
    out_tritonswmm = sim_folder / "out_tritonswmm"
    return registry.AdapterScenarioPaths(
        fields={
            "out_tritonswmm": out_tritonswmm,
            "triton_swmm_cfg": sim_folder / "TRITONSWMM.cfg",
            # The coupled run's SWMM hydraulics report, written under the coupled output dir.
            "swmm_hydraulics_rpt": out_tritonswmm / "swmm" / "hydraulics.rpt",
            "sim_tritonswmm_executable": sim_folder / "build" / "triton.exe",
            "output_tritonswmm_performance_timeseries": processed_output_folder / f"TRITONSWMM_perf_tseries.{out_type}",
            "output_tritonswmm_performance_summary": processed_output_folder / f"TRITONSWMM_perf_summary.{out_type}",
            "output_tritonswmm_triton_timeseries": processed_output_folder / f"TRITONSWMM_TRITON_tseries.{out_type}",
            "output_tritonswmm_triton_summary": processed_output_folder / f"TRITONSWMM_TRITON_summary.{out_type}",
            "output_tritonswmm_link_time_series": processed_output_folder / f"TRITONSWMM_SWMM_link_tseries.{out_type}",
            "output_tritonswmm_link_summary": processed_output_folder / f"TRITONSWMM_SWMM_link_summary.{out_type}",
            "output_tritonswmm_node_time_series": processed_output_folder / f"TRITONSWMM_SWMM_node_tseries.{out_type}",
            "output_tritonswmm_node_summary": processed_output_folder / f"TRITONSWMM_SWMM_node_summary.{out_type}",
        },
        directories=(out_tritonswmm,),
    )


registry.register(TritonSWMMAdapter())

#: What this adapter reads and writes in a scenario, declared here beside the key (DR-3).
#: It is the one adapter in both families, so it declares one of each.
_triton_family.register(
    _triton_family.TritonFamily(
        key=KEY,
        raw_out_dir_attr="out_tritonswmm",
        series_attr="output_tritonswmm_triton_timeseries",
        summary_attr="output_tritonswmm_triton_summary",
        summary_path_name="output_tritonswmm_triton_summary",
        performance_attr="output_tritonswmm_performance_timeseries",
        mode="tritonswmm_triton",
        export_method="_export_TRITONSWMM_TRITON_outputs",
        performance_method="_export_TRITONSWMM_performance_tseries",
        performance_summary_method="_export_TRITONSWMM_performance_summary",
        summary_note="TRITON-SWMM TRITON",
        series_attrs=(
            "output_tritonswmm_triton_timeseries",
            "output_tritonswmm_node_time_series",
            "output_tritonswmm_link_time_series",
            "output_tritonswmm_performance_timeseries",
        ),
        performance_summary_attr="output_tritonswmm_performance_summary",
        summary_stems=(
            "TRITONSWMM_TRITON_summary",
            "TRITONSWMM_SWMM_node_summary",
            "TRITONSWMM_SWMM_link_summary",
            "TRITONSWMM_perf_summary",
        ),
    )
)
_swmm_family.register(
    _swmm_family.SwmmFamily(
        key=KEY,
        capacity_name="capacity_setting",
        report_required=True,
        cms_only=True,
        runoff_continuity=False,
        include_runoff_quality=False,
        output_note="TRITON-SWMM SWMM",
        summary_note="TRITON-SWMM SWMM",
        inp_attr="swmm_hydraulics_inp",
        rpt_attr="swmm_hydraulics_rpt",
        # The coupled solver writes its binary output beside the report, under the same
        # stem, so the reader computes it from the report rather than reading a second path.
        binary_attr=None,
        node_series_attr="output_tritonswmm_node_time_series",
        link_series_attr="output_tritonswmm_link_time_series",
        system_series_attr=None,
        node_summary_attr="output_tritonswmm_node_summary",
        link_summary_attr="output_tritonswmm_link_summary",
        node_mode="tritonswmm_swmm_node",
        link_mode="tritonswmm_swmm_link",
        series_attrs=(
            "output_tritonswmm_node_time_series",
            "output_tritonswmm_link_time_series",
        ),
    )
)
