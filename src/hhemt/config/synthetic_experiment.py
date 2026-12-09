"""Pydantic config model for the synthetic compute-config sensitivity experiment.

``synthetic_experiment_config`` is the single user-facing knob surface for the
synthetic-experiment framework (``hhemt.synthetic_experiment``): the synthetic
model grid, the forcing, the mpi-rank sweep, and the HPC targeting. Two
``model_validator`` guards fail FAST at config-load rather than hours into an
HPC allocation:

* ``_validate_coupling_invariant`` — rejects any ``(n_rows, rank_sweep)`` combo
  that would leave a TRITON row-strip rank owning zero SWMM coupling junctions
  (an ``ENSIFY_COMM_WORLD`` coupling-collective deadlock). Three-part guard:
  (1) ``max(rank_sweep) <= _N_COUPLING_NODES``; (2) ``n_rows % rank == 0`` for
  every rank (so the row-strip boundaries are exactly ``k*n_rows/rank``,
  independent of TRITON's remainder distribution); (3) every equal strip owns
  >= 1 coupling node, computed from the solver-authoritative placement helper
  ``swmm_model._node_matrix_rows`` (which itself asserts the interior span is
  large enough for the nodes).
* ``_validate_caps`` — rejects any experiment-matrix row whose requested
  ``(n_nodes, n_gpus, n_mpi*n_omp, runtime)`` tuple exceeds the resolved
  ``PartitionSpec`` caps of its ``hpc.partition``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from hhemt.config.base import cfgBaseModel
from hhemt.exceptions import ConfigurationError


class synthetic_experiment_config(cfgBaseModel):
    # `model_arms` collides with the `model_` protected namespace that pydantic 2.7 to
    # 2.9 apply to the whole prefix (2.10 and later protect only `model_validate` and
    # `model_dump`). The field shadows no pydantic API, and the token is fixed by the
    # estate experiment YAML, so the namespace is relaxed for THIS model only rather than
    # repo-wide, which keeps `model_arms` unprotected on every release that supports the
    # project. Merges with cfgBaseModel's ConfigDict(extra="forbid"), which is preserved.
    model_config = ConfigDict(protected_namespaces=())

    # --- synthetic model knobs (grid + forcing) ---
    cell_size_m: float = Field(
        default=3.5, description="Synthetic DEM cell size (m). Finer -> more cells -> longer per-sim wallclock."
    )
    n_cols: int = Field(default=64, description="Synthetic grid columns (E-W).")
    n_rows: int = Field(
        default=120,
        description=(
            "Synthetic grid rows (N-S). MUST be divisible by every rank the experiment "
            "matrix EMITS -- not merely those in rank_sweep, because the fixed GPU and "
            "hybrid config rows carry their own n_mpi_procs (coupling-deadlock "
            "invariant). Default 120 covers the default emitted set {1,2,3,4,8}; note "
            "128 would NOT, because 128 % 3 != 0 and 3 is emitted by the fixed GPU row."
        ),
    )
    rainfall_peak_mm_per_hr: float = Field(
        default=100.0,
        description="Constant rainfall forcing (mm/hr) threaded into SyntheticModelParams.rainfall_peak_mm_per_hr.",
    )

    # --- experiment matrix ---
    model_arms: tuple[str, ...] = Field(
        default=("tritonswmm",),
        description=(
            "Model arms to run as SIBLING sensitivity masters. Each arm is a separate "
            "master with an identical matrix, differing only in system model toggles "
            "(workflow.py's sensitivity generator raises on >1 enabled model). The "
            "default ('tritonswmm',) reproduces the historical single-arm experiment "
            "byte-for-byte. Set ('tritonswmm', 'triton') for the coupled + uncoupled pair."
        ),
    )

    @field_validator("model_arms", mode="after")
    @classmethod
    def _validate_model_arms(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Reject an empty, duplicated, or unknown arm set at config-load.

        ``model_arm_toggles``'s KeyError remains the last-resort guard, but a bare
        KeyError surfacing from inside ``_build_case`` gives the operator no field
        name — this rejection names both the field and the offending value.
        """
        # Function-local: a module-top import would create a
        # config.synthetic_experiment -> synthetic_experiment -> config.synthetic_experiment cycle.
        from hhemt.synthetic_experiment import _MODEL_ARMS

        if not v:
            raise ValueError("model_arms cannot be empty; supply at least one arm, e.g. ('tritonswmm',)")
        if len(v) != len(set(v)):
            raise ValueError(f"model_arms contains duplicates: {list(v)}")
        unknown = [arm for arm in v if arm not in _MODEL_ARMS]
        if unknown:
            raise ValueError(f"model_arms contains unknown arm(s) {unknown}; known arms are {sorted(_MODEL_ARMS)}")
        return v

    rank_sweep: tuple[int, ...] = Field(
        default=(2, 4, 8),
        description=(
            "FUNCTIONAL mpi-rank axis: build_experiment_matrix generates the mpi rows from this. "
            "The default (2,4,8) reproduces the fixed baseline mpi rows byte-for-byte."
        ),
    )
    dem_resolution_ladder: tuple[float, ...] = Field(
        default=(),
        description=(
            "Cell sizes (m) for the DEM-resolution sweep, FINEST FIRST. Empty (the "
            "default) means this config drives a compute-config experiment, not a "
            "resolution sweep -- the two are mutually exclusive axes. Validated "
            "divisor-only AND constant-ratio by _validate_dem_ladder."
        ),
    )

    # --- HPC targeting (partition-as-axis) ---
    hpc_system_config_yaml: Path = Field(
        description="Path to the per-cluster hpc_system_config YAML (partition specs)."
    )
    ensemble_partition: str = Field(
        description="analysis.hpc_ensemble_partition selector — the master-default per-sim partition."
    )
    setup_partition: str = Field(
        description="analysis.hpc_setup_and_analysis_processing_partition — setup/consolidate/process partition."
    )
    multi_sim_run_method: Literal["batch_job", "1_job_many_srun_tasks", "local"] = Field(
        default="batch_job",
        description="Execution strategy; per-row partition variation requires batch_job (Gotcha 54).",
    )

    @model_validator(mode="after")
    def _validate_coupling_invariant(self) -> synthetic_experiment_config:
        """Reject (n_rows, rank_sweep) combos that would deadlock the TRITON-SWMM
        coupling collective (a rank owning zero coupling junctions)."""
        from hhemt.synthetic_experiment import _DEM_FIXED_CONFIG, _configs
        from hhemt.synthetic_model import SyntheticModelParams
        from hhemt.synthetic_model.swmm_model import _N_COUPLING_NODES, _node_matrix_rows

        # Ranks are DERIVED from the matrix THIS config actually emits. Nothing is
        # exempt: every emitted rank is guarded, and a config that emits fewer ranks is
        # guarded against fewer because it will run fewer -- not because its path is
        # excused. Deriving from rank_sweep alone was the blind spot: _GPU_CONFIGS and
        # _HYBRID_CONFIGS carry their own n_mpi_procs that never passed through here.
        # Measured on the default compute config, emitted {1,2,3,4,8} vs sweep {2,4,8},
        # so ranks 1 and 3 were unguarded. The default n_rows=120 happens to be divisible
        # by 3, so rank 3 clears guard (2) today by coincidence rather than by design; an
        # n_rows tuned to the sweep alone (e.g. 128) leaves it unexamined. What the
        # widening buys is that rank 3 REACHES the guards -- NOT a claim that any
        # particular unguarded config hangs (see guard (2)'s note).
        #
        # The two experiment kinds are mutually exclusive (see dem_resolution_ladder's
        # own description) and have SEPARATE row builders, so the emitted rank set is
        # read from whichever one applies. The resolution sweep is the transpose of the
        # compute sweep -- ONE fixed config across N cell sizes -- and that config is
        # _DEM_FIXED_CONFIG, pinned at 1 rank (corroborated at swmm_model.py: "
        # dem_resolution_matrix_rows pins a 1-rank _DEM_FIXED_CONFIG"). Rank 1 clears
        # all three guards for any n_rows, so this is a real check that passes, not a
        # skipped one.
        if self.dem_resolution_ladder:
            _emitted = [_DEM_FIXED_CONFIG]
        else:
            _emitted = _configs(tuple(self.rank_sweep))
        _rank_origin: dict[int, set[str]] = {}
        for _row in _emitted:
            _rank_origin.setdefault(int(_row[2]), set()).add(str(_row[0]))
        ranks = sorted(_rank_origin)

        def _origin(r: int) -> str:
            """Where a rank came from, so the message is actionable for an operator who
            never typed it.

            On the resolution sweep, rank_sweep generates no rows at all, so naming it
            would send the operator to a knob that cannot fix the error.
            """
            if self.dem_resolution_ladder:
                return "the fixed DEM-resolution config row (_DEM_FIXED_CONFIG)"
            if r in {int(x) for x in self.rank_sweep}:
                return "rank_sweep"
            return "the fixed " + "/".join(sorted(_rank_origin[r])) + " config row(s)"

        if not ranks:
            return self

        # (1) There must be at least as many coupling junctions as the largest rank,
        # else a top rank owns no node -> coupling-collective deadlock (triton.h:2363-2404).
        if max(ranks) > _N_COUPLING_NODES:
            raise ConfigurationError(
                field="rank_sweep",
                message=(
                    f"max rank {max(ranks)} exceeds the fixed number of SWMM coupling "
                    f"junctions (_N_COUPLING_NODES={_N_COUPLING_NODES}); a rank would own "
                    f"zero coupling nodes and deadlock the coupling collective. That rank "
                    f"comes from {_origin(max(ranks))}. Reduce it to <= {_N_COUPLING_NODES}."
                ),
                config_path=None,
            )

        # (2) n_rows divisible by every rank -> TRITON row-strips are exactly equal
        # (k*n_rows/rank), independent of TRITON's remainder distribution.
        #
        # This is guard (3)'s PRECONDITION, not a redundant net beside it: guard (3)
        # walks k*strip..(k+1)*strip with strip = n_rows // r, which covers the whole
        # grid only when the division is exact. Divisibility is what makes guard (3)'s
        # model sound. It is a CONSERVATIVE precondition, NOT a demonstrated hang -- a
        # non-divisible n_rows does not by itself starve a strip (measured at n_rows=128,
        # r=3: 3/2/3 nodes under equal division, 3/3/2 with the remainder spread), and
        # 3-GPU runs have completed cleanly. Whether this should be an error or a warning
        # turns on TRITON's actual remainder rule, which is unread; do not demote it
        # without first making guard (3) remainder-aware.
        bad_div = [r for r in ranks if self.n_rows % r != 0]
        if bad_div:
            raise ConfigurationError(
                field="n_rows",
                message=(
                    f"n_rows={self.n_rows} is not divisible by rank(s) "
                    f"{ {r: _origin(r) for r in bad_div} }; "
                    f"TRITON's row-strip decomposition would be uneven and a rank could own "
                    f"zero coupling nodes -> ENSIFY_COMM_WORLD deadlock. Choose an n_rows "
                    f"divisible by EVERY rank the matrix emits, not only those in rank_sweep."
                ),
                config_path=None,
            )

        # (3) Every equal row-strip must own >= 1 coupling node. Reuse the
        # solver-authoritative placement helper (it also asserts the interior span
        # is large enough for _N_COUPLING_NODES nodes).
        #
        # COVERAGE NOTE: the walk below is EQUAL-DIVISION ONLY. With strip = n_rows // r
        # it examines rows 0..(r*strip - 1) and never the n_rows % r remainder rows --
        # at n_rows=128, r=3 that is rows 126..127. Guard (2) is what keeps that gap
        # empty by requiring exact division. Anyone making this walk remainder-aware
        # must do so BEFORE relaxing guard (2), or the remainder rows go unexamined.
        params = SyntheticModelParams(n_cols=self.n_cols, n_rows=self.n_rows, cell_size_m=self.cell_size_m)
        try:
            node_mrs = sorted(_node_matrix_rows(params))
        except AssertionError as exc:
            raise ConfigurationError(
                field="n_rows",
                message=(
                    f"synthetic grid n_rows={self.n_rows} is too small to place "
                    f"{_N_COUPLING_NODES} coupling nodes: {exc}"
                ),
                config_path=None,
            ) from exc
        for r in ranks:
            strip = self.n_rows // r
            for k in range(r):
                lo, hi = k * strip, (k + 1) * strip
                if not any(lo <= mr < hi for mr in node_mrs):
                    raise ConfigurationError(
                        field="n_rows",
                        message=(
                            f"rank {r}: TRITON row-strip [{lo},{hi}) owns no coupling node "
                            f"(coupling nodes at matrix-rows {node_mrs}); this rank would "
                            f"deadlock the coupling collective. Increase n_rows or drop rank {r}."
                        ),
                        config_path=None,
                    )
        return self

    @model_validator(mode="after")
    def _validate_caps(self) -> synthetic_experiment_config:
        """Reject any experiment-matrix row whose requested resources exceed the
        resolved PartitionSpec caps of its partition."""
        from hhemt.config.loaders import load_hpc_system_config
        from hhemt.synthetic_experiment import experiment_matrix_rows

        hpc = load_hpc_system_config(self.hpc_system_config_yaml)

        # The selectors must name declared partitions.
        for field_name, part in (
            ("ensemble_partition", self.ensemble_partition),
            ("setup_partition", self.setup_partition),
        ):
            if part not in hpc.partitions:
                raise ConfigurationError(
                    field=field_name,
                    message=(
                        f"{field_name}='{part}' is not a declared partition in "
                        f"{self.hpc_system_config_yaml}; declared: {sorted(hpc.partitions)}."
                    ),
                    config_path=None,
                )

        for row in experiment_matrix_rows(self):
            part_name = row["hpc.partition"]
            spec = hpc.partitions.get(part_name)
            if spec is None:
                raise ConfigurationError(
                    field="hpc.partition",
                    message=(
                        f"matrix row '{row['member_id']}' targets undeclared partition "
                        f"'{part_name}'; declared: {sorted(hpc.partitions)}."
                    ),
                    config_path=None,
                )
            n_nodes = int(row["analysis.n_nodes"])
            n_gpus = int(row["analysis.n_gpus"])
            n_tasks = int(row["analysis.n_mpi_procs"]) * max(int(row["analysis.n_omp_threads"]), 1)

            if spec.max_nodes is not None and n_nodes > spec.max_nodes:
                _raise_cap(row, part_name, "n_nodes", n_nodes, "max_nodes", spec.max_nodes)
            if spec.max_gpu is not None and n_gpus > spec.max_gpu:
                _raise_cap(row, part_name, "n_gpus", n_gpus, "max_gpu", spec.max_gpu)
            if spec.gpus_per_node is not None and n_gpus > spec.gpus_per_node * n_nodes:
                _raise_cap(
                    row,
                    part_name,
                    "n_gpus",
                    n_gpus,
                    "gpus_per_node*n_nodes",
                    spec.gpus_per_node * n_nodes,
                )
            if spec.cpus_per_node is not None and n_tasks > spec.cpus_per_node * n_nodes:
                _raise_cap(
                    row,
                    part_name,
                    "n_mpi_procs*n_omp_threads",
                    n_tasks,
                    "cpus_per_node*n_nodes",
                    spec.cpus_per_node * n_nodes,
                )
            runtime = row.get("analysis.hpc_time_min_per_sim")
            if runtime is not None:
                hpc.check_runtime_within_cap(part_name, int(runtime))
        return self

    @model_validator(mode="after")
    def _validate_dem_ladder(self):
        """Divisor-only + constant-ratio. Both are correctness constraints, not style.

        Divisor-only: `.rio.reproject(resolution=R)` rounds the grid UP to cover the
        source, so a non-divisor R yields partial-coverage edge cells that average
        only their covered fraction while carrying FULL coarse-cell area weight.
        gis-specialist measured the consequence: volume error +7.276% at 2.5 m and
        5 m, +30.222% at 7 m, vs +0.000% at every divisor. Silent -- every run
        completes.

        Constant-ratio: keeps the rungs exactly nested, so grids are co-registered
        for free (coarsen_georaster's resolution-only branch preserves the top-left
        origin) and no alignment machinery is needed.
        """
        if not self.dem_resolution_ladder:
            return self
        ladder = self.dem_resolution_ladder
        if list(ladder) != sorted(ladder):
            raise ValueError(f"dem_resolution_ladder must be FINEST FIRST (ascending); got {ladder}")
        extent_x = self.n_cols * self.cell_size_m
        extent_y = self.n_rows * self.cell_size_m
        for res in ladder:
            for name, extent in (("x", extent_x), ("y", extent_y)):
                n = extent / res
                if abs(n - round(n)) > 1e-9:
                    raise ValueError(
                        f"dem_resolution_ladder rung {res} m is not an integer divisor of the "
                        f"{name}-extent ({extent} m). Non-divisor rungs inflate area-integrated "
                        f"metrics by +7% to +30% (measured) via partial-coverage edge cells, and "
                        f"every run completes successfully, so the error is silent."
                    )
        ratios = [round(b / a, 9) for a, b in zip(ladder, ladder[1:], strict=False)]
        if len(set(ratios)) > 1:
            raise ValueError(
                f"dem_resolution_ladder must use a CONSTANT refinement ratio; got ratios {ratios} "
                f"from {ladder}. A constant ratio keeps the rungs exactly nested (co-registered "
                f"grids, no alignment machinery)."
            )
        return self


def _raise_cap(row, part_name, req_field, req_val, cap_field, cap_val) -> None:
    raise ConfigurationError(
        field="rank_sweep/partition caps",
        message=(
            f"matrix row '{row['member_id']}' requests {req_field}={req_val} on partition "
            f"'{part_name}', exceeding its {cap_field}={cap_val}."
        ),
        config_path=None,
    )
