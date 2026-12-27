"""Turn one scenario's raw solver outputs into processed per-scenario stores, then reclaim what is redundant.

A simulation leaves raw outputs that downstream code cannot read directly: TRITON's
per-reporting-step binary or ASCII rasters and per-checkpoint performance dumps, and
SWMM's binary `.out` and text `.rpt` files. `TRITONSWMM_sim_post_processing` converts them
into per-scenario timeseries stores, reduces those to the per-scenario summaries that
consolidation concatenates, and records every write in the per-model log so a re-run
skips finished work. It also removes the raw and intermediate artifacts the analysis
config elects to remove: `clear_raw` governs the raw solver outputs, and
`remove_after_processing` the artifacts made redundant once the summaries are provably
present. The module-level functions are kept free of instance state, so they can be
imported and called without constructing the class.
"""

import functools
import gc
import json
import math
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from hhemt.adapters import _swmm_family, _triton_family, registry

# The TRITON family's readers are DEFINED in ``adapters/_triton_family.py`` (DR-3) and
# re-exported here, so a caller of this module -- and a test that patches one of these names
# on it -- keeps the name it already had. The definition moved; the spelling did not.
from hhemt.adapters._triton_family import (
    CANONICAL_TRITON_VARS,
    TRITON_RAW_VAR_BY_PREFIX,
    load_triton_output_w_xarray,
)
from hhemt.cf_conventions import apply_cf_attributes, stamp_timestep_coordinate
from hhemt.config.analysis import DEFAULT_FLOOD_VELOCITY_MIN_DEPTH_M, ClearRawValue
from hhemt.exceptions import ProcessingError
from hhemt.log import TRITONSWMM_model_log
from hhemt.run_simulation import TRITONSWMM_run
from hhemt.subprocess_utils import run_subprocess_with_tee
from hhemt.summary_paths import parse_summary_clearing_record
from hhemt.swmm_output_parser import (
    pollutant_time_of_max_conc,
    retrieve_SWMM_outputs_as_datasets,
    return_system_time_series_results_from_outfile,
)
from hhemt.utils import (
    CallTimeTable,
    _publish_flag_crash_safe,
    chapter_flag_for,
    chapter_store_for,
    chapters_dir_for,
    clear_raw_for_timesteps,
    completed_chapters,
    consolidate_zarr_store,
    convert_datetime_to_str,
    covered_timesteps,
    current_datetime_string,
    get_file_size_MiB,
    merge_chapters_to_unified,
    open_store,
    paths_to_strings,
    reap_unflagged_chapters,
    resolve_chunk_grid,
    return_dic_zarr_encodings,
    unified_flag_for,
    verify_and_flag_chapter,
    write_netcdf,
    write_zarr,
    write_zarr_then_netcdf,
    zarr_store_has_index,
)

# Subdirectories under `out_tritonswmm/` or `out_triton/` that the cleanup
# helper deletes. The shape is an explicit DELETE allowlist rather than a
# PRESERVE deny-list so that any future TRITON or coupled-SWMM output family
# added under `out_*/` is preserved by default (disk-pressure failure mode),
# not silently deleted (data-loss failure mode). The coupled-SWMM
# `hydraulics.rpt` at `out_tritonswmm/swmm/hydraulics.rpt` therefore survives
# cleanup without an explicit preserve carve-out — its parent `swmm/` is
# simply not in this allowlist.
#
# SECOND load-bearing reason `swmm/` must NEVER join this DELETE allowlist:
# `out_tritonswmm/**/swmm/{inp}_exchange_replay.bin` is TRITON's persisted
# coupled-SWMM exchange history. Pinned TRITON 3a832f7d resumes a coupled sim by
# REPLAYING that side-file; if a mid-workflow clear purged it, every subsequent
# hotstart resume would find no history to replay and exit(EXIT_FAILURE) (or, worse,
# silently re-init SWMM from t=0). Preserving `swmm/` by construction is what keeps
# coupled resume viable. Do NOT "add swmm to a preserved set" — there is no such set;
# adding `swmm` here would INVERT the intent and delete the side-file. The side-file
# is reclaimed (bounded-retention) at a sanctioned point AFTER the final allocation —
# see `_reclaim_exchange_replay_sidefiles` below.
#
# THIRD load-bearing reason, and it names a FILE rather than a directory:
# `out_triton/performance.txt` (and its `out_tritonswmm/` sibling) is a LIVE COMPLETION
# PREDICATE, not an output. `run_simulation._coupled_swmm_report_finalized`'s `triton` arm
# returns False when it is absent, and `model_run_completed` calls that gate on BOTH the
# log-True branch and the raw-marker fallback -- so deleting it converts every COMPLETED
# triton sim into a permanently-incomplete one and burns the `retries:` budget re-running
# work that already succeeded. It MUST NEVER be added to this allowlist nor to any
# file-level reclaim allowlist under `out_*/`.
#
# CANONICAL STATEMENT of why it survives, and the ONLY one -- every other site points here
# rather than restating it. The delete this allowlist feeds is guarded on
# `child.is_dir() and child.name in _CLEAR_RAW_DELETE_SUBDIRS`
# (`_clear_raw_outputs`, THIS file), so a top-level FILE is unreachable by it: the guard
# makes the survival STRUCTURAL rather than documentary. TRITON puts the two on purpose --
# `output<T>::write_times` writes `{output_folder}/performance/performance{N}.txt` for an
# intermediate checkpoint and `{output_folder}/performance.txt` for the final state, on
# separate branches -- so `performance.txt` sits BESIDE the reclaimable `performance/`
# directory, not inside it. A future FILE-level reclaim under `out_triton/` would need an
# explicit carve-out that this one does not. Cite this block by name, not by line number:
# the prior citation of it in run_simulation.py went stale by 168 lines.
#
# `series/` holds TRITON's observation-point text files (`H_at_Xsec.txt`, `QX_at_Xsec.txt`, `QY_at_Xsec.txt`). Their
# rows are read into the per-scenario series store (`_export_observation_series`) before this reclaim runs, so once the
# store holds the point series the raw text is redundant, as `H/`, `QX/` and `QY/` are once the gridded store holds
# theirs. It is a directory, so the `child.is_dir()` guard above reaches it.
_CLEAR_RAW_DELETE_SUBDIRS: frozenset[str] = frozenset({"H", "QX", "QY", "MH", "bin", "cfg", "performance", "series"})

# FILE-suffix allowlist for the post-processing reclaim INSIDE `out_tritonswmm/swmm/`.
# Same shape rationale as _CLEAR_RAW_DELETE_SUBDIRS above and for the same reason: an
# ALLOWLIST means a future coupled-SWMM artifact family added under `swmm/` is preserved
# by default (disk-pressure failure) rather than silently deleted (data-loss failure).
#
# `.rpt` is NOT here and MUST NEVER BE. `out_tritonswmm/swmm/hydraulics.rpt` is a LIVE
# COMPLETION PREDICATE, not an output: run_simulation._coupled_swmm_report_finalized
# returns False when it is absent, and model_run_completed("tritonswmm") calls that gate
# even on the log-True branch. Deleting the .rpt therefore converts every COMPLETED
# coupled sim into a permanently-incomplete one -- _all_sims_run goes False,
# check_scenarios_run reports the whole ensemble as failed, and
# process_timeseries_runner's model_run_completed check refuses to process the scenario. It is also the
# reprocess rebuild source (_export_SWMM_outputs reads it).
#
# `*_exchange_replay.bin` is likewise absent by construction (it is `.bin`, not `.out`);
# its reclaim is owned by _reclaim_exchange_replay_sidefiles under the
# multi_allocation_in_progress guard. Do not fold the two.
_RECLAIM_COUPLED_SWMM_SUFFIXES: frozenset[str] = frozenset({".out"})

# The coupling-diagnostics capture files the coupled solver writes beside its normal outputs (the solver's
# capture-file format names every file and its layout; `coupling_diagnostics.py` decodes them). Each is ingested into
# one per-scenario store under `processed/coupling_diagnostics/`, a subdirectory on purpose: the scenario-directory
# removal test looks for zarr/nc stores directly under `processed/` and these stores are covered by the consolidated
# tree's `tritonswmm/coupling_diagnostics/{name}` group, so they must not block the removal.
COUPLING_DIAGNOSTICS_DIRNAME = "coupling_diagnostics"
#: Variables of the coupled node store the T1b per-node path-3 account adds. Each carries `date_time`, so the
#: consolidated `timeseries` group picks them up beside `coupling_exchange_flow`, and the per-scenario summary drops
#: them (see `summarize_swmm_simulation_results`).
COUPLING_NODE_DIAGNOSTIC_VARIABLES: tuple[str, ...] = ("path3_volume_pos", "path3_volume_neg", "nonconverged_steps")
#: Variables of the coupled node store that record the manhole values the solver read: the diameter in meters and the
#: loss coefficient, on ``node_id`` alone. Present only when the analysis sets ``manhole_table``.
MANHOLE_TABLE_NODE_VARIABLES: tuple[str, ...] = ("manhole_diameter", "manhole_loss_coefficient")
#: Variables of the coupled node store a driven-stage open-water outfall adds on ``(date_time, node_id)``: the stage
#: TRITON set at the outfall and the flow of its conduit toward the open water, each the mean over the report interval
#: and NaN at every node that is not a driven outfall. Each carries ``date_time``, so the consolidated ``timeseries``
#: group picks them up, and the per-scenario summary drops them (see ``summarize_swmm_simulation_results``).
OPEN_WATER_OUTFALL_NODE_VARIABLES: tuple[str, ...] = ("outfall_stage_m", "outfall_discharge_m3s")
#: The flag the coupled node store carries on ``node_id`` when ``swmm_open_water_outfalls`` lists any outfall: 1 at each
#: listed outfall, whichever representation it takes, else 0.
OPEN_WATER_OUTFALL_FLAG = "is_open_water_outfall"
#: The scalar integer the coupled node store carries whenever the per-node path-3 capture is attached: how many of the
#: solver's print-interval records ended after the last report time and were left unattached (0 when none). A data
#: variable and not a dataset attribute, because the count differs by event and consolidation's
#: ``combine_attrs="drop_conflicts"`` deletes an attribute whose value differs between events.
PATH3_UNATTACHED_VARIABLE = "path3_records_unattached_after_last_report"
#: The capture the solver writes for the driven outfalls and the name list beside it that fixes its width.
OUTFALL_STAGE_FILE = "outfall_stage.bin"
OUTFALL_STAGE_NODES_FILE = "outfall_stage.nodes"


def read_written_manhole_table(table_file: Path, coupling_nodes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Decode the ``manhole_table.txt`` a scenario was prepared with into its two value columns.

    The file lists every coupling node as ``{name} {diameter} {loss}`` (scenario preparation writes it complete,
    the constants on any node the user's table left out), so the values returned are the ones the solver read.

    Parameters
    ----------
    table_file
        The scenario's ``manhole_table.txt``.
    coupling_nodes
        The names of the scenario's ``coupling_nodes.txt``, in file order.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The diameter in meters and the loss coefficient of each coupling node, both in ``coupling_nodes`` order.

    Raises
    ------
    ProcessingError
        If the file is absent, a line is not a name and two finite numbers, a name repeats, a name is no coupling
        node, or a coupling node has no line. A value is never guessed for a node: the store would then record a
        manhole size the solver did not use.
    """
    if not table_file.is_file():
        raise ProcessingError(
            "attach the manhole table values",
            table_file,
            "the analysis sets manhole_table and the scenario holds no manhole_table.txt; scenario preparation "
            "writes it beside coupling_nodes.txt",
        )
    known = set(coupling_nodes)
    values: dict[str, tuple[float, float]] = {}
    for number, line in enumerate(table_file.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        tokens = line.split()
        try:
            parsed = [float(t) for t in tokens[1:]]
        except ValueError:
            parsed = []
        if len(tokens) != 3 or len(parsed) != 2 or not all(np.isfinite(parsed)):
            raise ProcessingError(
                "attach the manhole table values",
                table_file,
                f"line {number} is not a node name followed by a finite diameter and a finite loss "
                f"coefficient: {line!r}",
            )
        name = tokens[0]
        if name not in known:
            raise ProcessingError(
                "attach the manhole table values",
                table_file,
                f"line {number} names {name!r}, which is not a line of coupling_nodes.txt",
            )
        if name in values:
            raise ProcessingError(
                "attach the manhole table values", table_file, f"line {number} repeats the node {name!r}"
            )
        values[name] = (parsed[0], parsed[1])
    absent = [n for n in coupling_nodes if n not in values]
    if absent:
        raise ProcessingError(
            "attach the manhole table values",
            table_file,
            f"{len(absent)} coupling node(s) have no line: {absent[:5]}",
        )
    return (
        np.array([values[n][0] for n in coupling_nodes], dtype="float64"),
        np.array([values[n][1] for n in coupling_nodes], dtype="float64"),
    )


class CouplingCapture:
    """One capture file the solver writes when the toolkit asks for it, and how it is ingested.

    ``name`` is the store name and the consolidated group name; ``raw_file`` is the solver's file name (found by name
    under the coupled output directory, because the solver's sub-directory for it is not part of the interface);
    ``sidecar`` names the node or link list written beside a binary whose width it fixes; ``reader`` is the
    ``coupling_diagnostics`` function that decodes it; ``trigger`` is ``"captures"`` (the four lines
    ``toggle_coupling_diagnostics`` writes), ``"links"`` (``swmm_diagnostic_links``), ``"path3_step"``
    (``swmm_diagnostic_node_path3_per_step``), ``"node_volume"`` (``swmm_diagnostic_node_volume``),
    ``"exchange_hold"`` (``swmm_diagnostic_exchange_hold``), ``"conduit_attribution"``
    (``swmm_diagnostic_conduit_attribution``) or ``"node_trace"`` (``swmm_diagnostic_node_trace``), the last five
    raw-only captures that are checked and
    never ingested; ``field`` is, for a raw-only capture, the name of the analysis field that alone selects it (None
    for an ingested capture); ``scenario_nodes`` is True for a reader that takes the scenario's
    ``coupling_nodes.txt`` before the sidecar; ``record_dim`` is the
    dimension of the decoded store that counts records, so an empty capture is recognisable without reading values;
    ``sidecar_optional`` is True for a capture that is accepted without its sidecar, whose reader then gets None.
    """

    __slots__ = (
        "field",
        "name",
        "raw_file",
        "reader",
        "record_dim",
        "scenario_nodes",
        "sidecar",
        "sidecar_optional",
        "trigger",
    )

    def __init__(
        self,
        name: str,
        raw_file: str,
        reader: str,
        trigger: str,
        record_dim: str,
        sidecar: str | None = None,
        field: str | None = None,
        scenario_nodes: bool = False,
        sidecar_optional: bool = False,
    ):
        self.name = name
        self.raw_file = raw_file
        self.reader = reader
        self.trigger = trigger
        self.record_dim = record_dim
        self.sidecar = sidecar
        self.field = field
        self.scenario_nodes = scenario_nodes
        self.sidecar_optional = sidecar_optional


COUPLING_CAPTURES: tuple[CouplingCapture, ...] = (
    CouplingCapture("swmm_step", "swmm_step_diag.bin", "read_swmm_step_diag", "captures", "swmm_step"),
    CouplingCapture(
        "swmm_node_path3",
        "swmm_node_path3.bin",
        "read_swmm_node_path3",
        "captures",
        "timestep",
        sidecar="swmm_node_diag.nodes",
    ),
    CouplingCapture("edge_flux", "edge_flux.bin", "read_edge_flux", "captures", "step"),
    CouplingCapture("domain_balance", "domain_balance.csv", "read_domain_balance", "captures", "timestep"),
    CouplingCapture("wet_cells", "wet_cells.csv", "read_wet_cells", "captures", "timestep"),
    CouplingCapture("dt_limiter", "dt_limiter.bin", "read_dt_limiter", "captures", "step"),
    CouplingCapture(
        "swmm_link_flow",
        "swmm_link_flow_diag.bin",
        "read_swmm_link_flow_diag",
        "links",
        "swmm_step",
        sidecar="swmm_link_flow_diag.links",
    ),
)


#: Capture files the solver writes that the toolkit only CHECKS for and never ingests. ``swmm_node_path3_step.bin``
#: holds a record per step and node (gigabytes per event), is read lazily from the solver output, and stays out of
#: ``COUPLING_CAPTURES`` on purpose: an entry there would be decoded into a per-scenario store, consolidated into the
#: tree and counted by the ``coupling diagnostics captured`` check, copying the whole file three times.
COUPLING_RAW_ONLY_CAPTURES: tuple[CouplingCapture, ...] = (
    CouplingCapture(
        "swmm_node_path3_step",
        "swmm_node_path3_step.bin",
        "read_swmm_node_path3_step",
        "path3_step",
        "swmm_step",
        sidecar="swmm_node_diag.nodes",
        field="swmm_diagnostic_node_path3_per_step",
    ),
    CouplingCapture(
        "swmm_node_volume",
        "swmm_node_volume.bin",
        "read_swmm_node_volume",
        "node_volume",
        "timestep",
        sidecar="swmm_node_volume.nodes",
        field="swmm_diagnostic_node_volume",
    ),
    CouplingCapture(
        "exchange_hold",
        "exchange_hold.bin",
        "read_exchange_hold",
        "exchange_hold",
        "step",
        sidecar=OUTFALL_STAGE_NODES_FILE,
        field="swmm_diagnostic_exchange_hold",
        scenario_nodes=True,
        sidecar_optional=True,
    ),
    CouplingCapture(
        "swmm_conduit_attribution",
        "swmm_conduit_attribution.bin",
        "read_swmm_conduit_attribution",
        "conduit_attribution",
        "timestep",
        sidecar="swmm_conduit_attribution.links",
        field="swmm_diagnostic_conduit_attribution",
    ),
    CouplingCapture(
        "swmm_node_trace",
        "swmm_node_trace.bin",
        "read_swmm_node_trace",
        "node_trace",
        "step",
        sidecar="swmm_node_trace.nodes",
        field="swmm_diagnostic_node_trace",
    ),
)


def expected_coupling_raw_captures(cfg_analysis) -> tuple[CouplingCapture, ...]:
    """The raw-only captures an analysis config asks the solver for, each selected by its own field.

    A capture is returned exactly when the analysis field it names (``CouplingCapture.field``) is True, in
    ``COUPLING_RAW_ONLY_CAPTURES`` order. Read with ``getattr`` and a falsy default, like
    ``expected_coupling_captures``, so a stand-in config asks for none.
    """
    return tuple(c for c in COUPLING_RAW_ONLY_CAPTURES if c.field is not None and getattr(cfg_analysis, c.field, False))


#: The ``"captures"`` captures the TRITON-only cfg also asks for (the rows of ``triton_cfg.SOLVER_OPTIONS`` that are
#: not coupled-only): the solver's own domain mass balance, wet cells and step limiter. The step, per-node and
#: edge-flux captures read the SWMM coupling and exist only in a coupled run.
SURFACE_CAPTURE_NAMES: frozenset[str] = frozenset({"domain_balance", "wet_cells", "dt_limiter"})

#: Folder, beside the TRITON-only time-series store, holding a TRITON-only scenario's surface capture stores. It is
#: not ``COUPLING_DIAGNOSTICS_DIRNAME``: a scenario that runs both models would write the coupled and the TRITON-only
#: capture of one name into one store.
TRITON_ONLY_DIAGNOSTICS_DIRNAME = "triton_only_diagnostics"


def expected_coupling_captures(cfg_analysis, *, coupled: bool = True) -> tuple[CouplingCapture, ...]:
    """The captures an analysis config asks the solver for, in ``COUPLING_CAPTURES`` order.

    ``coupled=False`` is the TRITON-only scenario: the toggle asks it for the three surface captures
    (``SURFACE_CAPTURE_NAMES``) and nothing else, because the link-flow, step, per-node and edge-flux files read
    the SWMM coupling that a TRITON-only run does not have.

    Read with ``getattr`` and a falsy default, deliberately: several tests drive the processing code with a stand-in
    config that predates the fields. A real config always carries them. A config that sets neither field expects
    nothing, which is every run made before the captures existed.
    """
    captures_on = bool(getattr(cfg_analysis, "toggle_coupling_diagnostics", False))
    links_on = coupled and getattr(cfg_analysis, "swmm_diagnostic_links", None) is not None
    return tuple(
        c
        for c in COUPLING_CAPTURES
        if (captures_on and c.trigger == "captures" and (coupled or c.name in SURFACE_CAPTURE_NAMES))
        or (links_on and c.trigger == "links")
    )


def coupling_capture_store_path(
    scen_paths, name: str, out_type: str, *, coupled: bool = True, model_type: str = "triton"
) -> Path:
    """Where one capture's per-scenario store lives: ``processed/coupling_diagnostics/{name}.{out_type}``.

    Derived from the coupled node store's path, which sits in the scenario's ``processed/`` folder, so no new
    ``ScenarioPaths`` field is needed. ``out_type`` is ``target_processed_output_type`` (``zarr`` or ``nc``).
    For ``coupled=False`` the store sits in ``processed/triton_only_diagnostics/``, derived the same way from the
    TRITON-only time-series store. Another TRITON-family model without a SWMM coupling (``model_type`` such as
    ``tritonloose``) has its own store path ``output_{model_type}_timeseries`` and its own folder
    ``{model_type}_diagnostics``, so its captures never land in, or read from, the TRITON-only scenario's.

    Raises
    ------
    ProcessingError
        If the scenario has no such store path, which means the model is off and no capture is ever written.
    """
    # The adapter owns a store path of its own (``output_{model_type}_timeseries``) unless it is the TRITON-only
    # model, whose path is ``output_triton_only_timeseries``; no model key is compared here.
    own = not coupled and getattr(scen_paths, f"output_{model_type}_timeseries", None) is not None
    attr = (
        "output_tritonswmm_node_time_series"
        if coupled
        else (f"output_{model_type}_timeseries" if own else "output_triton_only_timeseries")
    )
    anchor = getattr(scen_paths, attr, None)
    if anchor is None:
        raise ProcessingError(
            "locate a coupling-diagnostics store",
            None,
            f"the scenario has no {'coupled node' if coupled else 'TRITON-only time-series'} store path, so the "
            "model is off and no capture is written",
        )
    dirname = (
        COUPLING_DIAGNOSTICS_DIRNAME
        if coupled
        else (f"{model_type}_diagnostics" if own else TRITON_ONLY_DIAGNOSTICS_DIRNAME)
    )
    return Path(anchor).parent / dirname / f"{name}.{out_type}"


#: The folder of ``processed/`` that holds the per-rank performance summary store of a scenario. A subfolder and not a
#: sibling of the summary store, because ``_remove_cleared_scenario_directories`` holds a scenario's directory while
#: any ``*.zarr`` or ``*.nc`` file sits directly under ``processed/``, and the store here is carried by the
#: consolidated tree's ``{family}/performance/summary_by_rank`` group (DR-19) as the coupling captures are.
PERFORMANCE_BY_RANK_DIRNAME = "performance_summary_by_rank"


def performance_summary_by_rank_store_path(summary_store: Path) -> Path:
    """Where a scenario's per-rank performance summary lives, from its performance summary store's path.

    ``processed/{stem}.{ext}`` maps to ``processed/performance_summary_by_rank/{stem}_by_rank.{ext}``, so no
    ``ScenarioPaths`` field is needed and the coupled and TRITON-only models, whose summary stems differ, get two
    different names (DR-19).
    """
    store = Path(summary_store)
    return store.parent / PERFORMANCE_BY_RANK_DIRNAME / f"{store.stem}_by_rank{store.suffix}"


def performance_summary_by_rank(ds_tseries: xr.Dataset) -> xr.Dataset:
    """Every column of the per-rank performance series summed over ``timestep``, keeping ``Rank`` (DR-19).

    ``skipna=False`` for the reason the inline reduction of ``_export_performance_summary`` gives for the time
    sum of the maximum-over-ranks summary: a column that only some allocations emitted reads NaN and never a finite,
    understated total. The one function serves the per-scenario export and the consolidation's read of a scenario
    whose per-rank store was never written, so the two cannot differ.
    """
    return ds_tseries.sum(dim="timestep", skipna=False)


def _write_performance_summary_by_rank(
    proc, ds: xr.Dataset, fname_out: Path, compression_level: int, verbose: bool, mode: str
) -> None:
    """Write the per-rank performance summary of ``ds``, dims ``(event_iloc, Rank)``, through ``proc``.

    ``proc`` is the scenario's post-processing object (it supplies ``_write_output`` and the model log). ``mode`` is
    the summary's own mode; the store is stamped with ``f"{mode}_by_rank"``, whose descriptors carry ``cell_methods``
    ``"time: sum"``. A module function and not a method, so the export's callers that stand in for ``proc`` need no
    second member.
    """
    start_time = time.time()
    fname_out.parent.mkdir(parents=True, exist_ok=True)
    by_rank = performance_summary_by_rank(ds)
    by_rank.attrs["units"] = "seconds"
    by_rank.attrs["notes"] = (
        "Per-rank cumulative cost: every performance column summed over the reported timesteps, one value per "
        "rank. It is the per-rank record beside the maximum-over-ranks summary, whose 'max' discards which rank "
        "paid. On a hotstart-resumed member the values are CUMULATIVE across every allocation, as in that "
        "summary. A column this member emitted for only SOME of its reporting steps reads NaN here, never a "
        "partial sum (the time reduction runs with skipna=False). The Rank axis is the union across the "
        "member's allocations, so a rank absent from an allocation is NaN for the steps it did not exist in."
    )
    proc._write_output(by_rank, fname_out, compression_level, verbose, mode=f"{mode}_by_rank")
    elapsed_s = time.time() - start_time
    proc.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)


# Content-addressed truncation boundary for out_tritonswmm/**/swmm/hydraulics.rpt.
#
# MEASURED, on two independently produced real coupled rpts (2026-08-17): every line
# swmm_output_parser needs -- Element Count, Flow Units, Flow Routing Continuity,
# Continuity Error (%), Flooding Loss, and the three summary tables -- precedes the FIRST
# `Node Time Series Results` line, and the ONLY needed marker after it is the trailer.
# Reference model: body starts at line 8,947 of 50,013 (82.1% is body). Synth model: line
# 267 of 28,537 (99.0% is body).
#
# The boundary is a SENTINEL, never a line/byte count, and that is load-bearing. The head
# scales with node/link COUNT, not with simulation length: 8,946 lines (~544 KB) on the
# reference model versus 266 (~17 KB) on the synth, a 34x spread. A fixed-size head would
# cut a summary table mid-table on a large model, and the parser would then read a PARTIAL
# table rather than fail -- an absent row is indistinguishable from a node that never
# flooded. Using the same sentinel _scan_metadata_and_summaries uses to find the body start
# (the body-start test in `_scan_metadata_and_summaries`) is what keeps head and parser from
# disagreeing.
_RPT_BODY_START_SENTINEL = "Node Time Series Results"
# The trailer is captured as a contiguous BLOCK from this sentinel to EOF, never as
# the single matching line. MEASURED on two real rpts (2026-08-17): both end
#     Analysis begun on:  ...
#     Analysis ended on:  ...
#     Total elapsed time: HH:MM:SS
# so a one-line trailer silently drops "Total elapsed time".
#
# RETAINED-REGION INVARIANT, and it is what makes the standalone-rpt reclaim need no
# consumer gate: every consumer of a truncated rpt reads only the HEAD, a SUMMARY
# TABLE, or this TRAILER BLOCK -- never the per-timestep body. The six-site census at
# HEAD d17c732 is
#   run_simulation.py:1007 (write target, not a read)
#   analysis.py:5168 -> retrieve_swmm_performance_stats_from_rpt (trailer; RAISES on absence)
#   sensitivity_benchmarking.py:1403 -> parse_total_elapsed (trailer)
#   workflow.py:3049 and :9121 (declared figure sources; provenance only)
#   swmm_output_parser.py:201-215 (the three summary tables, head region)
# Widening what the truncator drops REQUIRES re-running that census. The invariant is
# enforced by a test asserting both trailer readers succeed against truncator OUTPUT.
_RPT_TRAILER_SENTINEL = "Analysis ended on"
# The marker MUST NOT contain any parser sentinel, or truncation stops being idempotent (a
# second pass would find a body start that is not one) and _scan_metadata_and_summaries
# would classify the marker as a section. Guarded by
# test_truncation_marker_contains_no_parser_sentinel.
_RPT_TRUNCATION_MARKER = (
    "  ===  hhemt: {n_dropped} lines of per-timestep results were reclaimed by "
    "remove_after_processing. The report header, continuity tables and summary tables "
    "above, and the trailer below, are unmodified. This file is TRUNCATED, not deleted: it "
    "remains the coupled-run completion signal. Rebuilding the coupled SWMM summaries from "
    "raw is no longer possible; re-simulate instead.  ===\n"
)


def require_coupled_swmm_binary_output(rpt_path: Path) -> Path:
    """The coupled run's binary SWMM output beside its report, refusing when it is not on disk.

    The solver opens SWMM with a report and a binary output of the same stem (``hydraulics.rpt`` and
    ``hydraulics.out``). Every coupled series is read from the binary file, so a missing one is an error naming the
    file and the one setting that deletes it, ``remove_after_processing: raw_swmm_binaries``, which fires after the
    summaries are verified; it is never a silent drop of the series. The check runs before any store is written.
    """
    out_path = Path(rpt_path).with_suffix(".out")
    if not out_path.exists():
        raise ProcessingError(
            operation="_export_SWMM_outputs",
            filepath=out_path,
            reason=(
                f"the coupled SWMM binary output {out_path.name} is not on disk, and every coupled series is read "
                "from it. It is deleted by `remove_after_processing: raw_swmm_binaries`, which fires after the "
                "summaries are verified; a reprocess of a scenario whose binary output was reclaimed cannot rebuild "
                "its series and must re-simulate."
            ),
        )
    return out_path


def _writes_triton(key: str) -> bool:
    """Whether ``key`` names an adapter that reads a TRITON model.

    A grammar-invalid or unregistered value is not an adapter at all, so it reads nothing.
    This is what replaces every ``key in ("triton", "tritonswmm")`` in this module: the
    question is the adapter's declaration (its descriptor's declared groups), not a list of
    names written here (DR-3).
    """
    return registry.is_registered(key) and _triton_family.writes_triton_outputs(key)


def _writes_swmm(key: str) -> bool:
    """Whether ``key`` names an adapter that reads a SWMM model."""
    return registry.is_registered(key) and _swmm_family.writes_swmm_outputs(key)


def _is_coupled(key: str) -> bool:
    """Whether ``key``'s adapter accepts both the SWMM network and the surface products.

    ``Descriptor.is_coupled`` is DR-4's own derivation, so this is the seam's answer to
    "does this model couple a surface solver to a drainage network?", not a comparison with
    the one key that happens to couple today.
    """
    return registry.is_registered(key) and registry.descriptor(key).is_coupled


def _timeseries_store_attrs() -> dict[tuple[str, str], str]:
    """``(adapter key, store kind)`` -> the ``ScenarioPaths`` attribute holding that store.

    Derived from the declarations, so the prune reads the same attribute names every other
    reader does: a TRITON-reading adapter declares its gridded store, a SWMM-reading one its
    node and link stores.
    """
    out: dict[tuple[str, str], str] = {}
    for key in registry.keys():
        # A key that DECLARED no family of a kind contributes no store for it, and is never
        # routed into ``family_for`` (the seam's test double declares none and must not fail import).
        if _triton_family.declares(key):
            out[(key, "triton_gridded")] = _triton_family.family_for(key).series_attr
        if _swmm_family.declares(key):
            spec = _swmm_family.family_for(key)
            out[(key, "swmm_node")] = spec.node_series_attr
            out[(key, "swmm_link")] = spec.link_series_attr
    return out


def _timeseries_attrs_by_model() -> dict[str, tuple[str, ...]]:
    """Every per-scenario time-series store hhemt writes, by adapter key.

    The reclaim drop set: the paired complement of ``summary_paths``' summary attributes. It
    is built from the adapters' own declarations -- a TRITON-reading adapter lists its stores
    in ``_triton_family``, a SWMM-only one in ``_swmm_family`` -- so the set carries no key
    written here, and an adapter that adds a store adds it beside its key (DR-3).
    """
    out: dict[str, tuple[str, ...]] = {}
    for key in registry.keys():
        if _triton_family.declares(key):
            out[key] = _triton_family.family_for(key).series_attrs
        elif _swmm_family.declares(key):
            out[key] = _swmm_family.family_for(key).series_attrs
    return out


def _deferred_log_writes(method):
    """Run `method` inside `self.log.deferred_writes()` so every LogField.set() and
    add_sim_processing_entry() it performs collapses into ONE read-modify-write at exit.

    Each write is one rename of the log name, and exposure to the measured
    lookup-vs-rename mechanism is linear in renames. Batching at the METHOD boundary
    (not the whole runner pass) widens the crash window only to the method's own
    artifacts, whose processing_log entries a retry re-derives by re-exporting them --
    the same class of replay that a crash between an artifact write and its entry
    write already produced. If the method switches self.log mid-way (a model-type
    switch), writes to the NEW log are immediate; the deferral is bound to the log
    object at entry.
    """

    @functools.wraps(method)
    def _wrapped(self, *args, **kwargs):
        with self.log.deferred_writes():
            return method(self, *args, **kwargs)

    return _wrapped


class TRITONSWMM_sim_post_processing:
    def __init__(self, run: TRITONSWMM_run, model_log: TRITONSWMM_model_log | None = None) -> None:
        self._run = run
        self._scenario = run._scenario
        self._analysis = run._scenario._analysis
        self._system = run._scenario._system
        # Use provided model_log if given; otherwise activate a model-specific log on demand.
        self._model_log_override = model_log
        if model_log is not None:
            self.log = model_log
            # Infer model type from log file name (log_triton.json -> "triton")
            log_name = model_log.logfile.stem  # "log_triton"
            self._current_model_type: str = log_name.split("_")[1]  # type: ignore
        else:
            # Default to the first enabled model log; write methods will switch to the
            # requested model_type explicitly.
            default_model = self._run.model_types_enabled[0]
            self.log = self._scenario.get_log(default_model)
            self._current_model_type = default_model
        self.scen_paths = self._scenario.scen_paths

    def _set_active_model_log(self, model_type: str) -> None:
        """Set self.log to the appropriate model-specific log for this operation."""
        self._current_model_type = model_type
        if self._model_log_override is not None:
            self.log = self._model_log_override
        else:
            self.log = self._scenario.get_log(model_type)

    def _any_model_completed(self, enabled_models, reads) -> bool:
        """Whether any enabled adapter whose outputs ``reads`` selects completed this run.

        The base asked whether a NAMED model was enabled and had completed; the adaptation
        rule is the same predicate read through the seam: "the adapters that read the TRITON
        outputs" and "the adapters that read the SWMM outputs" are declarations, and a
        completed run is the scenario's own per-model-completion read.
        """
        return any(reads(key) and self._scenario.model_run_completed(key) for key in enabled_models)

    def _validate_path(self, path: Path | None, path_name: str) -> Path:
        """
        Validate that a path is not None. Fail fast with clear error message.

        Parameters
        ----------
        path : Path | None
            The path to validate
        path_name : str
            Description of the path for error message

        Returns
        -------
        Path
            The validated path

        Raises
        ------
        ValueError
            If path is None
        """
        if path is None:
            raise ValueError(
                f"{path_name} is None. This indicates a configuration error - "
                f"the required output path was not properly initialized. "
                f"Check that the appropriate model types are enabled in system config."
            )
        return path

    def _open_engine(self):
        processed_out_type = self._analysis.cfg_analysis.target_processed_output_type
        if processed_out_type == "zarr":
            return "zarr"
        elif processed_out_type == "nc":
            return "h5netcdf"

    def _open(self, f):
        if f.exists():
            open_kwargs = {
                "chunks": "auto",
                "engine": self._open_engine(),
                "decode_timedelta": False,
            }
            if open_kwargs["engine"] == "zarr":
                open_kwargs["consolidated"] = zarr_store_has_index(f)
            return xr.open_dataset(f, **open_kwargs)  # type: ignore
        else:
            raise ValueError(
                f"could not open file because it does not exist: {f}. Run method .write_timeseries_outputs() first."
            )

    @property
    def SWMM_node_timeseries(self):
        return self._open(self.scen_paths.output_tritonswmm_node_time_series)

    @property
    def SWMM_link_timeseries(self):
        return self._open(self.scen_paths.output_tritonswmm_link_time_series)

    @property
    def TRITON_timeseries(self):
        return self._open(self.scen_paths.output_tritonswmm_triton_timeseries)

    def _streaming_chunked_zarr_write(
        self,
        df_outputs,
        rds_dem,
        fname_out: Path,
        model_type: str,
        raw_out_type,
        comp_level: int,
        *,
        verbose: bool = False,
        override_clear_raw: "ClearRawValue | None" = None,
    ) -> None:
        """Stream TRITON binary outputs into flagged zarr chapter stores via batched
        appends, then publish them at ``fname_out`` in the configured output type: a
        chunked zarr store under ``zarr`` (``utils.merge_chapters_to_unified``), one
        NetCDF file under ``nc`` (``publish_chapters_to_netcdf``). Single-sites the
        load-chunk + flush-byte-cap logic shared by the TRITON-SWMM
        (model_type='tritonswmm') and TRITON-only (model_type='triton') timeseries
        paths. The two prior loops differed only in the model_type passed to
        latest_sim_date(); everything else was byte-identical."""
        # Chunked processing: size the in-memory load chunk
        from hhemt.utils import estimate_timesteps_per_chunk

        memory_budget_MiB = self._analysis.cfg_analysis.process_output_target_chunksize_mb
        flush_budget_MiB = self._analysis.cfg_analysis.process_append_batch_memory_budget_mb
        append_batch_timesteps = self._analysis.cfg_analysis.process_append_batch_timesteps
        # Per-timestep size (float64 H/QX/QY/MH). Computed once; reused by the
        # floor warning and the batch byte-cap below. The `* 8` encodes the
        # float64 storage width — the single site to revisit if storage is ever
        # downcast to float32.
        per_ts_MiB = (len(df_outputs.columns) * len(rds_dem.y) * len(rds_dem.x) * 8) / (1024**2)
        n_variables = len(df_outputs.columns)  # H, QX, QY, MH

        # An empty frame is the admitted "raw consumed, chapter set complete" resume
        # (`triton_raw_frame_or_raise` arm 2): no variable is left to load, so no chunk size
        # exists to estimate (the estimate divides by the variable count) and none is needed,
        # because the empty timestep list below falls through to the unconditional merge.
        chunk_size = (
            estimate_timesteps_per_chunk(
                rds_dem=rds_dem,
                n_variables=n_variables,
                memory_budget_MiB=memory_budget_MiB,
            )
            if n_variables
            else 1
        )
        # THE ON-DISK CHUNK GRID IS RESOLVED ONCE, HERE, AND REUSED BY EVERY CHAPTER.
        # Its inputs are the processed DEM's spatial extent and the stored dtype width,
        # both constant across this scenario by construction -- so every chapter of this
        # store declares the same grid, including the short final one and including a
        # chapter a LATER invocation writes on the resume path. It is deliberately NOT
        # derived from `chunk_size` or from any flush quantity above: those resolve from
        # the process rule's memory allocation and are constant within one invocation
        # only. See utils.resolve_chunk_grid for why the timestep count is not an input.
        _chunk_grid = resolve_chunk_grid(
            ny=len(rds_dem.y),
            nx=len(rds_dem.x),
            itemsize=4 if self._analysis.cfg_analysis.process_store_float32 else 8,
            override_t=self._analysis.cfg_analysis.process_timestep_chunk,
        )
        if chunk_size == 1 and n_variables:
            print(
                f"[Chunked Processing] WARNING: load chunk floored to 1 timestep "
                f"(per-timestep ~{per_ts_MiB:.1f} MiB > budget {memory_budget_MiB} MiB). "
                f"Append granularity decoupled via process_append_batch_timesteps="
                f"{append_batch_timesteps}; appends will batch regardless.",
                flush=True,
            )

        # Per-chapter publish (see utils.verify_and_flag_chapter). Each batch is its
        # OWN store plus a success flag; the unified store is merged at the end and
        # the chapters die only after ITS flag lands.
        #
        # THE RESUME PREDICATE IS A COORDINATE SET, NEVER A COUNT. Before the loop,
        # timestep_list drops every timestep a flagged chapter already covers
        # (covered_timesteps), which is correct whatever order those chapters were
        # written in; a count of published timesteps says how many are done, not which.
        _chapters = chapters_dir_for(fname_out)
        _scen_dir = self._scenario.scen_paths.sim_folder
        _chapters.mkdir(parents=True, exist_ok=True)
        reap_unflagged_chapters(_chapters, scenario_dir=_scen_dir)
        # Under either output type the flag is written only after the artifact at fname_out
        # is published complete (merge_chapters_to_unified for zarr,
        # publish_chapters_to_netcdf for nc), so returning here never skips a publish.
        if unified_flag_for(fname_out).exists():
            warnings.warn(
                f"{Path(fname_out).name} already carries its unified completion flag; "
                "skipping the CHAPTER WRITER only -- under zarr the caller still consolidates "
                "this store's metadata. Re-entering the writer would rebuild a chapter set "
                "from whatever raw files survived the per-chapter clear and republish a "
                "TRUNCATED store under a flag that still certifies it complete.",
                stacklevel=2,
            )
            return
        # Chapter-set build guard. Reuses provenance.py's
        # producing-stamp family: the same (sha, dirty) key append_stage_provenance
        # already writes, and the same refuse-with-declared-bypass shape
        # assert_plots_match_running_build already uses. Placed after the reap and
        # before the resume decision, which is the only point at which a mixed-build
        # merge is still preventable.
        #
        # THE BUILD IS RECORDED IN verify_and_flag_chapter, NOT HERE. An entry-site
        # record fires on every invocation that ENTERS this writer, including one that
        # writes ZERO chapters and raises below -- so the history would name a build
        # that contributed nothing, and the guard would then refuse a set every chapter
        # of which the running build wrote. Recording beside the flag write makes the
        # history the PROVENANCE of the chapters rather than a log of arrivals.
        from hhemt.provenance import assert_chapters_match_running_build

        assert_chapters_match_running_build(
            _chapters,
            declare_mixed_version_chapters=self._analysis.cfg_analysis.allow_mixed_version_chapters,
        )
        _done = completed_chapters(_chapters)
        _covered_ts = covered_timesteps(_chapters)
        _next_chapter = (max(_done) + 1) if _done else 0
        _freed_bytes = 0
        # THE PER-CHAPTER RAW CLEAR IS GATED ON analysis_config.clear_raw, exactly like
        # every other raw clear in this module. Resolved ONCE here and tested at both
        # flush sites, mirroring the per-model export methods, which resolve once and then
        # test per model. Without this the per-chapter clear would bypass the config and
        # the override_clear_raw escape hatch entirely.
        _clear_raw_ok = self._should_clear_raw_for_model(self._resolve_clear_raw(override_clear_raw), model_type)

        timestep_list = sorted(df_outputs.index.tolist())
        if _covered_ts:
            timestep_list = [t for t in timestep_list if t not in _covered_ts]
            print(
                f"[Chunked Processing] Resuming: {len(_done)} flagged chapter(s) cover "
                f"{len(_covered_ts)} timestep(s); {len(timestep_list)} remain.",
                flush=True,
            )
        total_timesteps = len(timestep_list)
        n_chunks = (total_timesteps + chunk_size - 1) // chunk_size

        if verbose:
            print(
                f"[Chunked Processing] Memory budget: {memory_budget_MiB} MiB",
                flush=True,
            )
            print(f"[Chunked Processing] Timesteps per chunk: {chunk_size}", flush=True)
            print(f"[Chunked Processing] Total timesteps: {total_timesteps}", flush=True)
            print(f"[Chunked Processing] Number of chunks: {n_chunks}", flush=True)

        # Process in chunks; accumulate into batches to decouple append
        # granularity from the in-memory load-chunk size.
        pending_chunks: list = []
        pending_timesteps = 0

        for chunk_idx, chunk_start in enumerate(range(0, total_timesteps, chunk_size)):
            chunk_end = min(chunk_start + chunk_size, total_timesteps)
            chunk_timesteps = timestep_list[chunk_start:chunk_end]

            if verbose:
                print(
                    f"[Chunked Processing] Processing chunk {chunk_idx + 1}/{n_chunks}: "
                    f"timesteps {chunk_start}-{chunk_end - 1} ({len(chunk_timesteps)} timesteps)",
                    flush=True,
                )

            # Load all variables for this chunk's timesteps
            lst_ds_vars_chunk = []
            for varname in df_outputs.columns:
                files = df_outputs[varname]
                lst_ds_timesteps = []

                for tstep_min in chunk_timesteps:
                    f = files[tstep_min]
                    # FAIL-CLOSED. The frame came from triton_raw_frame_or_raise, which refuses a
                    # ragged frame, so every variable has a file at every listed timestep and a
                    # file that vanished between listing and read is a
                    # genuine anomaly. Skipping it produces a chapter with this variable absent
                    # at this timestep, written and FLAGGED complete (verify_and_flag_chapter is
                    # per-variable blind). No guard in this consumer may continue past a missing
                    # per-variable cell; the only admissible response is a loud refusal.
                    if not f.exists():
                        raise ProcessingError(
                            "chapter build (raw output file missing between listing and read)",
                            filepath=f,
                            reason=(
                                f"variable {varname!r} at timestep={tstep_min} was listed by "
                                "return_fpath_wlevels but does not exist at read time. Refusing to "
                                "skip it: a skipped cell yields a silently-incomplete flagged chapter."
                            ),
                        )

                    ds_triton_output = load_triton_output_w_xarray(rds_dem, f, varname, raw_out_type)
                    lst_ds_timesteps.append(ds_triton_output)

                # Given that non-ragged frame and the refusal above, the loop either appended every
                # member of chunk_timesteps or raised, so the loaded set IS chunk_timesteps by
                # construction: no second stat loop, no value guard, and no `continue` --
                # a skip that drops a whole variable is a worse survivor than the index guard
                # this change removed, because it produces a flagged chapter missing that
                # variable at every timestep of the chunk.
                ds_var_chunk = xr.concat(lst_ds_timesteps, dim="timestep")
                ds_var_chunk = ds_var_chunk.assign_coords(timestep=chunk_timesteps)
                lst_ds_vars_chunk.append(ds_var_chunk)

                # Clear per-variable temporaries
                del lst_ds_timesteps
                gc.collect()

            ds_chunk = xr.merge(lst_ds_vars_chunk)
            pending_chunks.append(ds_chunk)
            pending_timesteps += ds_chunk.sizes["timestep"]

            # Flush one zarr append per batch: trigger on the timestep count OR the
            # byte cap process_append_batch_memory_budget_mb (flush_budget_MiB), so the
            # pending buffer stays bounded. pending_bytes_MiB reuses the hoisted
            # per_ts_MiB so the float64-width assumption stays single-sited.
            pending_bytes_MiB = pending_timesteps * per_ts_MiB
            if pending_timesteps >= append_batch_timesteps or pending_bytes_MiB >= flush_budget_MiB:
                ds_batch = xr.concat(pending_chunks, dim="timestep") if len(pending_chunks) > 1 else pending_chunks[0]
                _n = ds_batch.sizes["timestep"]
                _ts = list(ds_batch["timestep"].values)
                _store = chapter_store_for(_chapters, _next_chapter)
                _flag = chapter_flag_for(_chapters, _next_chapter)
                encoding = return_dic_zarr_encodings(
                    ds_batch,
                    comp_level,
                    store_float32=self._analysis.cfg_analysis.process_store_float32,
                    chunk_grid=_chunk_grid,
                )
                ds_batch.attrs["sim_date"] = self._scenario.latest_sim_date(model_type=model_type, astype="str")
                ds_batch.attrs["output_creation_date"] = current_datetime_string()
                ds_batch.attrs = convert_datetime_to_str(ds_batch.attrs)
                stamp_timestep_coordinate(ds_batch)
                write_zarr(ds_batch, _store, chunks=None, encoding=encoding)
                verify_and_flag_chapter(_store, _flag, _n)
                if _clear_raw_ok:
                    _freed_bytes += clear_raw_for_timesteps(
                        df_outputs, _ts, scenario_dir=self._scenario.scen_paths.sim_folder
                    )
                _next_chapter += 1
                del ds_batch
                pending_chunks = []
                pending_timesteps = 0

            # Explicit cleanup
            del ds_chunk, lst_ds_vars_chunk
            gc.collect()

        # Flush any remaining pending timesteps (final partial batch)
        if pending_chunks:
            ds_batch = xr.concat(pending_chunks, dim="timestep") if len(pending_chunks) > 1 else pending_chunks[0]
            _n = ds_batch.sizes["timestep"]
            _ts = list(ds_batch["timestep"].values)
            _store = chapter_store_for(_chapters, _next_chapter)
            _flag = chapter_flag_for(_chapters, _next_chapter)
            encoding = return_dic_zarr_encodings(
                ds_batch,
                comp_level,
                store_float32=self._analysis.cfg_analysis.process_store_float32,
                chunk_grid=_chunk_grid,
            )
            ds_batch.attrs["sim_date"] = self._scenario.latest_sim_date(model_type=model_type, astype="str")
            ds_batch.attrs["output_creation_date"] = current_datetime_string()
            ds_batch.attrs = convert_datetime_to_str(ds_batch.attrs)
            stamp_timestep_coordinate(ds_batch)
            write_zarr(ds_batch, _store, chunks=None, encoding=encoding)
            verify_and_flag_chapter(_store, _flag, _n)
            if _clear_raw_ok:
                _freed_bytes += clear_raw_for_timesteps(
                    df_outputs, _ts, scenario_dir=self._scenario.scen_paths.sim_folder
                )
            _next_chapter += 1
            del ds_batch
            pending_chunks = []

        if self._analysis.cfg_analysis.target_processed_output_type == "nc":
            publish_chapters_to_netcdf(_chapters, fname_out, scenario_dir=_scen_dir, compression_level=comp_level)
        else:
            merge_chapters_to_unified(_chapters, fname_out, scenario_dir=_scen_dir)
        if _freed_bytes:
            print(f"[Chunked Processing] Reclaimed {_freed_bytes} raw byte(s) across chapters.", flush=True)

    def write_timeseries_outputs(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        model_type: str | None = None,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        if model_type is None:
            raise ValueError(
                "model_type parameter is required. "
                "Specify which model type to process: 'triton', 'tritonswmm', or 'swmm'"
            )
        self._set_active_model_log(model_type)

        scen = self._scenario
        enabled_models = self._run.model_types_enabled

        # Each arm's precondition asks the ENABLED ADAPTERS that write that arm, through the
        # seam, whether one of them completed -- never a list of names written here (DR-3).
        if which in {"TRITON", "both"} and not self._any_model_completed(enabled_models, _writes_triton):
            raise RuntimeError(
                f"TRITON simulation not completed. Check model log files in {self._scenario.scen_paths.logs_dir}"
            )
        if which in {"SWMM", "both"} and not self._any_model_completed(enabled_models, _writes_swmm):
            raise RuntimeError(
                f"SWMM simulation not completed. Check model log files in {self._scenario.scen_paths.logs_dir}"
            )
        print(f"Processing run results for scenario {scen.event_iloc}", flush=True)

        # The coupling-diagnostics capture files are ingested FIRST, before any export that can reclaim raw output
        # and before the SWMM node store attaches the per-node path-3 account from the ingested store. A toggle that
        # is on while its file is absent is refused here (rule 1 of the capture design), not later. A COUPLED adapter
        # writes all the captures, which is what its descriptor declares; a TRITON-only adapter writes the three
        # surface captures.
        if _is_coupled(model_type) and which in {"TRITON", "SWMM", "both"}:
            self._export_coupling_diagnostics(comp_level=compression_level, verbose=verbose)
        elif _writes_triton(model_type) and which in {"TRITON", "both"}:
            self._export_coupling_diagnostics(comp_level=compression_level, verbose=verbose, coupled=False)

        # Performance time series processing: only a TRITON-reading adapter writes these files.
        if which in {"TRITON", "both"} and _writes_triton(model_type):
            getattr(self, _triton_family.family_for(model_type).performance_method)(
                comp_level=compression_level,
                verbose=verbose,
            )

        # TRITON outputs processing: the adapter declares which reader exports its raw outputs.
        if (which == "both") or (which == "TRITON"):
            if _writes_triton(model_type):
                getattr(self, _triton_family.family_for(model_type).export_method)(
                    override_clear_raw=override_clear_raw,
                    verbose=verbose,
                    comp_level=compression_level,
                )

            print(
                f"Processed TRITON outputs for scenario {scen.event_iloc}",
                flush=True,
            )
        # SWMM outputs processing: one reader, and the adapter declares the stores it fills.
        if (which == "both") or (which == "SWMM"):
            if _writes_swmm(model_type):
                self._export_SWMM_outputs(
                    model=model_type,
                    override_clear_raw=override_clear_raw,
                    verbose=verbose,
                    comp_level=compression_level,
                )
                note = _swmm_family.family_for(model_type).output_note
                print(
                    f"Processed {note} outputs for scenario {scen.event_iloc}",
                    flush=True,
                )

    def _create_subprocess_timeseries_processing_launcher(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        """
        Create a launcher function that runs timeseries processing in a subprocess.

        This isolates the processing to a separate process, avoiding potential
        conflicts when processing multiple scenarios' outputs concurrently.

        Parameters
        ----------
        which : Literal["TRITON", "SWMM", "both"]
            Which outputs to process
        override_clear_raw : ClearRawValue | None
            Runtime override for ``cfg_analysis.clear_raw``. None reads the
            YAML-resolved value; a concrete value overrides for this invocation.
        verbose : bool
            If True, print progress messages
        compression_level : int
            Compression level for output files (0-9)

        Returns
        -------
        callable
            A launcher function that executes the subprocess
        """
        event_iloc = self._scenario.event_iloc
        processing_logfile = self.log.logfile.parent / f"timeseries_processing_{event_iloc}.log"

        # Build command - always use direct Python execution (no srun)
        cmd = [
            f"{self._analysis._python_executable}",
            "-m",
            "hhemt.process_timeseries_runner",
            "--event-iloc",
            str(event_iloc),
            "--analysis-config",
            str(self._analysis.analysis_config_yaml),
            "--system-config",
            str(self._system.system_config_yaml),
            "--which",
            str(which),
            "--compression-level",
            str(compression_level),
        ]

        if override_clear_raw is not None:
            cmd.extend(["--override-clear-raw", json.dumps(override_clear_raw)])

        def launcher():
            """Execute timeseries processing in a subprocess."""
            if verbose:
                print(
                    f"[Scenario {event_iloc}] Launching subprocess: {' '.join(cmd)}",
                    flush=True,
                )

            # Use tee logging to write to both file and stdout
            proc = run_subprocess_with_tee(
                cmd=cmd,
                logfile=processing_logfile,
                env=None,  # Uses os.environ by default
                echo_to_stdout=True,
            )

            rc = proc.returncode

            if verbose:
                if rc == 0:
                    print(
                        f"[Scenario {event_iloc}] Subprocess completed successfully",
                        flush=True,
                    )
                else:
                    print(
                        f"[Scenario {event_iloc}] Subprocess failed with return code {rc}",
                        flush=True,
                    )

        return launcher

    def _export_TRITONSWMM_performance_tseries(
        self,
        comp_level: int = 5,
        verbose: bool = True,
    ):
        fname_out = self._validate_path(
            self.scen_paths.output_tritonswmm_performance_timeseries,
            "output_tritonswmm_performance_timeseries",
        )
        # Get performance directory for TRITON-SWMM coupled model
        perf_dir = self.scen_paths.out_tritonswmm / "performance" if self.scen_paths.out_tritonswmm else None
        self._export_performance_tseries(
            fname_out=fname_out,
            performance_dir=perf_dir,
            comp_level=comp_level,
            verbose=verbose,
            log_field=self.log.performance_timeseries_written,
            # `_tseries`-SUFFIXED, and the suffix is what keeps the summary's `cell_methods`
            # off this artifact. The series has collapsed NEITHER `timestep` nor `Rank`,
            # so the reduction string the summary carries would mislabel it. Not a
            # `processing_analysis._MODE_CONFIG` key, because the per-rank series is never
            # consolidated; it reaches only `cf_conventions._CF_VARIABLE_OVERRIDES_BY_MODE`.
            mode="tritonswmm_performance_tseries",
        )
        return

    def _export_TRITON_only_performance_tseries(
        self,
        comp_level: int = 5,
        verbose: bool = True,
    ):
        self._export_triton_surface_performance_tseries("triton", comp_level=comp_level, verbose=verbose)

    def _export_TRITON_loose_performance_tseries(
        self,
        comp_level: int = 5,
        verbose: bool = True,
    ):
        self._export_triton_surface_performance_tseries("tritonloose", comp_level=comp_level, verbose=verbose)

    def _export_triton_surface_performance_tseries(
        self,
        key: str,
        *,
        comp_level: int = 5,
        verbose: bool = True,
    ):
        """The per-rank performance series of a surface-only TRITON adapter ``key``, named by its record (DR-6)."""
        family = _triton_family.family_for(key)
        fname_out = self._validate_path(
            getattr(self.scen_paths, family.performance_attr),
            family.performance_attr,
        )
        # Get performance directory for the TRITON-only model
        raw_out_dir = getattr(self.scen_paths, family.raw_out_dir_attr)
        perf_dir = raw_out_dir / "performance" if raw_out_dir else None
        self._export_performance_tseries(
            fname_out=fname_out,
            performance_dir=perf_dir,
            comp_level=comp_level,
            verbose=verbose,
            log_field=self.log.performance_timeseries_written,
            # `_tseries`-SUFFIXED -- see the coupled sibling above for why.
            mode=f"{family.mode}_performance_tseries",
        )
        return

    @_deferred_log_writes
    def _export_performance_tseries(
        self,
        fname_out: Path,
        performance_dir: Path | None,
        comp_level: int,
        verbose: bool,
        log_field,
        mode: str,
    ):
        # A series store deleted after its slice was read back from the `performance/timeseries` branch counts as
        # written, as the other cleared series stores do. Deliberately NOT the processing record alone: a forced
        # re-run clears that record, and the raw performance files that `clear_raw` removes are then parsed again
        # (or the parse fails) for a store whose slice the tree already holds.
        if self._consolidated_timeseries_cleared("performance") or self._already_written(fname_out):
            if verbose:
                print(f"{fname_out.name} already written. Not overwriting.")
            # PLACEMENT CONSTRAINT: this reconciliation MUST stay ABOVE the branch
            # terminator below it. Every other `.set()` for this marker sits BELOW an
            # `_already_written` branch, so on the skip pass -- the only pass an
            # already-latched scenario ever takes again -- a set placed lower is
            # unreachable. `is not None`, never bare truthiness: LogField defines no
            # __bool__, and this reconciliation's whole job is the None -> True transition a
            # value-based __bool__ would silently block.
            if log_field is not None:
                log_field.set(True)
            return

        start_time = time.time()

        # Fail fast if performance directory is not configured
        if performance_dir is None:
            raise ValueError(
                "Performance directory not configured. This indicates a configuration error. "
                "Check that the model type is enabled and output paths are properly set."
            )

        # Fail fast if performance directory doesn't exist
        if not performance_dir.exists():
            raise FileNotFoundError(
                f"Performance directory {performance_dir} does not exist. "
                "Ensure the simulation completed successfully and wrote outputs to the expected location."
            )

        reporting_interval = self._analysis.cfg_analysis.TRITON_reporting_timestep_s
        min_per_tstep = reporting_interval / 60
        # Delegate parsing + per-rank diff aggregation to the module-level helper so
        # the V0008 migration and the regression test share one source of truth.
        # The helper raises FileNotFoundError if no performance{N}.txt files match.
        # The ledger the corrected aggregator joins on. `self.log` IS the
        # TRITONSWMM_model_log for the active model type (bound in __init__ /
        # _set_active_model_log), so no plumbing is needed -- the exporter has always
        # held it. Logs written before this field existed coalesce None -> [] (no claimed
        # resumes).
        _resume_steps = list(self.log.resume_reporting_tsteps.get() or [])
        ds = _aggregate_perf_tseries(performance_dir, min_per_tstep=min_per_tstep, resume_steps=_resume_steps)

        event_iloc = self._scenario.event_iloc
        ds = ds.assign_coords(coords=dict(event_iloc=event_iloc))
        ds = ds.expand_dims("event_iloc")
        # THE SITE-1 RECORD. Assigned HERE, in the caller, and not at the detection site:
        # `event_iloc` does not exist until the two lines above, so a coord written inside
        # `_aggregate_perf_tseries` would be SCALAR by construction -- the one shape
        # measured to fail under every reading of the across-member concat. Immediately
        # after expand_dims is the first moment the dimensioned form is available, and it
        # is before `_write_output`, so the record reaches disk on the per-scenario store
        # and from there rides the summary reduction (which reduces over timestep and
        # Rank, leaving an event_iloc coord intact) into the consolidated tree.
        ds = stamp_perf_column_set(ds)

        self._write_output(ds, fname_out, comp_level, verbose, mode=mode)

        elapsed_s = time.time() - start_time
        self.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)
        log_field.set(True)
        return

    @property
    def TRITONSWMM_performance_tseries(self):
        return self._open(self.scen_paths.output_tritonswmm_performance_timeseries)

    @property
    def TRITONSWMM_performance_summary(self):
        return self._open(self.scen_paths.output_tritonswmm_performance_summary)

    @property
    def TRITON_only_performance_tseries(self):
        return self._open(self.scen_paths.output_triton_only_performance_timeseries)

    @property
    def TRITON_only_performance_summary(self):
        return self._open(self.scen_paths.output_triton_only_performance_summary)

    @property
    def TRITON_loose_performance_tseries(self):
        return self._open(self.scen_paths.output_tritonloose_performance_timeseries)

    @property
    def TRITON_loose_performance_summary(self):
        return self._open(self.scen_paths.output_tritonloose_performance_summary)

    def _export_TRITONSWMM_performance_summary(
        self,
        compression_level: int = 5,
        verbose: bool = True,
    ):
        fname_out = self._validate_path(
            self.scen_paths.output_tritonswmm_performance_summary,
            "output_tritonswmm_performance_summary",
        )
        self._export_performance_summary(
            ds=self.TRITONSWMM_performance_tseries,
            fname_out=fname_out,
            compression_level=compression_level,
            verbose=verbose,
            log_field=self.log.performance_summary_written,
            mode="tritonswmm_performance",
            verify_present=True,
        )
        return

    def _export_TRITON_only_performance_summary(
        self,
        compression_level: int = 5,
        verbose: bool = True,
    ):
        self._export_triton_surface_performance_summary("triton", compression_level=compression_level, verbose=verbose)

    def _export_TRITON_loose_performance_summary(
        self,
        compression_level: int = 5,
        verbose: bool = True,
    ):
        self._export_triton_surface_performance_summary(
            "tritonloose", compression_level=compression_level, verbose=verbose
        )

    def _export_triton_surface_performance_summary(
        self,
        key: str,
        *,
        compression_level: int = 5,
        verbose: bool = True,
    ):
        """The per-scenario performance summary of a surface-only TRITON adapter ``key`` (DR-6)."""
        family = _triton_family.family_for(key)
        fname_out = self._validate_path(
            getattr(self.scen_paths, family.performance_summary_attr),
            family.performance_summary_attr,
        )
        self._export_performance_summary(
            ds=self._open(getattr(self.scen_paths, family.performance_attr)),
            fname_out=fname_out,
            compression_level=compression_level,
            verbose=verbose,
            log_field=self.log.performance_summary_written,
            mode=f"{family.mode}_performance",
            verify_present=True,
        )
        return

    @_deferred_log_writes
    def _export_performance_summary(
        self,
        ds: xr.Dataset,
        fname_out: Path,
        compression_level: int,
        verbose: bool,
        log_field,
        mode: str,
        *,
        verify_present: bool,
    ):
        start_time = time.time()
        by_rank_out = performance_summary_by_rank_store_path(fname_out)
        by_rank_written = self._already_written(by_rank_out) and self._summary_usable(by_rank_out)
        # KEYWORD-ONLY WITH NO DEFAULT, deliberately: `fname_out` is a PARAMETER, so this
        # function cannot self-identify its artifact class, and a default in EITHER
        # direction relocates the hazard instead of closing it. Omission is a TypeError at
        # the call site; the class decision is made where the class is known.
        if self._already_written(fname_out) and (not verify_present or self._summary_usable(fname_out)):
            if verbose:
                print(f"{fname_out.name} already written. Not overwriting.")
            # PLACEMENT CONSTRAINT: this reconciliation MUST stay ABOVE the branch
            # terminator below it. Every other `.set()` for this marker sits BELOW an
            # `_already_written` branch, so on the skip pass a set placed lower is
            # unreachable. The skip pass is taken only by a scenario latched in the log
            # whose performance summary is also usable (the `_summary_usable` conjunct on
            # the `if` above); one latched in the log with the summary absent reads False
            # above and takes the BUILD pass, where this marker is set truthfully.
            # `is not None`, never bare truthiness: LogField defines no __bool__, and this
            # reconciliation's whole job is the None -> True transition a value-based
            # __bool__ would silently block.
            if log_field is not None:
                log_field.set(True)
            if not by_rank_written:
                # The summary was written before the per-rank summary existed (or by a run that stopped between the
                # two); the series it reduces is passed in, so the per-rank store is written on this pass too.
                _write_performance_summary_by_rank(self, ds, by_rank_out, compression_level, verbose, mode)
            return

        # The per-rank summary is written for every TRITON-bearing model and has no option (DR-19): under
        # `remove_after_processing` naming `timeseries` the per-rank series exists nowhere once it is cleared, and
        # this store is then the only per-rank record. Written before the maximum-over-ranks summary, which is
        # unchanged.
        if not by_rank_written:
            _write_performance_summary_by_rank(self, ds, by_rank_out, compression_level, verbose, mode)

        # `skipna=False` ON THE TIME SUM IS THE WHOLE OF THE FIX, and its ASYMMETRY with the
        # Rank max is load-bearing rather than an oversight.
        #
        # WHAT IT REPAIRS. `_aggregate_perf_tseries`'s `pd.concat` OUTER-joins and NaN-fills
        # any column an allocation never emitted, so a member that spanned a solver rebuild
        # carries a column present for only SOME of its reporting steps. Under xarray's
        # default `skipna=True` that column does not reduce to NaN -- it reduces to a FINITE,
        # UNDERSTATED number, which is then written to the summary store, published to the
        # consolidated tree, and read back as an ordinary float. The one consumer that raises
        # on a non-finite read (`report_renderers/sensitivity_benchmarking.py`) therefore
        # cannot fire on it at any width of `_WALLCLOCK_SAFE_COLS`, because the value arrives
        # finite. Measured on a member emitting SWMM_STEP for 2 of 4 reporting steps: 2.0
        # under the default, NaN under this form, against a truthful Total of 4.0 in both.
        #
        # WHY NOT ALSO ON THE RANK MAX, which is the symmetric-looking form and is WRONG.
        # `deltas.to_xarray()` pads the rank axis when the allocations did not all run the
        # same rank count -- ranks present in one allocation and absent from another become
        # NaN for the timesteps they did not exist in, which is a reshape artefact and not a
        # data defect. Measured on a 2-rank then 4-rank member: `skipna=False` on BOTH
        # reductions turns the HEADLINE `Total` into NaN, which the non-finite raise above
        # would then convert into a hard render failure on a sound member. With the max left
        # at its default, that same case reduces `Total` to 4.0 (correct, from the ranks that
        # ran throughout) while a genuinely short COLUMN is NaN at EVERY rank -- the outer
        # join adds the column to the whole allocation frame, so all ranks are short together
        # -- and an all-NaN slice maxes to NaN with no warning. The discrimination this needs
        # therefore comes from the time axis alone.
        #
        # A WHOLLY-ABSENT COLUMN STAYS DISTINGUISHABLE and is not touched by this: it has no
        # entry in `ds` at all, so it is absent from the summary rather than NaN in it. The
        # two cases must not collapse into one another, and under this form they do not.
        # `keepdims=True` RETAINS `Rank` AS A SIZE-ONE DIMENSION, and it is the carrier for
        # this reduction's CF `cell_methods` domain rather than a formatting preference.
        # CF-1.13 section 7.3 admits a cell_methods name only if it is "a dimension of the
        # variable, a scalar coordinate variable, a valid standard name, or the word `area`",
        # and section 7.3.2 states that a size-one dimension "may be the result of
        # 'collapsing' an axis" and that retaining it is what enables "documentation of the
        # method (through the cell_methods attribute)". Fully collapsing the axis leaves
        # `Rank: maximum` naming nothing, so `cf_conventions._PERF_SUMMARY_CELL_METHODS`
        # would be inadmissible the moment it were stamped.
        #
        # THAT PREMISE IS ABOUT ONE PAIR AND THE CONCLUSION DRAWN FROM IT WAS ABOUT THE WHOLE
        # CONSTANT, which is the one step it overshoots -- the same premise-to-conclusion
        # widening the sibling recording at `cf_conventions.py:251` repairs, and the fifth and
        # last site in the tree to record it. Section 7.3 defines the attribute as "a list of
        # blank-separated words of the form name: method", so admissibility is PER PAIR, and the
        # constant is now the TWO-pair `"time: sum Rank: maximum"`. Fully collapsing the axis
        # therefore invalidates the `Rank:` pair ALONE: the `time:` pair is admitted by section
        # 7.3.4's standard-name class, whose licensing condition is the ABSENCE of a time axis on
        # this artifact, so it survives the collapse untouched -- and would survive it even if
        # `Rank` were the only axis there was. The premise above is RETAINED unedited because it
        # re-measures true of the pair it names; only the scope of its conclusion is new, and the
        # reason to state it is that a reader who takes the constant as the unit concludes that
        # retaining `Rank` is what makes ANY annotation possible here, which is false and would
        # make the retained axis look load-bearing for a pair that does not depend on it.
        #
        # WHY A RETAINED DIMENSION AND NOT A SCALAR COORDINATE, which the same CF sentence
        # also permits and which is the smaller-looking change. A scalar was measured to fail
        # twice. It documents a collapsed domain of ONE rank, which is true of a selection and
        # false of a maximum over N -- and false again for every column whose own winning rank
        # differs, which is most of them. And a DIFFERING scalar does not survive: at the real
        # consolidation concat (`processing_analysis.py`, `dim="event_iloc"`) it is promoted to
        # `ndim=1, dims=("event_iloc",)` -- measured -- which is none of CF's four admissible
        # names, so the annotation would resolve in this store and STOP resolving in the
        # consolidated product a reader is actually given. The retained DIMENSION was measured
        # surviving that same concat as a dimension: `("event_iloc", "Rank")`, with
        # `"Rank" in tree.dims` True.
        #
        # NO CONSUMER MOVES, measured rather than assumed. `keepdims` changes only the shape,
        # never a value, and both readers of these columns reduce through `.item()`, which
        # accepts a shape-(1,) array identically to a 0-d one: `analysis._perf_row_from_
        # dataset` does `float(ds[v].values.item())` per member, and
        # `report_renderers/sensitivity_benchmarking._scalar_at_event` does
        # `float(da.sel(event_iloc=...).values.item())` on the consolidated node. Both were
        # run against the post-change shape and returned the pre-change value.
        #
        # THE COHERENT AND `min` FAMILIES BELOW STAY 0-d, deliberately. `<Col>_coherent` is a
        # SELECTION at one named rank, not a reduction over the axis, so it must not sit on an
        # axis whose whole meaning is "this domain was collapsed by a method" -- and the
        # coherent rank id is carried by `coherent_rank` as its own scalar that no
        # cell_methods string names. `<Col>_min` IS a reduction over the same domain and could
        # share the axis, but its descriptor is not supplied in this change, and a retained
        # axis with no documented method is worse than no axis at all.
        _summed = ds.sum(dim="timestep", skipna=False)
        ds = _summed.max(dim="Rank", keepdims=True)

        # THE RANK-COHERENT AND MIN FAMILIES, plus the two scalars that name the selection.
        # DUPLICATED, DELIBERATELY, in the module-level `_aggregate_perf_summary` -- see the
        # note at that site for why the two are not one call. The full rationale lives HERE
        # and is not restated there, so the two cannot drift as prose.
        #
        # WHAT THEY REPAIR. `max` is applied PER VARIABLE, so a sum of per-column maxima is
        # not the cost of ANY single rank. Measured over the 52-store non-fixture corpus, the
        # published children overshoot their own `Simulation` parent by 17.17 % to 40.80 % of
        # `Total`, because no one rank attains the maximum of every child. The coherent family
        # reads every column at the ONE rank that attains `max(Total)`, so on that row the
        # children close the level. The published names are untouched and NO PUBLISHED FIGURE
        # MOVES: `Total` at `argmax(Total)` IS `max(Total)` identically, not approximately, and
        # measured on the 40.80 % member both read 3.521. `min` is the cheapest sufficient
        # dispersion statistic -- with `max` and `min` present the imbalance ratio, the spread
        # and a bound on the coherent value are all derivable, whereas a `mean(Rank)` would
        # answer none of those and would re-admit the quantity V0008 exists to have removed.
        #
        # WHY THESE ARE STORED AND NOT COMPUTED ON READ. They are a re-reduction of the
        # per-rank `*_perf_tseries` store, which is absent from the consolidated tier entirely
        # and is deletable at the per-scenario tier by configured policy -- `remove_after_
        # processing` names "timeseries" as the class that drops it, and "all" selects it too.
        # That reclaim fires only AFTER this summary is verified present, so writing the family
        # here is the last moment at which it is recoverable at all.
        #
        # WHY THE SELECTOR STAYS AT THE DEFAULT `skipna`, which is the opposite of the
        # symmetric-LOOKING form. The `skipna=False` above is on the TIME SUM, not on the rank
        # reduction, and the block above argues that asymmetry. Forcing `skipna=False` onto this
        # selector is MEASURED WRONG: on a partial-NaN rank axis it returns the index of a NaN
        # rank (measured 1 against a correct 2), which would read the WHOLE coherent row at a
        # rank the selector did not choose and publish it as coherent. The default is what makes
        # this selector symmetric with the `max` it sits beside.
        #
        # WHY THE ALL-NaN CASE IS GUARDED RATHER THAN LEFT TO RAISE. `argmax` raises
        # `ValueError: All-NaN slice encountered` exactly where the sibling `max` degrades to
        # NaN, so an unguarded selector would convert an architecturally-permitted input -- a
        # genuinely short COLUMN, NaN at every rank, which the block above measures as real --
        # into a hard failure in a production export path. `_selectable` is False only in that
        # case; masking on it degrades the whole family to the same graceful NaN `max` produces,
        # and it also discards the arbitrary rank `fillna` picks, so no column is ever read at a
        # rank that was not chosen. `coherent_rank` is float rather than integer precisely so
        # that degradation is representable: a NaN there says "no rank was selectable", where an
        # integer sentinel would assert a selection that did not happen.
        #
        # WHY THE SELECTION IS A MASK-AND-REDUCE RATHER THAN `isel(Rank=...)`. Vectorized `isel`
        # with a lazy indexer raises `IndexError: vindex does not support indexing with dask
        # objects` on the zarr-backed input THIS site receives, while the numpy-backed input the
        # module-level sibling receives accepts it -- so `isel` would work at one of the two
        # duplicated sites and fail at the other, which is exactly the drift the duplication
        # already risks. The mask form is identical on both and stays lazy.
        #
        # THE ANCHOR GUARD. `Total` is the selector's anchor, so with it absent there is no
        # coherent rank to name. The family is then SKIPPED, not faked -- the same "absence is
        # absence, never zero" convention the paragraph above states for a wholly-absent column.
        if "Total" in _summed.data_vars:
            _rank_pos = xr.DataArray(np.arange(_summed.sizes["Rank"]), dims="Rank")
            _selectable = _summed["Total"].notnull().any(dim="Rank")
            _chosen = _rank_pos == _summed["Total"].fillna(-np.inf).argmax(dim="Rank")
            _coherent = _summed.where(_chosen).max(dim="Rank")
            for _name in _summed.data_vars:
                ds[f"{_name}_coherent"] = _coherent[_name].where(_selectable)
                ds[f"{_name}_min"] = _summed[_name].min(dim="Rank")
            ds["coherent_rank"] = _summed["Rank"].where(_chosen).max(dim="Rank").where(_selectable)
            ds["n_ranks"] = xr.full_like(_selectable, _summed.sizes["Rank"], dtype="int64")

        ds.attrs["units"] = "seconds"
        ds.attrs["notes"] = (
            "Per-column slowest-rank cumulative cost. 'Total' / 'Simulation' / 'Init' "
            "equal wallclock elapsed from triton.exe start through final checkpoint "
            "barrier (TRITON synchronizes ranks before every checkpoint per "
            "triton.h:2151-2162). On a hotstart-resumed sim these columns are the "
            "CUMULATIVE wallclock across every allocation, because _aggregate_perf_tseries "
            "concatenates all preserved performance{N}.txt checkpoints and applies the "
            "reset boundaries named by the model log's resume_reporting_tsteps ledger "
            "(never inferred from the data); "
            "they are therefore NOT the final-allocation-only figure that the SLURM "
            "Elapsed field reports. Category columns ('Compute','MPI','IO','SWMM',"
            "'Resize','Other') are upper bounds on the per-category contribution "
            "to wallclock — slowest-rank category cost, NOT per-rank means. "
            "'SWMM' decomposes into 'SWMM_XFER' + 'SWMM_MPI' + 'SWMM_STEP' + "
            "'SWMM_OTHER', which close the level exactly on each emitted PER-RANK "
            "row; that identity does NOT survive this reduction, because max() is "
            "applied PER VARIABLE and each column's max may come from a different "
            "rank. That is what the rank-COHERENT family beside these columns is for: "
            "every '<Col>_coherent' is that column read at the SINGLE rank attaining "
            "max(Total), named on 'coherent_rank', so on that one row the children DO "
            "close their level. 'Total_coherent' equals 'Total' identically rather than "
            "approximately, so no figure keyed on the published names moves. '<Col>_min' "
            "is the same column's minimum over ranks, which with the max present makes the "
            "imbalance ratio and the spread derivable. 'n_ranks' is the LENGTH of this "
            "member's rank axis, which for a member whose allocations ran different rank "
            "counts is the UNION across them and therefore exceeds any single allocation's "
            "count. A 'coherent_rank' of NaN means no rank was selectable because Total was "
            "short at every rank, and the whole coherent family is NaN with it. "
            "'SWMM_MPI' is the coupling's gather/scatter and is part of "
            "'SWMM', NOT part of the top-level 'MPI' column, which times TRITON's "
            "own halo exchange; the two are siblings at different levels and must "
            "not be summed. 'SWMM_STEP' is nonzero on rank 0 only (its bracket sits "
            "inside the solver's rank-0 guard), so for that one column max(Rank) is "
            "exact rather than an upper bound — but NOT purely the solve: the bracket "
            "also spans its local/global remaps and the per-timestep append to the "
            "exchange-replay side-file. The rank-0-onlyness, the remaps and the "
            "included write are all properties of the current coupling architecture, "
            "not of the quantity. "
            "Absence is reported two different ways and they mean different things. A "
            "column this member never emitted AT ALL has no entry in this dataset -- it is "
            "absent here, not zero. A column this member emitted for only SOME of its "
            "reporting steps -- which is what a member spanning a solver rebuild across its "
            "own allocations produces -- reads NaN here, never a partial sum: the time "
            "reduction runs with skipna=False precisely so a partly-emitted column cannot "
            "present as a finite, understated total. Which case applies is recorded per "
            "member on the perf_column_set_across_allocations coordinate."
        )
        self._write_output(ds, fname_out, compression_level, verbose, mode=mode)
        elapsed_s = time.time() - start_time
        self.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)
        log_field.set(True)
        return

    @staticmethod
    def _store_holds_observation_series(store: Path) -> bool:
        """Whether the per-scenario gridded store at ``store`` already carries the observation variables."""
        if Path(store).suffix == ".zarr":
            import zarr

            group = zarr.open_group(str(store), mode="r")
            return all(name in group for name in OBSERVATION_SERIES_FILES)
        with xr.open_dataset(store, engine="h5netcdf") as ds:
            return all(name in ds.data_vars for name in OBSERVATION_SERIES_FILES)

    def _export_observation_series(self, model_type: str, fname_out: Path) -> None:
        """Write this scenario's observation-point series into its gridded series store as three more variables.

        Applies only when the system config sets ``observation_points``. The text files TRITON wrote under
        ``{out_dir}/series/`` become ``point_flood_depth``, ``point_unit_discharge_x`` and ``point_unit_discharge_y`` on
        ``(point_elapsed_s, obs_point)``, whose time label is ``k * interval`` for an uninterrupted file and, after a
        resume, the restart time plus ``j * interval`` (``nominal_observation_times``), in the EXISTING per-scenario
        store of the same model: no new kind of store is created, and the consolidation reads them from here into the
        analysis tree. The point identity (id, x, y, and the DEM row and column by TRITON's own formula) comes from
        the system's point file, whose row order is the column order of the text files.

        Idempotent: a store that already holds the variables is left alone, so the skip pass of a scenario already
        written returns here without touching the raw text, which ``clear_raw`` may have removed. A store that is
        absent (deleted after its slice was consolidated) is skipped for the same reason. A store that lacks the
        variables with no ``series/`` directory beside it was written for a run that did not print observations, and
        that is refused by name rather than read as an empty series.
        """
        points_file = getattr(self._system.cfg_system, "observation_points", None)
        store = Path(fname_out)
        if points_file is None or not store.exists() or self._store_holds_observation_series(store):
            return
        from hhemt.adapters._triton_family import read_triton_grid_header
        from hhemt.triton_cfg import observation_cell, parse_observation_points
        from hhemt.utils import append_zarr, deferred_consolidation

        out_dir = getattr(self.scen_paths, _triton_family.family_for(model_type).raw_out_dir_attr)
        series_dir = Path(out_dir) / OBSERVATION_SERIES_DIR if out_dir is not None else None
        if series_dir is None or not series_dir.is_dir():
            raise ProcessingError(
                "write the observation series",
                store,
                f"the system config sets observation_points but {store.name} holds no point series and "
                f"{series_dir} does not exist, so this scenario's run did not print observations; re-run the "
                "scenario with the points set",
            )
        points, problems = parse_observation_points(Path(points_file).read_text(encoding="utf-8-sig"))
        if problems:
            raise ProcessingError("write the observation series", Path(points_file), "; ".join(problems))
        header = read_triton_grid_header(self._system.sys_paths.dem_processed)
        cells = [observation_cell(p, header) for p in points]
        cfg = self._analysis.cfg_analysis
        interval_s = float(cfg.TRITON_observation_interval_s or cfg.TRITON_reporting_timestep_s)
        start, end = self._scenario._resolve_event_window()
        duration_s = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()
        ds = build_observation_dataset(series_dir, points, cells, interval_s=interval_s, duration_s=duration_s)
        apply_cf_attributes(ds, "observation_series")
        if store.suffix == ".zarr":
            with deferred_consolidation(store):
                append_zarr(ds, store, group=None, consolidate=False, mode="a")
        else:
            ds.to_netcdf(store, mode="a", engine="h5netcdf")

    @_deferred_log_writes
    def _export_TRITONSWMM_TRITON_outputs(
        self,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """Process TRITON outputs from TRITON-SWMM coupled model."""
        resolved_clear_raw = self._resolve_clear_raw(override_clear_raw)
        fname_out = self._validate_path(
            self.scen_paths.output_tritonswmm_triton_timeseries,
            "output_tritonswmm_triton_timeseries",
        )
        # A cleared store has had its `.done` flag and its `.chapters` removed with it, so the chapter writer's own
        # "already carries its unified completion flag" return no longer protects it: re-entering the writer would
        # rebuild a store from whatever raw files survived the per-chapter clear and publish it truncated. The
        # cleared record, read first, is what keeps a resume out of the writer.
        if self._consolidated_timeseries_cleared("triton") or self._already_written(fname_out):
            if verbose:
                print(f"{fname_out.name} already written. Not overwriting.")
            # PLACEMENT CONSTRAINT: this reconciliation MUST stay ABOVE the branch
            # terminator below it. Every other `.set()` for this marker sits BELOW an
            # `_already_written` branch, so on the skip pass -- the only pass an
            # already-latched scenario ever takes again -- a set placed lower is
            # unreachable. `is not None`, never bare truthiness: LogField defines no
            # __bool__, and this reconciliation's whole job is the None -> True transition a
            # value-based __bool__ would silently block.
            if self.log.TRITON_timeseries_written is not None:
                self.log.TRITON_timeseries_written.set(True)
            # The observation series join the store BEFORE the raw reclaim below removes their text files.
            self._export_observation_series("tritonswmm", fname_out)
            if self._should_clear_raw_for_model(resolved_clear_raw, "tritonswmm"):
                self._clear_raw_outputs("tritonswmm")
            return

        raw_out_type = self._analysis.cfg_analysis.TRITON_raw_output_type
        fldr_out_triton = self._run.raw_triton_output_dir(model_type="tritonswmm")

        reporting_interval = self._analysis.cfg_analysis.TRITON_reporting_timestep_s
        rds_dem = self._system.processed_dem_rds

        start_time = time.time()

        # Get output files
        df_outputs = triton_raw_frame_or_raise(
            fldr_out_triton, reporting_interval, model_label="the TRITON-SWMM coupled model", fname_out=fname_out
        )

        self._streaming_chunked_zarr_write(
            df_outputs,
            rds_dem,
            fname_out,
            model_type="tritonswmm",
            raw_out_type=raw_out_type,
            comp_level=comp_level,
            verbose=verbose,
            override_clear_raw=override_clear_raw,
        )
        self._export_observation_series("tritonswmm", fname_out)

        # Consolidated metadata belongs to a zarr STORE. Under nc the writer published a
        # NetCDF file at fname_out, and zarr.consolidate_metadata would raise on it.
        if self._analysis.cfg_analysis.target_processed_output_type == "zarr":
            if verbose:
                print("[Chunked Processing] Consolidating zarr metadata", flush=True)
            consolidate_zarr_store(fname_out)

        if verbose:
            print(f"[Chunked Processing] Complete: {fname_out.name}", flush=True)

        elapsed_s = time.time() - start_time
        self.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)

        # Mark timeseries as written
        if self.log.TRITON_timeseries_written is not None:
            self.log.TRITON_timeseries_written.set(True)

        if self._should_clear_raw_for_model(resolved_clear_raw, "tritonswmm"):
            self._clear_raw_outputs("tritonswmm")
        return

    def _export_TRITON_only_outputs(
        self,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """Process TRITON-only model outputs (no SWMM coupling)."""
        self._export_triton_surface_outputs(
            "triton", override_clear_raw=override_clear_raw, verbose=verbose, comp_level=comp_level
        )

    def _export_TRITON_loose_outputs(
        self,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """Process the loose TRITON model's outputs: the TRITON-only reader over the ``tritonloose`` family record."""
        self._export_triton_surface_outputs(
            "tritonloose", override_clear_raw=override_clear_raw, verbose=verbose, comp_level=comp_level
        )

    @_deferred_log_writes
    def _export_triton_surface_outputs(
        self,
        key: str,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """Process the outputs of a surface-only TRITON adapter ``key``, named by its ``TritonFamily`` record (DR-6)."""
        family = _triton_family.family_for(key)
        resolved_clear_raw = self._resolve_clear_raw(override_clear_raw)
        fname_out = self._validate_path(
            getattr(self.scen_paths, family.series_attr),
            family.series_attr,
        )

        # A cleared store has had its `.done` flag and its `.chapters` removed with it, so the chapter writer's own
        # "already carries its unified completion flag" return no longer protects it: re-entering the writer would
        # rebuild a store from whatever raw files survived the per-chapter clear and publish it truncated. The
        # cleared record, read first, is what keeps a resume out of the writer.
        if self._consolidated_timeseries_cleared("triton") or self._already_written(fname_out):
            if verbose:
                print(f"{fname_out.name} already written. Not overwriting.")
            # PLACEMENT CONSTRAINT: this reconciliation MUST stay ABOVE the branch
            # terminator below it. Every other `.set()` for this marker sits BELOW an
            # `_already_written` branch, so on the skip pass -- the only pass an
            # already-latched scenario ever takes again -- a set placed lower is
            # unreachable. `is not None`, never bare truthiness: LogField defines no
            # __bool__, and this reconciliation's whole job is the None -> True transition a
            # value-based __bool__ would silently block.
            if self.log.TRITON_timeseries_written is not None:
                self.log.TRITON_timeseries_written.set(True)
            # The observation series join the store BEFORE the raw reclaim below removes their text files.
            self._export_observation_series(key, fname_out)
            if self._should_clear_raw_for_model(resolved_clear_raw, key):
                self._clear_raw_outputs(key)
            return

        raw_out_type = self._analysis.cfg_analysis.TRITON_raw_output_type
        raw_out_dir = getattr(self._scenario.scen_paths, family.raw_out_dir_attr)
        if raw_out_dir is None:
            raise FileNotFoundError(
                f"{family.raw_out_dir_attr} path is None. "
                f"Ensure {family.summary_note} model is enabled in system config."
            )
        fldr_out_triton = raw_out_dir / raw_out_type

        reporting_interval = self._analysis.cfg_analysis.TRITON_reporting_timestep_s
        rds_dem = self._system.processed_dem_rds

        start_time = time.time()

        # Get output files
        df_outputs = triton_raw_frame_or_raise(
            fldr_out_triton,
            reporting_interval,
            model_label=f"the {family.summary_note} model",
            fname_out=fname_out,
        )

        self._streaming_chunked_zarr_write(
            df_outputs,
            rds_dem,
            fname_out,
            model_type=key,
            raw_out_type=raw_out_type,
            comp_level=comp_level,
            verbose=verbose,
            override_clear_raw=override_clear_raw,
        )
        self._export_observation_series(key, fname_out)

        # Consolidated metadata belongs to a zarr STORE. Under nc the writer published a
        # NetCDF file at fname_out, and zarr.consolidate_metadata would raise on it.
        if self._analysis.cfg_analysis.target_processed_output_type == "zarr":
            if verbose:
                print("[Chunked Processing] Consolidating zarr metadata", flush=True)
            consolidate_zarr_store(fname_out)

        if verbose:
            print(f"[Chunked Processing] Complete: {fname_out.name}", flush=True)

        elapsed_s = time.time() - start_time
        self.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)

        # Mark timeseries as written
        if self.log.TRITON_timeseries_written is not None:
            self.log.TRITON_timeseries_written.set(True)

        if self._should_clear_raw_for_model(resolved_clear_raw, key):
            self._clear_raw_outputs(key)
        return

    def _export_TRITON_outputs(
        self,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """
        Router method: Process TRITON outputs for all enabled model types.

        Dispatches to model-specific processing methods based on which models are enabled.
        """
        enabled_models = self._run.model_types_enabled

        # One pass per ENABLED TRITON-reading adapter, in registration order, each driving the
        # reader its own declaration names (DR-3).
        readers = [
            _triton_family.family_for(key).export_method
            for key in registry.keys()
            if key in enabled_models and _writes_triton(key)
        ]
        for reader in readers:
            getattr(self, reader)(
                override_clear_raw=override_clear_raw,
                verbose=verbose,
                comp_level=comp_level,
            )

    @_deferred_log_writes
    def _export_SWMM_outputs(
        self,
        model: str,
        *,
        override_clear_raw: ClearRawValue | None = None,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        resolved_clear_raw = self._resolve_clear_raw(override_clear_raw)
        start_time = time.time()
        # What this adapter reads and writes is its SWMM-family declaration (DR-3): the four
        # stores, the model file, the report and the binary output. The two arms the base
        # spelled are one shape, so nothing here compares the key.
        spec = _swmm_family.family_for(model)
        f_out_nodes = self._validate_path(getattr(self.scen_paths, spec.node_series_attr), spec.node_series_attr)
        f_out_links = self._validate_path(getattr(self.scen_paths, spec.link_series_attr), spec.link_series_attr)
        f_inp = getattr(self.scen_paths, spec.inp_attr)
        if spec.binary_attr is None:
            rpt_path = getattr(self.scen_paths, spec.rpt_attr)
            if rpt_path is None:
                raise FileNotFoundError(
                    "Cannot find SWMM output file from TRITON-SWMM coupled run in "
                    f"{rpt_path}. "
                    "Ensure the TRITON-SWMM simulation completed successfully."
                )
            # The coupled series are read from the binary output the solver writes beside the report (same stem,
            # `.out`); the report supplies the summary tables only. Refused HERE, before any store is written.
            swmm_timeseries_result_file = require_coupled_swmm_binary_output(rpt_path)
        else:
            swmm_timeseries_result_file = getattr(self.scen_paths, spec.binary_attr)

        nodes_already_written = self._swmm_node_outputs_processed(model)
        links_already_written = self._swmm_link_outputs_processed(model)
        # The standalone SWMM model also stores its six system series (flood and water-balance quantities, D19). A
        # model that declares no system store writes none, so for it the system arm counts as written.
        f_out_system = (
            self._validate_path(getattr(self.scen_paths, spec.system_series_attr), spec.system_series_attr)
            if spec.system_series_attr is not None
            else None
        )
        system_already_written = f_out_system is None or self._swmm_system_outputs_processed()

        if nodes_already_written and links_already_written and system_already_written:
            if verbose:
                print(f"{f_out_nodes.name} and {f_out_links.name} already written. Not overwriting.")
            if self._should_clear_raw_for_model(resolved_clear_raw, model):
                self._clear_raw_outputs(model)
            return

        ds_nodes, ds_links = retrieve_SWMM_outputs_as_datasets(
            f_inp,
            swmm_timeseries_result_file,
            family=model,
        )
        if _is_coupled(model) and "pollutant" in ds_nodes.dims:
            # Identical text for every event, so it survives consolidation's drop_conflicts rule.
            ds_nodes.attrs["swmm_quality_limitation"] = SWMM_QUALITY_LIMITATION
            ds_links.attrs["swmm_quality_limitation"] = SWMM_QUALITY_LIMITATION
            # The same withholding the summaries get: these stores carry S2, S3, S5, S8, S9 (nodes) and
            # S6 (links) as SWMM printed them, and the timeseries consolidation publishes them.
            ds_nodes = self._apply_quality_stats_rule(ds_nodes, model)
            ds_links = self._apply_quality_stats_rule(ds_links, model)
        if _is_coupled(model) and not nodes_already_written:
            ds_nodes = self._attach_coupling_outputs(ds_nodes, f_inp)
        node_mode = spec.node_mode
        link_mode = spec.link_mode
        # WRITE NODES
        if nodes_already_written:
            if verbose:
                print(f"{f_out_nodes.name} already written. Not overwriting.")
        else:
            elapsed_s = time.time() - start_time
            self._write_output(ds_nodes, f_out_nodes, comp_level, verbose, mode=node_mode)
            self.log.add_sim_processing_entry(f_out_nodes, get_file_size_MiB(f_out_nodes), elapsed_s, True)
        # WRITE LINKS
        if links_already_written:
            if verbose:
                print(f"{f_out_links.name} already written. Not overwriting.")
        else:
            elapsed_s = time.time() - start_time
            self._write_output(ds_links, f_out_links, comp_level, verbose, mode=link_mode)
            self.log.add_sim_processing_entry(
                f_out_links,
                get_file_size_MiB(f_out_links),
                elapsed_s,
                True,
                notes="links are written after nodes so time elapsed reflecs writing both link AND node time series",
            )
        # WRITE SYSTEM SERIES (standalone SWMM only)
        if f_out_system is not None:
            if system_already_written:
                if verbose:
                    print(f"{f_out_system.name} already written. Not overwriting.")
            else:
                ds_system = return_system_time_series_results_from_outfile(swmm_timeseries_result_file)
                elapsed_s = time.time() - start_time
                self._write_output(ds_system, f_out_system, comp_level, verbose, mode="swmm_only_system")
                self.log.add_sim_processing_entry(f_out_system, get_file_size_MiB(f_out_system), elapsed_s, True)
                del ds_system
        # Mark timeseries as written (set both node and link flags)
        if self.log.SWMM_node_timeseries_written is not None:
            self.log.SWMM_node_timeseries_written.set(True)
        if self.log.SWMM_link_timeseries_written is not None:
            self.log.SWMM_link_timeseries_written.set(True)

        # Explicit garbage collection after large dataset operations
        del ds_nodes, ds_links
        gc.collect()

        if self._should_clear_raw_for_model(resolved_clear_raw, model):
            self._clear_raw_outputs(model)
        return

    @staticmethod
    def _resolve_producing_stamp() -> tuple[str, str]:
        """Resolve the ``(producing_git_sha, producing_semver)`` stamp for the running toolkit.

        sha: the toolkit git sha via the provenance layer (``running_identity().sha[:12]``,
        or ``"unknown"`` when ``running_identity()`` refuses, as for a wheel install or a
        checkout git cannot read; a dirty checkout still resolves to its COMMITTED sha),
        the SAME source that feeds the render-bundle ``toolkit_git_sha``.
        semver: ``provenance._describe_version()``, a PEP-440 version derived from
        ``git describe`` (``{tag}+{N}.g{sha}``); without git it composes the pin with
        the identity sha, returns the bare pin for a wheel install, and returns
        ``"0+unknown"`` when the installed version cannot be read. Called once per write; both values
        are process-stable for a given checkout, so re-producing at the same
        checkout yields byte-identical stamps.
        """
        from hhemt.provenance import _toolkit_git_sha

        producing_sha = _toolkit_git_sha()
        # Not `importlib.metadata.version("hhemt")`, which returns the STATIC pyproject
        # pin "0.1.0" that commits do not update, so it cannot tell two builds apart.
        # `_describe_version` derives {tag}+{N}.g{sha} from `git describe`, which does,
        # and is recomputable from an archived sha alone. It never raises; without git
        # it falls back as its own docstring states (the bare pin on a wheel install).
        from hhemt.provenance import _describe_version

        producing_version = _describe_version()
        return producing_sha, producing_version

    def _write_output(
        self,
        ds: xr.Dataset | xr.DataArray,
        f_out: Path,
        compression_level: int,
        verbose: bool,
        mode: str,
    ):
        processed_out_type = self._analysis.cfg_analysis.target_processed_output_type

        if isinstance(ds, xr.Dataset):
            apply_cf_attributes(ds, mode)

        # Bake the producing git-sha + semver into the FLAT
        # per-scenario summary as per-event_iloc COORDINATES. They MUST land here
        # (capture time), NOT post-concat like event_id, so a later reprocess that
        # does not re-run this scenario reads its OLD stamp and yields the divergent
        # {event_iloc -> stamp} vector for free. Object-dtype (VLenUTF8), no index —
        # parallel to event_id. This is the single model-agnostic write choke point,
        # so this one attach covers triton / tritonswmm / swmm per-scenario summaries.
        if isinstance(ds, xr.Dataset) and "event_iloc" in ds.dims:
            producing_sha, producing_version = self._resolve_producing_stamp()
            ds = ds.assign_coords(
                hhemt_producing_sha=("event_iloc", [producing_sha]),
                hhemt_producing_version=("event_iloc", [producing_version]),
            )

        ds.attrs["sim_date"] = self._scenario.latest_sim_date(model_type=self._current_model_type, astype="str")
        ds.attrs["output_creation_date"] = current_datetime_string()
        # noqa below: these two are the surviving PRODUCERS of a disabled provenance-
        # stamping feature. Every consumer is commented out immediately after this block
        # and each commented line REFERENCES these names, so deleting the producers would
        # make that block un-restorable. Retained deliberately rather than removed.
        paths_attr = paths_to_strings(  # noqa: F841
            self._analysis._dict_of_all_sim_files(self._scenario.event_iloc)
        )
        config_attr = paths_to_strings(  # noqa: F841
            {
                "system": self._system.cfg_system.model_dump(),
                "analysis": self._analysis.cfg_analysis.model_dump(),
            }
        )

        # paths_attr = convert_datetime_to_str(paths_attr)
        # config_attr = convert_datetime_to_str(config_attr)

        # ds.attrs["paths"] = json.dumps(paths_attr, default=str)
        # ds.attrs["configuration"] = json.dumps(config_attr, default=str)

        # Convert any datetime objects in attributes to ISO format strings
        # to ensure JSON serializability when writing to zarr
        ds.attrs = convert_datetime_to_str(ds.attrs)

        if processed_out_type == "nc":
            write_zarr_then_netcdf(ds, f_out, compression_level)
        else:
            write_zarr(ds, f_out, compression_level)
        if verbose:
            print(f"finished writing {f_out}")

        return

    def _summary_usable(self, f_out) -> bool:
        """Gates 2+3 of the exit gate, applied at ENTRY: path present AND store OPENABLE.

        A zarr store is a DIRECTORY, so ``Path.exists()`` is True for an empty one and for
        a mid-stream-crashed write; only opening the store discriminates. Mirrors
        ``process_timeseries_runner``'s reclaim gate (parts 2 and 3 of 3). Called ONLY on
        the SUMMARY classes, whose store the consolidation may delete after reading its
        slice back: such a store is absent by design and stands on its model log's ``done``
        clearing record, where the reclaimable timeseries classes keep the log-only gate.
        """
        try:
            if f_out is None:
                return False
            if self._summary_cleared_done(f_out):
                return True
            if not Path(f_out).exists():
                return False
            self._open(f_out).load()
            return True
        except Exception:  # noqa: BLE001 -- any failure to open disqualifies the skip
            return False

    def _summary_cleared_done(self, f_out) -> bool:
        """Whether the model log records this summary store as cleared and ``done``.

        The consolidation deletes a per-scenario summary store once every ``summary`` slice of the scenario was read
        back equal from the consolidated tree, and records the stems it deleted in
        ``consolidated_summaries_cleared`` (``pending`` written before the delete, ``done`` after). A store a ``done``
        record names is held by the branch: absent from the scenario by design, never missing, so it reads as written.
        """
        field = getattr(self.log, "consolidated_summaries_cleared", None)
        record = parse_summary_clearing_record(None if field is None else field.get())
        if record is None or record["state"] != "done":
            return False
        return Path(f_out).stem in record["stems"]

    def _already_written(self, f_out) -> bool:
        """Checks the per-model log to determine whether the file was
        previously written successfully.

        This gate is the runner-subprocess-level idempotency primitive. It
        serves three roles:

        - Crash recovery: a worker that dies between writing the zarr and
          the success-flag-touch leaves no log entry; the next runner
          pass re-writes cleanly.
        - Idempotent Snakemake re-fire: rules re-fired by upstream mtime
          drift skip already-completed outputs.
        - Force-rerun integration: ``Analysis._apply_force_rerun`` clears
          the per-model log's ``processing_log.outputs`` dict for
          targeted scenarios BEFORE Snakemake re-plans the DAG, so this
          gate naturally returns False for force-rerun targets.

        The gate is NOT user-toggleable — the retired rule-shell overwrite
        toggle (legacy ``--overwrite-outputs-if-already-created`` flag)
        has been replaced end-to-end by the force-rerun architecture.
        """
        proc_log = self.log.processing_log.outputs
        already_written = False
        if f_out.name in proc_log.keys():
            if proc_log[f_out.name].success is True:
                already_written = True
        return already_written

    @property
    def TRITON_outputs_processed(self) -> bool:
        """Check if TRITON outputs processed for current model log.

        A gridded series store deleted after its slice was read back from its family's ``triton/timeseries`` branch
        counts as processed, for the coupled model and the TRITON-only model alike (the log read is the model's
        own): the deletion is the consolidation's doing, not a missing output.
        """
        if self._consolidated_timeseries_cleared("triton"):
            return True
        if self.log.TRITON_timeseries_written is not None:
            return bool(self.log.TRITON_timeseries_written.get())
        return False

    @property
    def raw_TRITON_outputs_cleared(self) -> bool:
        if self.log.raw_TRITON_outputs_cleared is not None:
            return bool(self.log.raw_TRITON_outputs_cleared.get())
        return False

    @property
    def raw_SWMM_outputs_cleared(self) -> bool:
        if self.log.raw_SWMM_outputs_cleared is not None:
            return bool(self.log.raw_SWMM_outputs_cleared.get())
        return False

    # Obsolete properties removed - with model-specific logs, these cross-model checks don't apply
    # Properties like TRITONSWMM_performance_timeseries_written and TRITON_only_performance_timeseries_written
    # tried to set fields that don't exist in the new TRITONSWMM_model_log structure.
    # Each model log now uses standard field names (performance_timeseries_written, etc.)

    @property
    def SWMM_outputs_processed(self):
        """Check if SWMM outputs processed for current model log."""
        node_ok = self.log.SWMM_node_timeseries_written and bool(self.log.SWMM_node_timeseries_written.get())
        link_ok = self.log.SWMM_link_timeseries_written and bool(self.log.SWMM_link_timeseries_written.get())
        return node_ok and link_ok

    def _consolidated_timeseries_cleared(
        self, kind: Literal["node", "link", "triton", "system", "performance"]
    ) -> bool:
        """Whether this scenario's ``kind`` time-series store was deleted after its slice was read back.

        True only on the model log's own record (``consolidated_{kind}_timeseries_cleared``), written by the
        consolidation after the read-back passed. A store that is merely absent reads False. The log is the one
        of the model this object processes, so the record is read for the coupled, the SWMM-only and the
        TRITON-only family alike. ``performance`` is the per-rank performance series of either TRITON model.
        """
        field = getattr(self.log, f"consolidated_{kind}_timeseries_cleared", None)
        return bool(field is not None and field.get())

    def _swmm_link_outputs_processed(self, model: str) -> bool:
        if self._consolidated_timeseries_cleared("link"):
            # Cleared on purpose, after its slice was verified in the `timeseries` branch of analysis_datatree.zarr:
            # processed, never re-derived. Read for every family: the log is the model's own.
            return True
        attr = _swmm_family.family_for(model).link_series_attr
        swmm_links = self._already_written(getattr(self.scen_paths, attr))
        # With model-specific logs, just set the single field
        if self.log.SWMM_link_timeseries_written is not None:
            self.log.SWMM_link_timeseries_written.set(swmm_links)
        return swmm_links

    def _swmm_system_outputs_processed(self) -> bool:
        """Whether the standalone SWMM model's system series store is written, or was cleared after consolidation.

        A store deleted after its slice was read back from ``swmm_only/system/timeseries`` counts as processed, as the
        node and link stores do; the log read is the standalone model's own.
        """
        if self._consolidated_timeseries_cleared("system"):
            return True
        return self._already_written(self.scen_paths.output_swmm_only_system_time_series)

    def _swmm_node_outputs_processed(self, model: str) -> bool:
        if self._consolidated_timeseries_cleared("node"):
            return True
        attr = _swmm_family.family_for(model).node_series_attr
        swmm_nodes = self._already_written(getattr(self.scen_paths, attr))
        # With model-specific logs, just set the single field
        if self.log.SWMM_node_timeseries_written is not None:
            self.log.SWMM_node_timeseries_written.set(swmm_nodes)
        return swmm_nodes

    @_deferred_log_writes
    def _clear_raw_outputs(self, model_type: str) -> None:
        """Delete raw model outputs for the named model type.

        Semantics:

        - For ``"tritonswmm"`` or ``"triton"``: under ``out_tritonswmm/`` or
          ``out_triton/``, delete every subdirectory whose name is in
          ``_CLEAR_RAW_DELETE_SUBDIRS`` (``H/``, ``QX/``, ``QY/``, ``MH/``,
          ``bin/``, ``cfg/``, ``performance/``). Every other child — top-level
          files such as ``performance.txt`` / ``log.out`` and any subdirectory
          not in the allowlist — is preserved. The coupled-SWMM
          ``hydraulics.rpt`` (at ``out_tritonswmm/swmm/hydraulics.rpt``)
          therefore survives because its parent ``swmm/`` is not in the
          allowlist; no explicit preserve carve-out is required. It is one
          level below ``out_tritonswmm/``, not a top-level file.
        - For ``"swmm"``: delete ``self.scen_paths.swmm_full_out_file`` (the
          standalone-SWMM binary ``.out`` file). The standalone-SWMM ``.rpt``
          is preserved automatically — no enumeration of ``out_swmm/`` is
          performed.

        WHEN it may fire: callers MUST gate the invocation so it only fires after
        the final allocation completes, because an earlier call deletes inputs a
        later allocation's processing still needs (see Raises).

        Raises:
            RuntimeError: when invoked while the owning analysis is still
                mid-multi-allocation (``analysis_log.multi_allocation_in_progress``
                is True). Deleting raw outputs before the final allocation strips
                the pre-resume ``performance{N}.txt`` checkpoints that the V0008
                ``_aggregate_perf_tseries`` aggregator concatenates, silently
                corrupting cumulative-wallclock metrics. A defense-in-depth backstop
                for the caller-side gating above.
        """
        # Defense-in-depth runtime guard: refuse a
        # raw-output delete while the analysis is mid-multi-allocation. The field
        # is unset (None) on legacy logs and on single-allocation runs -> coalesce
        # to not-in-progress, so the guard fires ONLY when an active multi-allocation
        # workflow explicitly set it True and has not yet cleared it post-consolidation.
        _mip = getattr(self._analysis.log, "multi_allocation_in_progress", None)
        if _mip is not None and _mip.get() is True:
            raise RuntimeError(
                f"_clear_raw_outputs(model_type={model_type!r}) invoked while the "
                "analysis is mid-multi-allocation (multi_allocation_in_progress=True). "
                "This is forbidden because removing pre-resume performance{N}.txt "
                "checkpoints would corrupt the V0008 per-checkpoint wallclock "
                "aggregation. Clearing is only safe "
                "after the final-allocation consolidation succeeds and clears the flag."
            )

        from hhemt.du_sentinels import delete_and_account

        if _writes_triton(model_type):
            # Every adapter that reads a TRITON model writes its raw output under the directory
            # its family declares; the coupled one additionally holds SWMM's side-files.
            out_dir = getattr(self.scen_paths, _triton_family.family_for(model_type).raw_out_dir_attr)
            if out_dir is None or not out_dir.exists():
                return
            _targets = [c for c in out_dir.iterdir() if c.is_dir() and c.name in _CLEAR_RAW_DELETE_SUBDIRS]
            delete_and_account(_targets, scope_dir=self.scen_paths.sim_folder, scope="scenario")
            # Reclaim the coupled-SWMM exchange-replay side-file: it is dead weight
            # once the FINAL allocation is done (this method is guarded against a
            # mid-multi-allocation invocation above) and grows unbounded in sim length if
            # retained. Coupled adapters only — a surface-only tree has no swmm/ subtree.
            # While the exchange flux is configured, the side-file is the only source of
            # `coupling_exchange_flow` and is read when the SWMM node store is written; `write_timeseries_outputs`
            # runs the TRITON export (which calls this method) BEFORE the SWMM export, so reclaiming here would
            # delete it unread. The call that ends `_export_SWMM_outputs` reclaims it once the store exists.
            if _is_coupled(model_type) and not (
                self._coupling_exchange_flow_on() and not self._swmm_node_outputs_processed(model_type)
            ):
                self._reclaim_exchange_replay_sidefiles()
            # Per-model log bookkeeping: model logs carry both
            # raw_TRITON_outputs_cleared and raw_SWMM_outputs_cleared (for the coupled case). The cleanup has
            # "completed per design" once it returns, even when the design
            # intentionally preserves swmm/ + hydraulics.rpt under the coupled model.
            if getattr(self.log, "raw_TRITON_outputs_cleared", None):
                self.log.raw_TRITON_outputs_cleared.set(True)
            if _is_coupled(model_type) and getattr(self.log, "raw_SWMM_outputs_cleared", None):
                self.log.raw_SWMM_outputs_cleared.set(True)
        elif _writes_swmm(model_type):
            spec = _swmm_family.family_for(model_type)
            out_file = getattr(self.scen_paths, spec.binary_attr) if spec.binary_attr is not None else None
            if out_file is not None and Path(out_file).exists():
                delete_and_account([Path(out_file)], scope_dir=self.scen_paths.sim_folder, scope="scenario")
            if getattr(self.log, "raw_SWMM_outputs_cleared", None):
                self.log.raw_SWMM_outputs_cleared.set(True)
        else:
            raise ValueError(f"Unknown model_type for _clear_raw_outputs: {model_type!r}")

    def _coupling_exchange_flow_on(self) -> bool:
        """Whether ``toggle_coupling_exchange_flow`` is on for this analysis.

        Read through ``getattr`` with a False fallback, deliberately: ``_clear_raw_outputs`` is driven
        directly by unit tests against a minimal ``_analysis`` stub that carries no ``cfg_analysis``, and a
        strict read would fail every one of them on a toggle they never set. A real analysis always has the
        field (it is a declared pydantic field, default False), so the fallback is reachable only from such
        a stub. Not established: that no other caller passes an ``_analysis`` without ``cfg_analysis``.
        """
        cfg = getattr(self._analysis, "cfg_analysis", None)
        return bool(getattr(cfg, "toggle_coupling_exchange_flow", False))

    def _attach_coupling_outputs(self, ds_nodes: xr.Dataset, f_inp: Path) -> xr.Dataset:
        """Add the coupling-node flag, and when configured the exchange flux, to the coupled node dataset.

        ``is_coupling_node`` (int8 on ``node_id``) is always added: 1 where the node is a line of the
        scenario's ``coupling_nodes.txt``, else 0. When ``toggle_coupling_exchange_flow`` is on, the
        solver's exchange side-file is decoded and added as ``coupling_exchange_flow`` on
        ``(date_time, node_id)`` (the mean over each report interval, NaN at uncoupled nodes) plus the
        eight per-node statistics of ``coupling_exchange.STATISTIC_NAMES`` on ``node_id`` (NaN at
        uncoupled nodes). When the analysis sets ``manhole_table``, the scenario's ``manhole_table.txt`` is
        decoded and added as ``manhole_diameter`` (meters) and ``manhole_loss_coefficient`` (dimensionless) on
        ``node_id``, the values the solver read at each coupling node and NaN at uncoupled nodes; with no table
        neither variable is added. When the analysis lists open-water outfalls, ``_attach_open_water_outfall_outputs``
        adds the flag ``is_open_water_outfall`` and, for a driven outfall, its stage and discharge.

        Raises
        ------
        ProcessingError
            If a listed coupling node is missing from the SWMM output, the table file is absent or unreadable
            (see ``read_written_manhole_table``), an open-water outfall input is missing or unreadable (see
            ``_attach_open_water_outfall_outputs``), or the flux is requested and the
            side-file is absent. A store is never written with the flux variable silently missing:
            ``_clear_raw_outputs`` reclaims the side-file once the node store is written, so a missing
            file means the reclaim ran too early or the run did not couple.
        """
        from hhemt.coupling_exchange import exchange_statistics, read_exchange_sidefile, to_reporting_intervals
        from hhemt.scenario import coupling_nodes_file_for, manhole_table_file_for

        nodes_file = coupling_nodes_file_for(f_inp)
        names = [line.strip() for line in nodes_file.read_text().splitlines() if line.strip()]
        node_ids = [str(n) for n in ds_nodes["node_id"].values]
        missing = sorted(set(names) - set(node_ids))
        if missing:
            raise ProcessingError(
                "attach coupling outputs",
                nodes_file,
                f"{len(missing)} listed coupling node(s) are absent from the SWMM node output: {missing[:5]}",
            )
        position = {n: i for i, n in enumerate(node_ids)}
        slots = np.array([position[n] for n in names], dtype=int)
        flag = np.zeros(len(node_ids), dtype="int8")
        flag[slots] = 1
        ds_nodes["is_coupling_node"] = ("node_id", flag)
        if getattr(getattr(self._analysis, "cfg_analysis", None), "manhole_table", None) is not None:
            diameters, losses = read_written_manhole_table(manhole_table_file_for(f_inp), names)
            for variable, column in zip(MANHOLE_TABLE_NODE_VARIABLES, (diameters, losses), strict=True):
                full = np.full(len(node_ids), np.nan)
                full[slots] = column
                ds_nodes[variable] = ("node_id", full)
        ds_nodes = self._attach_coupling_node_diagnostics(ds_nodes)
        ds_nodes = self._attach_open_water_outfall_outputs(ds_nodes, f_inp)
        if not self._coupling_exchange_flow_on():
            return ds_nodes

        sidefiles = sorted(self.scen_paths.out_tritonswmm.glob("**/swmm/*_exchange_replay.bin"))
        if len(sidefiles) != 1:
            raise ProcessingError(
                "attach coupling exchange flow",
                self.scen_paths.out_tritonswmm,
                f"found {len(sidefiles)} exchange side-file(s) where exactly one is required; "
                "_reclaim_exchange_replay_sidefiles deletes it, and it must not run before the node store is written",
            )
        report_times_s = self._report_times_seconds(ds_nodes, "attach coupling exchange flow")
        series = read_exchange_sidefile(sidefiles[0], nodes_file)
        intervals = to_reporting_intervals(series, report_times_s)
        flow = np.full((len(report_times_s), len(node_ids)), np.nan)
        flow[:, slots] = intervals.exchange_mean_cms
        ds_nodes["coupling_exchange_flow"] = xr.DataArray(
            flow,
            dims=("date_time", "node_id"),
            coords={"date_time": ds_nodes["date_time"], "node_id": ds_nodes["node_id"]},
            attrs={"cell_methods": intervals.cell_methods},
        )
        for name, values in exchange_statistics(series).as_dict().items():
            column = np.full(len(node_ids), np.nan)
            column[slots] = values
            ds_nodes[name] = ("node_id", column)
        return ds_nodes

    def _attach_open_water_outfall_outputs(self, ds_nodes: xr.Dataset, f_inp: Path) -> xr.Dataset:
        """Put the open-water outfall flag, and a driven outfall's stage and discharge, on the coupled node dataset.

        Nothing is added when the analysis lists no open-water outfall (``swmm_open_water_outfalls``). Otherwise
        ``is_open_water_outfall`` (int8 on ``node_id``) is 1 at each listed outfall, whichever representation it takes,
        and 0 elsewhere. Under ``driven_stage`` the solver's ``outfall_stage.bin`` is decoded as well and added as
        ``outfall_stage_m`` (the stage TRITON set, m) and ``outfall_discharge_m3s`` (the flow of the outfall's conduit
        toward the open water, m3/s, negative for backflow) on ``(date_time, node_id)``: the time-weighted mean over
        each report interval, NaN at every node that is not a driven outfall. Names are matched the way SWMM matches
        them, upper-casing ASCII letters only, because the solver reads the list through SWMM's case fold and the
        spelling it writes back is not pinned here.

        Raises
        ------
        ProcessingError
            If a listed outfall is absent from the SWMM node output, the scenario holds no ``driven_outfalls.txt``, the
            capture or its name list is absent beside it, the capture names other outfalls than the scenario's list, or
            the capture does not cover the report intervals. A store is never written with the series silently missing.
        """
        from hhemt.coupling_diagnostics import outfall_stage_interval_means, read_outfall_stage
        from hhemt.scenario import _swmm_fold, driven_outfalls_file_for
        from hhemt.swmm_utils import driven_stage_outfalls, open_water_outfalls

        cfg_analysis = getattr(self._analysis, "cfg_analysis", None)
        listed = open_water_outfalls(cfg_analysis)
        if not listed:
            return ds_nodes
        node_ids = [str(n) for n in ds_nodes["node_id"].values]
        position = {_swmm_fold(n): i for i, n in enumerate(node_ids)}
        absent = [n for n in listed if _swmm_fold(n) not in position]
        if absent:
            raise ProcessingError(
                "attach open-water outfall outputs",
                f_inp,
                f"{len(absent)} listed open-water outfall(s) are absent from the SWMM node output: {absent[:5]}",
            )
        flag = np.zeros(len(node_ids), dtype="int8")
        flag[[position[_swmm_fold(n)] for n in listed]] = 1
        ds_nodes[OPEN_WATER_OUTFALL_FLAG] = ("node_id", flag)
        if not driven_stage_outfalls(cfg_analysis):
            return ds_nodes

        driven_file = driven_outfalls_file_for(f_inp)
        if not driven_file.is_file():
            raise ProcessingError(
                "attach open-water outfall outputs",
                driven_file,
                "the analysis lists driven_stage open-water outfalls and the scenario holds no driven_outfalls.txt; "
                "scenario preparation writes it beside coupling_nodes.txt",
            )
        driven = [line.strip() for line in driven_file.read_text().splitlines() if line.strip()]
        raw = self._find_capture_file(OUTFALL_STAGE_FILE)
        if raw is None:
            raise ProcessingError(
                "attach open-water outfall outputs",
                self.scen_paths.out_tritonswmm,
                f"the analysis lists driven_stage open-water outfalls and the run wrote no {OUTFALL_STAGE_FILE}. "
                "Check that the solver at the pinned commit reads swmm_driven_outfalls; a solver that predates it "
                "ignores the line without error.",
            )
        sidecar = raw.parent / OUTFALL_STAGE_NODES_FILE
        if not sidecar.is_file():
            raise ProcessingError(
                "attach open-water outfall outputs",
                raw,
                f"the name list {OUTFALL_STAGE_NODES_FILE} that fixes the file's width is absent beside it",
            )
        ds_stage = read_outfall_stage(raw, sidecar)
        recorded = [str(n) for n in ds_stage["node_id"].values]
        if [_swmm_fold(n) for n in recorded] != [_swmm_fold(n) for n in driven]:
            raise ProcessingError(
                "attach open-water outfall outputs",
                raw,
                f"the capture names the outfalls {recorded} and the scenario's driven_outfalls.txt lists {driven}",
            )
        slots = np.array([position[_swmm_fold(n)] for n in driven], dtype=int)
        report_times_s = self._report_times_seconds(ds_nodes, "attach open-water outfall outputs")
        means = outfall_stage_interval_means(ds_stage, report_times_s)
        ds_stage.close()
        for variable, values in zip(
            OPEN_WATER_OUTFALL_NODE_VARIABLES, (means.stage_m, means.discharge_m3s), strict=True
        ):
            full = np.full((len(report_times_s), len(node_ids)), np.nan)
            full[:, slots] = values
            ds_nodes[variable] = xr.DataArray(
                full,
                dims=("date_time", "node_id"),
                coords={"date_time": ds_nodes["date_time"], "node_id": ds_nodes["node_id"]},
                attrs={"cell_methods": means.cell_methods},
            )
        return ds_nodes

    def _report_times_seconds(self, ds_nodes: xr.Dataset, operation: str) -> np.ndarray:
        """The node store's report times as seconds since the SWMM report's ``Starting Date``.

        Raises
        ------
        ProcessingError
            If the coupled report has no ``Starting Date`` line.
        """
        from hhemt.swmm_output_parser import RPT_DATETIME_FORMAT, read_rpt_starting_date

        rpt_file = self.scen_paths.swmm_hydraulics_rpt
        starting = read_rpt_starting_date(rpt_file)
        if starting is None:
            raise ProcessingError(operation, rpt_file, "the report has no Starting Date line")
        start = pd.to_datetime(starting, format=RPT_DATETIME_FORMAT)
        return (pd.to_datetime(ds_nodes["date_time"].values) - start).total_seconds().to_numpy()

    def _coupling_captures_expected(self, *, coupled: bool = True) -> tuple[CouplingCapture, ...]:
        """The captures this analysis asks the solver for (empty for a stand-in config that sets no field).

        ``coupled=False`` is the TRITON-only scenario, which is asked for the surface captures alone.
        """
        return expected_coupling_captures(getattr(self._analysis, "cfg_analysis", None), coupled=coupled)

    def _coupling_capture_store(self, capture: CouplingCapture, *, coupled: bool = True) -> Path:
        """The per-scenario store of ``capture`` for this analysis's processed output type."""
        return coupling_capture_store_path(
            self.scen_paths,
            capture.name,
            self._analysis.cfg_analysis.target_processed_output_type,
            coupled=coupled,
            model_type="triton" if coupled else self._current_model_type,
        )

    def _triton_only_out_dir(self) -> Path | None:
        """The raw output directory of the TRITON-family model being processed when it has no SWMM coupling.

        ``out_triton`` for the TRITON-only adapter, and the adapter's own ``out_{model}`` for any other (for
        example ``out_tritonloose``): reading ``out_triton`` for them ingested another model's capture files, or
        refused a run whose own files were present because the TRITON-only run had not finished.
        """
        return getattr(self.scen_paths, f"out_{self._current_model_type}", None) or self.scen_paths.out_triton

    def _find_capture_file(self, file_name: str, *, coupled: bool = True) -> Path | None:
        """The one file called ``file_name`` under the model's output directory, or None when there is none.

        Searched by name below ``out_tritonswmm`` (``out_triton`` for ``coupled=False``) the way the exchange
        side-file is (``**/swmm/*_exchange_replay.bin``), because the solver's sub-directory for a capture is not
        part of the interface the toolkit pins.

        Raises
        ------
        ProcessingError
            If more than one file carries the name: two candidates cannot be told apart by anything the toolkit
            knows, and choosing one would ingest a file the run may not have written.
        """
        out_dir = self.scen_paths.out_tritonswmm if coupled else self._triton_only_out_dir()
        if out_dir is None or not Path(out_dir).exists():
            return None
        found = sorted(Path(out_dir).glob(f"**/{file_name}"))
        if len(found) > 1:
            raise ProcessingError(
                "locate a coupling-diagnostics capture file",
                out_dir,
                f"found {len(found)} files named {file_name} where one is required: {[str(p) for p in found[:3]]}",
            )
        return found[0] if found else None

    def _find_capture_sidecar(self, raw: Path, sidecar_name: str, *, coupled: bool = True) -> Path | None:
        """The name list that fixes a capture's width: beside ``raw`` when it is there, else the one file of that
        name under the model's output directory, or None when there is none.

        The solver's sub-directory for the name list is no more part of the pinned interface than the raw file's,
        so the two may sit in different folders. The fallback applies the one-match rule of ``_find_capture_file``.

        Raises
        ------
        ProcessingError
            If the name list is not beside ``raw`` and more than one file under the output directory carries it.
        """
        beside = raw.parent / sidecar_name
        if beside.is_file():
            return beside
        return self._find_capture_file(sidecar_name, coupled=coupled)

    def _export_coupling_diagnostics(self, *, comp_level: int = 5, verbose: bool = False, coupled: bool = True) -> None:
        """Ingest every capture file the analysis asked for into its per-scenario store.

        Each capture is decoded by its ``coupling_diagnostics`` reader and written through ``_write_output`` to
        ``processed/coupling_diagnostics/{name}.{type}`` (``processed/triton_only_diagnostics/`` for the
        TRITON-only scenario, ``coupled=False``, which holds the three surface captures). A capture whose store is
        already recorded written in the model log is left alone, so a re-run and a reprocess after the raw file was
        reclaimed are idempotent.

        Raises
        ------
        ProcessingError
            If a capture is expected, its store is not written and its raw file (or the sidecar beside it, unless
            the capture's ``sidecar_optional`` is set) is
            absent: a toggle that is on with its file missing means the solver pin predates the key, the key is
            misspelt, or the run did not write it, and a store is never written silently without it. Also if a
            reader refuses the file.
        """
        import hhemt.coupling_diagnostics as decoders

        # The raw-only captures read the SWMM coupling, which a TRITON-only scenario does not have.
        raw_only_captures = (
            expected_coupling_raw_captures(getattr(self._analysis, "cfg_analysis", None)) if coupled else ()
        )
        for raw_only in raw_only_captures:
            raw = self._find_capture_file(raw_only.raw_file)
            if raw is None:
                raise ProcessingError(
                    f"check the {raw_only.name} coupling diagnostic",
                    self.scen_paths.out_tritonswmm,
                    f"the analysis asks for {raw_only.raw_file} ({raw_only.field}) and the run "
                    "wrote none. Check that the solver at the pinned commit reads the key; a solver that predates "
                    "it ignores the line without error.",
                )
            sidecar = self._find_capture_sidecar(raw, raw_only.sidecar)
            if sidecar is None and not raw_only.sidecar_optional:
                raise ProcessingError(
                    f"check the {raw_only.name} coupling diagnostic",
                    raw,
                    f"the name list {raw_only.sidecar} that fixes the file's width is absent beside it",
                )
            # Presence is not enough: a solver at another pin can write a different layout under this name, and a
            # cut-short write leaves a partial record. The lazy reader validates the header (magic, version, value
            # width, node count against the name list) and the whole-record length through a read-only memory map, so
            # opening it copies nothing; the Dataset is dropped at once because the file is never ingested.
            read_raw_only = getattr(decoders, raw_only.reader)
            if raw_only.scenario_nodes:
                from hhemt.scenario import coupling_nodes_file_for

                ds = read_raw_only(raw, coupling_nodes_file_for(self.scen_paths.swmm_hydraulics_inp), sidecar)
            else:
                ds = read_raw_only(raw, sidecar)
            ds.close()
            del ds

        for capture in self._coupling_captures_expected(coupled=coupled):
            store = self._coupling_capture_store(capture, coupled=coupled)
            if store.exists() and self._already_written(store):
                if verbose:
                    print(f"{store.name} already written. Not overwriting.")
                continue
            start_time = time.time()
            raw = self._find_capture_file(capture.raw_file, coupled=coupled)
            if raw is None:
                raise ProcessingError(
                    f"ingest the {capture.name} coupling diagnostic",
                    self.scen_paths.out_tritonswmm if coupled else self._triton_only_out_dir(),
                    f"the analysis asks for {capture.raw_file} (toggle_coupling_diagnostics or swmm_diagnostic_links) "
                    "and the run wrote none. Check that the solver at the pinned commit reads the key; a solver "
                    "that predates it ignores the line without error.",
                )
            read = getattr(decoders, capture.reader)
            if capture.sidecar is None:
                ds = read(raw)
            else:
                sidecar = self._find_capture_sidecar(raw, capture.sidecar, coupled=coupled)
                if sidecar is None:
                    raise ProcessingError(
                        f"ingest the {capture.name} coupling diagnostic",
                        raw,
                        f"the name list {capture.sidecar} that fixes the file's width is absent beside it",
                    )
                ds = read(raw, sidecar)
            store.parent.mkdir(parents=True, exist_ok=True)
            self._write_output(ds, store, comp_level, verbose, mode="tritonswmm_coupling_diagnostics")
            self.log.add_sim_processing_entry(store, get_file_size_MiB(store), time.time() - start_time, True)
            del ds
            gc.collect()

    def _attach_coupling_node_diagnostics(self, ds_nodes: xr.Dataset) -> xr.Dataset:
        """Put the per-node path-3 account of the ingested ``swmm_node_path3`` store onto the coupled node dataset.

        Adds ``path3_volume_pos``, ``path3_volume_neg`` (m3) and ``nonconverged_steps`` (count) on
        ``(date_time, node_id)``: one value per report interval and per non-outfall node, NaN at the outfalls the
        solver does not record. The capture is one record per PRINT interval; a record is added into the report
        interval that contains its end (``(tau - R, tau]``), so with the report step equal to the print interval
        each record lands on its own row and with a coarser report step several are summed. A report interval
        that no record ends in stays NaN. All three quantities are additive, so the sum is the interval's value.

        The coupled SWMM output can hold one report period fewer than the event length, so the solver's final
        print-interval record then ends one report step after the last report time and no report interval
        contains it. Such a record (ending no more than one report step, the difference of the last two report
        times, after the last report time) is left unattached: a warning names the count and the first end time, and
        the scalar integer data variable ``path3_records_unattached_after_last_report`` holds the count (0 when every
        record landed), so a reader can see that the final interval is missing instead of reading it as zero. It is a
        data variable and not an attribute because the count differs by event, and consolidation deletes an attribute
        whose value differs between events; it is present whenever the per-node capture is attached, so a mixed
        analysis consolidates to one value per ``event_iloc``.

        The capture must start at the first report row: a first record ending later than the first report time (plus
        1e-6 s) is refused, and one ending at or before it is accepted. This narrows but does not close the case of a
        capture shifted late by whole print intervals: when the report step is two or more print intervals the
        shifted first record still ends inside the first report row and is not seen.

        Nothing is attached when the analysis does not ask for the per-node capture. Nothing is attached either, with
        a warning that names both intervals, when the first record ends after the first report time and the print
        interval (the median difference of the record end times, from at least two records) is coarser than the
        report step: a record then covers several report rows and cannot be allotted to one, so the member is
        processed without the per-node account instead of failing after its other outputs are written.

        Raises
        ------
        ProcessingError
            If a recorded node is absent from the SWMM output, the first record ends after the first report time, or
            a record ends more than one report step after the last report time.
        """
        if not any(c.name == "swmm_node_path3" for c in self._coupling_captures_expected()):
            return ds_nodes
        capture = next(c for c in COUPLING_CAPTURES if c.name == "swmm_node_path3")
        store = self._coupling_capture_store(capture)
        if not store.exists():
            raise ProcessingError(
                "attach the coupling per-node path-3 account",
                store,
                "the swmm_node_path3 store is absent; it is written by _export_coupling_diagnostics, which "
                "write_timeseries_outputs runs before the node store",
            )
        node_ids = [str(n) for n in ds_nodes["node_id"].values]
        position = {n: i for i, n in enumerate(node_ids)}
        with self._open(store) as ds_diag:
            names = [str(n) for n in ds_diag["node_id"].values]
            missing = sorted(set(names) - set(position))
            if missing:
                raise ProcessingError(
                    "attach the coupling per-node path-3 account",
                    store,
                    f"{len(missing)} recorded node(s) are absent from the SWMM node output: {missing[:5]}",
                )
            slots = np.array([position[n] for n in names], dtype=int)
            report_times_s = self._report_times_seconds(ds_nodes, "attach the coupling per-node path-3 account")
            t_end = np.asarray(ds_diag["time_s"].values, dtype="float64")
            row = np.searchsorted(report_times_s, t_end - 1e-6, side="left")
            beyond = np.flatnonzero(row >= len(report_times_s))
            if t_end.size and t_end[0] - report_times_s[0] > 1e-6:
                # A capture whose print interval is coarser than the report step cannot be aligned to the report
                # rows: its first record legitimately ends one print interval in, after the first (finer) report
                # time. That is a property of the run's configuration, not a shifted capture, so the member is
                # processed without the per-node account. Needs two records to measure the print interval; a lone
                # late record cannot be told from a shifted capture and is still refused below.
                print_interval_s = float(np.median(np.diff(t_end))) if t_end.size > 1 else None
                report_interval_s = (
                    float(np.median(np.diff(report_times_s))) if len(report_times_s) > 1 else float(report_times_s[0])
                )
                if print_interval_s is not None and print_interval_s - report_interval_s > 1e-6:
                    member = getattr(getattr(self, "_scenario", None), "event_iloc", None)
                    warnings.warn(
                        f"The per-node path-3 account is not attached for member {member!r} ({store}): the capture's "
                        f"print interval is {print_interval_s} s and the SWMM report step is {report_interval_s} s, "
                        "and a record cannot be split across finer report rows. The variables "
                        f"{', '.join(COUPLING_NODE_DIAGNOSTIC_VARIABLES)} and {PATH3_UNATTACHED_VARIABLE} are absent "
                        "from this member's node dataset; every other output is written.",
                        stacklevel=2,
                    )
                    return ds_nodes
                raise ProcessingError(
                    "attach the coupling per-node path-3 account",
                    store,
                    f"the first print-interval record ends at {t_end[0]} s, after the first report time "
                    f"{report_times_s[0]} s; the capture must start at the first report row",
                )
            # With a single report time there is no step to measure, so every record past it stays a refusal.
            report_step_s = float(report_times_s[-1] - report_times_s[-2]) if len(report_times_s) > 1 else 0.0
            stray = beyond[t_end[beyond] - report_times_s[-1] > report_step_s + 1e-6] if beyond.size else beyond
            if stray.size:
                raise ProcessingError(
                    "attach the coupling per-node path-3 account",
                    store,
                    f"{stray.size} print-interval record(s) end after the last report time "
                    f"{report_times_s[-1]} s (first at {t_end[stray[0]]} s)",
                )
            keep = np.ones(t_end.size, dtype=bool)
            keep[beyond] = False
            if beyond.size:
                warnings.warn(
                    f"{beyond.size} print-interval record(s) of the per-node path-3 capture end within one report "
                    f"step ({report_step_s} s) after the last report time {report_times_s[-1]} s (first at "
                    f"{t_end[beyond[0]]} s) and have no report interval to land in; they are not attached.",
                    stacklevel=2,
                )
            ds_nodes[PATH3_UNATTACHED_VARIABLE] = ((), np.int64(beyond.size))
            row = row[keep]
            hit = np.zeros(len(report_times_s), dtype=bool)
            hit[row] = True
            for name in COUPLING_NODE_DIAGNOSTIC_VARIABLES:
                added = np.zeros((len(report_times_s), len(names)))
                np.add.at(added, row, np.asarray(ds_diag[name].values, dtype="float64")[keep])
                full = np.full((len(report_times_s), len(node_ids)), np.nan)
                full[:, slots] = np.where(hit[:, None], added, np.nan)
                ds_nodes[name] = xr.DataArray(
                    full,
                    dims=("date_time", "node_id"),
                    coords={"date_time": ds_nodes["date_time"], "node_id": ds_nodes["node_id"]},
                    attrs={k: v for k, v in ds_diag[name].attrs.items() if k in ("units", "long_name")},
                )
        return ds_nodes

    def _reclaim_exchange_replay_sidefiles(self) -> None:
        """Reclaim TRITON's coupled-SWMM exchange-replay side-file(s) (bounded retention).

        ``out_tritonswmm/**/swmm/*_exchange_replay.bin`` is the persisted exchange history
        that pinned TRITON builds replay to resume a coupled sim. Its size grows with
        sim length —

            bytes = header + n_logged_steps × sizeof(value_t) × (1 + global_num_of_swmm_links)

        with header = 8 bytes for the V1 magic 0x53574D4D (two int32: magic, num_nodes; written by
        3a832f7d), 12 bytes for the V2 magic 0x53574D32 (a third int32, the value width; written
        by faba2232) and 16 bytes for the V3 magic 0x53574D33 (a fourth int32, the coupling flags;
        written by eb55e66b), and one record per log call: per TRITON step at ``triton.h:3232``, and
        per SWMM sub-step at ``triton.h:3089`` while ``cfg swmm_substep=1`` sets the flags word
        sub-stepping bit — NOT per print interval. At the double-precision default
        (``sizeof(value_t)``=8) a fine-grid 100-node 1e6-step
        coupled sim writes ~808 MB PER SIM. Retained across every member in an ensemble
        and counted against the analysis-scope DU sentinels, that is unbounded permanent
        disk. The side-file is dead weight once the sim can no longer resume: after the FINAL
        allocation ``checkpoint_id`` never regresses, and a force-rerun restarts at
        ``checkpoint_id=0``, which calls ``open_exchange_log_truncate()`` and rewrites the
        file from scratch — so unlinking here never breaks a subsequent resume or force-rerun.
        Called ONLY from the ``tritonswmm`` branch of ``_clear_raw_outputs``, which is already
        gated (a) on the ``multi_allocation_in_progress`` guard (final allocation complete)
        and (b) on the ``clear_raw`` config electing tritonswmm cleanup, and, while
        ``toggle_coupling_exchange_flow`` is on, (c) on the SWMM node store having been written, because
        ``_attach_coupling_outputs`` decodes this file. Size-mutating, so it
        routes through ``du_sentinels.delete_and_account`` (the unified deletion tool), which
        adjusts this scenario's own sentinel once — NOT ``# EXEMPT-DU``.
        """
        from hhemt.du_sentinels import delete_and_account

        out_dir = self.scen_paths.out_tritonswmm
        if out_dir is None or not out_dir.exists():
            return
        delete_and_account(
            list(out_dir.glob("**/swmm/*_exchange_replay.bin")),
            scope_dir=self.scen_paths.sim_folder,
            scope="scenario",
        )

    @staticmethod
    def _should_clear_raw_for_model(
        resolved_clear_raw: ClearRawValue,
        model_type: str,
    ) -> bool:
        """Decide whether ``_clear_raw_outputs(model_type)`` should fire."""
        if resolved_clear_raw == "none":
            return False
        if resolved_clear_raw == "all":
            return True
        # resolved_clear_raw is a list of model types.
        return model_type in resolved_clear_raw

    def _resolve_clear_raw(self, override_clear_raw: ClearRawValue | None) -> ClearRawValue:
        """Resolve the effective ``clear_raw`` value per the override-prefix convention."""
        if override_clear_raw is not None:
            return override_clear_raw
        return self._analysis.cfg_analysis.clear_raw

    def write_summary_outputs(
        self,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        model_type: str | None = None,
        *,
        verbose: bool = False,
        compression_level: int = 5,
    ):
        """
        Create summary files from full timeseries by applying summarization functions.

        Parameters
        ----------
        which : Literal["TRITON", "SWMM", "both"]
            Which summaries to create
        verbose : bool
            If True, print progress messages
        compression_level : int
            Compression level for output files (0-9)
        """
        scen = self._scenario

        if verbose:
            print(f"Creating summaries for scenario {scen.event_iloc}", flush=True)

        if model_type is None:
            raise ValueError(
                "model_type parameter is required for summary generation. "
                "Must be one of: 'triton', 'tritonswmm', 'swmm'."
            )
        self._set_active_model_log(model_type)

        # Performance summaries: only a TRITON-reading adapter writes performance files, and
        # it declares the store and the reader that summarizes them.
        if (which == "TRITON" or which == "both") and _writes_triton(model_type):
            triton_fam = _triton_family.family_for(model_type)
            perf_tseries_path = (
                getattr(self.scen_paths, triton_fam.performance_attr) if triton_fam.performance_attr else None
            )
            if perf_tseries_path is not None and perf_tseries_path.exists():
                getattr(self, triton_fam.performance_summary_method)(
                    verbose=verbose,
                    compression_level=compression_level,
                )

        if (which == "both") or (which == "TRITON"):
            # Create the TRITON summary this model writes.
            if _writes_triton(model_type):
                self._export_TRITON_summary(
                    model_type=model_type,
                    verbose=verbose,
                    comp_level=compression_level,
                )
                if verbose:
                    print(
                        f"Created {_triton_family.family_for(model_type).summary_note} summary "
                        f"for scenario {scen.event_iloc}",
                        flush=True,
                    )

        if (which == "both") or (which == "SWMM"):
            # Create the SWMM summaries this model writes.
            if _writes_swmm(model_type):
                self._export_SWMM_summaries(
                    model_type=model_type,
                    verbose=verbose,
                    comp_level=compression_level,
                )
                if verbose:
                    note = _swmm_family.family_for(model_type).summary_note
                    print(
                        f"Created {note} summaries for scenario {scen.event_iloc}",
                        flush=True,
                    )

        # A per-scenario summary store was just (re)written, so the record that the model's summary stores were cleared
        # no longer describes the stems whose store is back: the next consolidation reads the new store, rewrites that
        # event's slice from it and clears it again. Only those stems leave the record. A partial call (one half of the
        # model) keeps the record naming the stems it did not rewrite, because their slices are still the only copy
        # and a record cleared whole would leave them unreadable and the scenario unconsolidatable.
        record_field = getattr(self.log, "consolidated_summaries_cleared", None)
        record = None if record_field is None else parse_summary_clearing_record(record_field.get())
        if record is not None:
            rewritten = {
                stem
                for stem in record["stems"]
                if (path := self._analysis.process._stem_path(scen, stem)) is not None and path.exists()
            }
            remaining = {stem: groups for stem, groups in record["stems"].items() if stem not in rewritten}
            if not remaining:
                record_field.clear()
            elif rewritten:
                record_field.set({"state": record["state"], "stems": remaining})

        # The summaries are written; the time-series variables the keep-lists do not select can leave disk now.
        self._prune_timeseries_stores(model_type, which)

        # Explicit garbage collection after summary generation
        gc.collect()

        return

    # (model_type, kind) -> the ScenarioPaths attribute of that kind's per-scenario time-series
    # store, derived from the adapters' declarations (DR-3). A TRITON-reading adapter declares
    # its gridded store; a SWMM-reading one declares its node and link stores.
    _TIMESERIES_STORE_ATTR: Mapping[tuple[str, str], str] = CallTimeTable(_timeseries_store_attrs)

    def _prune_timeseries_stores(self, model_type: str, which: str) -> None:
        """Delete the unkept time-series variables from this scenario's stores, once their summaries exist.

        Applies the three ``timeseries_keep_*`` fields of the analysis config. Gridded stores are pruned when the
        TRITON summary was just written (``which`` TRITON or both), SWMM node and link stores when the SWMM
        summaries were (SWMM or both). Applies whether or not ``toggle_consolidate_timeseries`` is on. A store that
        is absent (reclaimed, or cleared after consolidation) is skipped, and a store already pruned is a no-op.
        """
        from hhemt.timeseries_selection import keep_setting, prune_timeseries_store, resolve_keep

        cfg = getattr(getattr(self, "_analysis", None), "cfg_analysis", None)
        if cfg is None:
            return
        kinds = []
        if which in ("TRITON", "both") and _writes_triton(model_type):
            kinds.append("triton_gridded")
        if which in ("SWMM", "both") and _writes_swmm(model_type):
            kinds.extend(["swmm_node", "swmm_link"])
        family = registry.family_for(model_type)
        for kind in kinds:
            value = keep_setting(cfg, kind)
            if (
                value is None
                or (isinstance(value, str) and not value.strip())
                or (not isinstance(value, str) and not value)
            ):
                continue  # blank keeps everything
            path = getattr(self.scen_paths, self._TIMESERIES_STORE_ATTR[(model_type, kind)])
            if path is None or not Path(path).exists():
                continue
            prune_timeseries_store(
                Path(path),
                kind,
                family,
                resolve_keep(kind, family, value),
                # Read with a default: a scenario-less stand-in has no folder, and a real scenario always does.
                scope_dir=getattr(self.scen_paths, "sim_folder", None),
            )

    @staticmethod
    def _refuse_summary_rebuild_from_pruned_store(path: Path) -> None:
        """Refuse to (re)build a summary from a store whose variables were pruned.

        A summary built from fewer series returns fewer statistics with no error (measured: ``depth`` and
        ``inflow_flow`` alone give four summary variables where all four series give eight), so a rebuild after
        the prune would lose the removed series' statistics silently.
        """
        from hhemt.timeseries_selection import pruned_variables

        pruned = pruned_variables(Path(path))
        if pruned:
            raise ProcessingError(
                "build a summary from a pruned time-series store",
                Path(path),
                f"the store was pruned of {list(pruned)} (timeseries_keep_* fields); a summary built from it would "
                "silently lose those series' statistics. Re-run processing from the raw outputs to rebuild it.",
            )

    @_deferred_log_writes
    def _export_TRITON_summary(
        self,
        model_type: str = "tritonswmm",
        *,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """
        Create TRITON summary from full timeseries.

        Parameters
        ----------
        model_type : str
            Which registered adapter's TRITON outputs to summarize; its ``_triton_family``
            declaration names the series store, the summary store and the write mode.
        """
        # What this adapter writes is its declaration, not a branch on its name (DR-3).
        _triton_spec = _triton_family.family_for(model_type)
        timeseries_path = getattr(self.scen_paths, _triton_spec.series_attr)
        summary_path = getattr(self.scen_paths, _triton_spec.summary_attr)
        path_name = _triton_spec.summary_path_name

        fname_out = self._validate_path(summary_path, path_name)

        if self._already_written(fname_out) and self._summary_usable(fname_out):
            if verbose:
                print(f"{fname_out.name} already written. Not overwriting.")
            # PLACEMENT CONSTRAINT: this reconciliation MUST stay ABOVE the branch
            # terminator below it. Every other `.set()` for this marker sits BELOW an
            # `_already_written` branch, so on the skip pass a set placed lower is
            # unreachable. The skip pass is taken only by a scenario latched in the log
            # whose summary is also usable (the `_summary_usable` conjunct on the `if`
            # above); one latched in the log with the summary absent reads False above and
            # takes the BUILD pass, where this marker is set truthfully. `is not None`,
            # never bare truthiness: LogField defines no __bool__, and this
            # reconciliation's whole job is the None -> True transition a value-based
            # __bool__ would silently block.
            if self.log.TRITON_summary_written is not None:
                self.log.TRITON_summary_written.set(True)
            return

        # Validate that input timeseries exists.
        #
        # ORDER IS LOAD-BEARING: this check MUST sit BELOW the _already_written
        # early-return, not above it. The timeseries is a precondition of BUILDING the
        # summary, not of calling this function. With the check above the early-return,
        # any re-invocation for a scenario whose timeseries was reclaimed after
        # processing succeeded raises here even though the summary is present, correct
        # and recorded -- turning a routine Snakemake re-fire (INPUT/CODE trigger,
        # reprocess(start_with="process"), a --rerun-triggers mtime fire) into a hard
        # workflow failure whose message asserts the run is broken when it is not.
        # write_timeseries_outputs does not recreate the timeseries on a re-fire (its own
        # _already_written gate reads the LOG), so the re-fire path always
        # arrives here with the timeseries absent.
        if self._consolidated_timeseries_cleared("triton"):
            if timeseries_path is None or not timeseries_path.exists():
                family = registry.family_for(model_type)
                raise ProcessingError(
                    "create the TRITON summary",
                    timeseries_path,
                    "the scenario's gridded TRITON series store was deleted after consolidation "
                    "(toggle_clear_scenario_timeseries_after_consolidation); the series is in the "
                    f"`{family}/surface/timeseries` branch of analysis_datatree.zarr and a summary cannot be "
                    "rebuilt from it here",
                )
        if timeseries_path is None or not timeseries_path.exists():
            raise FileNotFoundError(
                f"Cannot create {model_type} TRITON summary: input timeseries not found at {timeseries_path}. "
                f"Ensure timeseries processing completed successfully for {model_type} model."
            )

        self._refuse_summary_rebuild_from_pruned_store(timeseries_path)

        start_time = time.time()

        # Load full timeseries from the appropriate file
        ds_full = self._open(timeseries_path)

        # Summarize
        target_dem_res = self._system.cfg_system.target_dem_resolution
        # Argmax reduction batches by the JOB-RAM budget, not the small streaming-LOAD
        # budget, so fine grids (1 timestep > load budget) batch multiple timesteps per
        # reduction iteration. The argmax peak (B + running_state) is strictly looser than
        # the write-side flush peak (2*B + per_ts), so this shared budget is memory-safe here.
        chunksize_mb = self._analysis.cfg_analysis.process_append_batch_memory_budget_mb
        ds_summary = summarize_triton_simulation_results(
            ds_full,
            self._scenario.event_iloc,
            target_dem_res,
            chunksize_mb=chunksize_mb,
            flood_velocity_min_depth_m=self._analysis.cfg_analysis.flood_velocity_min_depth_m,
            verbose=verbose,
        )

        # Write
        triton_mode = _triton_spec.mode
        self._write_output(ds_summary, fname_out, comp_level, verbose, mode=triton_mode)
        elapsed_s = time.time() - start_time
        self.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)
        # With model-specific logs, just set the single field
        if self.log.TRITON_summary_written is not None:
            self.log.TRITON_summary_written.set(True)
        return

    def _quality_stats_status(self, model_type: str) -> str:
        """Why this event's water-quality statistics are or are not trustworthy, as the status text.

        A coupled run that resumed from a SNAPSHOT at a build whose snapshot excludes SWMM's node and
        link water-quality state restarts that state, so its pollutant statistics are withheld; a
        resume by exact replay re-derives it and the statistics stay valid, and so does a snapshot
        resume at a build listed in ``SWMM_QUALITY_SNAPSHOT_SHAS``, whose snapshot carries it (the
        status then records the route: ``QUALITY_STATS_SNAPSHOT``). The route is read from the
        per-event resume-event ledger, whose rows record the solver's own marker for each resume
        (``path``: ``snapshot`` or ``replay``). For a tree whose ledger is absent the fallback is:
        the sim resumed at least once and its TRITON cfg carries no ``swmm_snapshot_disable=1``
        line, which means the snapshot route was available; at a carrying build that inferred
        route yields ``QUALITY_STATS_COMPUTED``, because the statistics are valid by either route.
        The build is read from the system log by `scenario.coupled_build_sha`, the same function
        and mode rule the preparation-time default uses, so the two cannot disagree on one run.
        """
        from hhemt import resume_events
        from hhemt.run_simulation import model_logfile_for
        from hhemt.scenario import coupled_build_sha, snapshot_carries_quality_state

        if not _is_coupled(model_type):
            return QUALITY_STATS_COMPUTED
        carried = snapshot_carries_quality_state(
            coupled_build_sha(
                getattr(getattr(self, "_system", None), "log", None),
                execution_environment=getattr(
                    getattr(getattr(self, "_analysis", None), "cfg_analysis", None), "execution_environment", "native"
                ),
            )
        )
        ledger = resume_events.ledger_path_for(model_logfile_for(self._analysis, self._scenario.event_iloc, model_type))
        rows = resume_events.read_resume_events(ledger)
        paths = [row.get("path") for row in rows]
        if "snapshot" in paths:
            return QUALITY_STATS_SNAPSHOT if carried else QUALITY_STATS_WITHHELD
        if "replay" in paths:
            return QUALITY_STATS_REPLAY
        if not rows:
            n_resumes = self.log.n_resumes.get() if self.log.n_resumes is not None else None
            if n_resumes is not None and int(n_resumes) >= 1:
                cfg = Path(self.scen_paths.triton_swmm_cfg)
                carries_disable = cfg.exists() and "\nswmm_snapshot_disable=1" in f"\n{cfg.read_text()}"
                if not carries_disable:
                    return QUALITY_STATS_COMPUTED if carried else QUALITY_STATS_WITHHELD
        return QUALITY_STATS_COMPUTED

    def _apply_quality_stats_rule(self, ds, model_type):
        """Record each event's water-quality status and withhold the statistics a snapshot resume spoils.

        Applies only to a coupled dataset that carries pollutant results: a summary, or a per-scenario
        node or link store. The status goes in a COORDINATE (``pollutant_stats_status``), not an
        attribute, because consolidation drops an attribute whose text differs across events. On a
        summary it is dimensioned on ``event_iloc``; a per-scenario store has no such dimension, so
        there it is a scalar that the timeseries consolidation's concat along ``event_iloc`` turns
        into a per-event vector. For a withheld event the statistics
        in ``_QUALITY_STATS_VARIABLES`` and the quality-continuity and runoff-quality tables become
        NaN; the concentration time series and the outfall volume (a hydraulic quantity) are kept.
        """
        if not _is_coupled(model_type) or "pollutant" not in ds.dims:
            return ds
        status = self._quality_stats_status(model_type)
        if status == QUALITY_STATS_WITHHELD:
            for name in list(ds.data_vars):
                if name in _QUALITY_STATS_VARIABLES or name.startswith(("qual_routing_", "runoff_qual_")):
                    ds[name] = xr.full_like(ds[name], np.nan, dtype=float)
        if "event_iloc" in ds.dims:
            return ds.assign_coords(pollutant_stats_status=("event_iloc", [status]))
        return ds.assign_coords(pollutant_stats_status=status)

    @_deferred_log_writes
    def _export_SWMM_summaries(
        self,
        model_type: str = "tritonswmm",
        *,
        verbose: bool = False,
        comp_level: int = 5,
    ):
        """
        Create SWMM node and link summaries from full timeseries.

        Parameters
        ----------
        model_type : str
            Which registered adapter's SWMM outputs to summarize; its ``_swmm_family``
            declaration names the two series stores, the two summary stores and the modes.
        """
        start_time = time.time()

        # What this adapter writes is its declaration, not a branch on its name (DR-3).
        _swmm_spec = _swmm_family.family_for(model_type)
        node_timeseries_path = getattr(self.scen_paths, _swmm_spec.node_series_attr)
        link_timeseries_path = getattr(self.scen_paths, _swmm_spec.link_series_attr)
        node_summary_path = getattr(self.scen_paths, _swmm_spec.node_summary_attr)
        link_summary_path = getattr(self.scen_paths, _swmm_spec.link_summary_attr)
        node_path_name = _swmm_spec.node_summary_attr
        link_path_name = _swmm_spec.link_summary_attr

        f_out_nodes = self._validate_path(node_summary_path, node_path_name)
        f_out_links = self._validate_path(link_summary_path, link_path_name)

        # The usability conjunct goes IN THE BINDINGS, never on the combined return below:
        # the return form cannot see the partial state (nodes present, links absent) and
        # would leave the reconciliation latch firing on an absent artifact.
        nodes_already_written = self._already_written(f_out_nodes) and self._summary_usable(f_out_nodes)
        links_already_written = self._already_written(f_out_links) and self._summary_usable(f_out_links)

        # PLACEMENT CONSTRAINT: reconcile PER ARM and ABOVE every branch below.
        # The combined early return and the two `if not ..._already_written:` blocks
        # all sit lower, so a set placed in any of them is unreachable on the skip pass.
        # An arm takes the skip pass only when it is latched in the log AND its artifact
        # is usable (the `_summary_usable` conjunct in the bindings above); an arm
        # latched in the log whose artifact is absent reads False and takes the BUILD
        # pass, where the marker is set truthfully (nodes/links build blocks below).
        # PER ARM rather than on the combined condition, because the partial state
        # (nodes written, links not) skips the nodes block without reaching the
        # combined return. `is not None`, never bare truthiness: LogField defines no
        # __bool__, and this reconciliation's whole job is the None -> True transition a value-based
        # __bool__ would silently block.
        if nodes_already_written and self.log.SWMM_node_summary_written is not None:
            self.log.SWMM_node_summary_written.set(True)
        if links_already_written and self.log.SWMM_link_summary_written is not None:
            self.log.SWMM_link_summary_written.set(True)

        if nodes_already_written and links_already_written:
            if verbose:
                print(f"{f_out_nodes.name} and {f_out_links.name} already written. Not overwriting.")
            return

        # Validate that input timeseries exist.
        # Order is load-bearing -- see the matching comment in _export_TRITON_summary.
        # Both checks (node and link) MUST sit below the already-written early-return, or
        # a re-fire on a post-processing-reclaimed scenario raises on an input the
        # function no longer needs.
        system_timeseries_path = (
            getattr(self.scen_paths, _swmm_spec.system_series_attr)
            if _swmm_spec.system_series_attr is not None
            else None
        )
        if (
            self._consolidated_timeseries_cleared("node")
            or self._consolidated_timeseries_cleared("link")
            or (system_timeseries_path is not None and self._consolidated_timeseries_cleared("system"))
        ):
            if not (
                node_timeseries_path.exists()
                and link_timeseries_path.exists()
                and (system_timeseries_path is None or system_timeseries_path.exists())
            ):
                raise ProcessingError(
                    "create the SWMM summaries",
                    node_timeseries_path,
                    "the scenario's time-series stores were deleted after consolidation "
                    "(toggle_clear_scenario_timeseries_after_consolidation); the series is in the `timeseries` branch "
                    "of analysis_datatree.zarr "
                    "and a summary cannot be rebuilt from it here",
                )
        if node_timeseries_path is None or not node_timeseries_path.exists():
            raise FileNotFoundError(
                f"Cannot create {model_type} SWMM node summary: input timeseries not found at {node_timeseries_path}. "
                f"Ensure timeseries processing completed successfully for {model_type} model."
            )
        if link_timeseries_path is None or not link_timeseries_path.exists():
            raise FileNotFoundError(
                f"Cannot create {model_type} SWMM link summary: input timeseries not found at {link_timeseries_path}. "
                f"Ensure timeseries processing completed successfully for {model_type} model."
            )

        if system_timeseries_path is not None and not nodes_already_written and not system_timeseries_path.exists():
            raise FileNotFoundError(
                f"Cannot create {model_type} SWMM system summary: input timeseries not found at "
                f"{system_timeseries_path}. Ensure timeseries processing completed successfully for {model_type} model."
            )

        for _store in (node_timeseries_path, link_timeseries_path):
            self._refuse_summary_rebuild_from_pruned_store(_store)

        # Load full timeseries from the appropriate files
        ds_nodes_full = self._open(node_timeseries_path)
        ds_links_full = self._open(link_timeseries_path)

        node_mode = _swmm_spec.node_mode
        link_mode = _swmm_spec.link_mode
        # Summarize nodes
        if not nodes_already_written:
            ds_nodes_summary = summarize_swmm_simulation_results(ds_nodes_full, self._scenario.event_iloc)
            ds_nodes_summary = self._apply_quality_stats_rule(ds_nodes_summary, model_type)
            if system_timeseries_path is not None:
                # The twelve `_max` and `_last` reductions of the six system series ride in the node summary store, so
                # the stem is read back and cleared once. The consolidation hands them to `swmm_only/system/summary`
                # and keeps them out of `swmm_only/swmm_node/summary` (D19, the source rule).
                ds_system_summary = summarize_swmm_simulation_results(
                    self._open(system_timeseries_path), self._scenario.event_iloc
                )
                ds_nodes_summary = ds_nodes_summary.assign(
                    {name: ds_system_summary[name] for name in ds_system_summary}
                )

            elapsed_s = time.time() - start_time
            self._write_output(ds_nodes_summary, f_out_nodes, comp_level, verbose, mode=node_mode)
            self.log.add_sim_processing_entry(f_out_nodes, get_file_size_MiB(f_out_nodes), elapsed_s, True)
            # With model-specific logs, just set the single field
            if self.log.SWMM_node_summary_written is not None:
                self.log.SWMM_node_summary_written.set(True)

        # Summarize links
        if not links_already_written:
            ds_links_summary = summarize_swmm_simulation_results(ds_links_full, self._scenario.event_iloc)
            ds_links_summary = self._apply_quality_stats_rule(ds_links_summary, model_type)

            elapsed_s = time.time() - start_time
            self._write_output(ds_links_summary, f_out_links, comp_level, verbose, mode=link_mode)
            self.log.add_sim_processing_entry(
                f_out_links,
                get_file_size_MiB(f_out_links),
                elapsed_s,
                True,
                notes="links summary written after nodes summary",
            )
            # With model-specific logs, just set the single field
            if self.log.SWMM_link_summary_written is not None:
                self.log.SWMM_link_summary_written.set(True)

        return

    # Paired complement of summary_paths._SUMMARY_STEMS_BY_MODEL, DERIVED from the adapters'
    # declarations (DR-3) rather than restated here. ScenarioPaths declares eight *_summary
    # attrs and eight matching *_timeseries / *_time_series siblings -- one per (model,
    # artifact family) -- and each adapter lists the timeseries half of its own in
    # ``_triton_family`` (TRITON readers) or ``_swmm_family`` (SWMM-only readers), so a model
    # that adds a store adds it beside its key and this table follows. A both-family adapter
    # (tritonswmm) lists every store in its TritonFamily declaration, which is the table it
    # is read from.
    _TIMESERIES_ATTRS_BY_MODEL: Mapping[str, tuple[str, ...]] = CallTimeTable(_timeseries_attrs_by_model)

    @staticmethod
    def _attr_is_swmm_side(attr: str) -> bool:
        """True for the SWMM node/link/system artifacts; False for TRITON gridded + performance."""
        return ("_node_" in attr) or ("_link_" in attr) or ("_system_" in attr)

    @staticmethod
    def _reclaim_classes(policy) -> tuple[str, ...]:
        """Normalize a RemoveValue to the tuple of artifact classes it elects."""
        if policy is None or policy == "none":
            return ()
        if policy == "all":
            # "all" is the FULL class set, and that is load-bearing rather than a
            # convenience: a class omitted here is silently unreachable via the
            # sentinel while remaining reachable via the list form, which is the
            # shape in which a new class ships half-wired. Electing "all" therefore
            # elects hydro_out AND hydrographs together -- see the T1 note on
            # RemoveValue: that combination removes the re-prep path entirely.
            return (
                "timeseries",
                "raw_swmm_binaries",
                "coupled_rpt",
                "hydro_out",
                "prep_inputs",
                "hydrographs",
                "standalone_rpt",
            )
        return tuple(policy)

    @staticmethod
    def _timeseries_drop_names(
        model_type: str,
        *,
        which: Literal["TRITON", "SWMM", "both"] = "both",
    ) -> tuple[str, ...]:
        """ScenarioPaths attr names of the per-scenario time-series stores the ``timeseries`` class names.

        This is the NAME set of the class, independent of whether the process runner applies it. The disjointness
        guard in tests/test_synth_remove_after_processing.py reads this set, so it asserts against the class's
        names and not against whatever one arm of ``_reclaim_attrs`` returns.
        """
        cls = TRITONSWMM_sim_post_processing
        attrs = cls._TIMESERIES_ATTRS_BY_MODEL.get(model_type, ())
        if which == "TRITON":
            attrs = tuple(a for a in attrs if not cls._attr_is_swmm_side(a))
        elif which == "SWMM":
            attrs = tuple(a for a in attrs if cls._attr_is_swmm_side(a))
        return attrs

    @staticmethod
    def _reclaim_attrs(
        model_type: str,
        *,
        policy,
        consolidation_on: bool,
        which: Literal["TRITON", "SWMM", "both"] = "both",
    ) -> tuple[str, ...]:
        """ScenarioPaths attr names the PROCESS RUNNER's reclaim would remove for this model + policy.

        NAME-level and STATIC on purpose, so the falsifying disjointness guard in
        tests/test_synth_remove_after_processing.py runs without a fixture. For that reason
        ``consolidation_on`` is an ARGUMENT and is never read from a scenario or a config here: the caller
        resolves ``cfg_analysis.toggle_consolidate_timeseries`` and passes it.

        D24 (b): under the default policy the ``timeseries`` class is not applied by the process runner under either
        value. With consolidation on it is DISCHARGED by the consolidation's verified clearing, which deletes the
        per-scenario series only after the read-back, so a runner that deleted them first would leave the
        consolidation nothing to copy. With consolidation off the per-scenario series ARE the processed output, so
        the class is a no-op with a logged reason, UNLESS the user names ``timeseries`` in a
        ``remove_after_processing`` list with ``clear_raw`` covering every enabled model: that explicit election is
        the one arm that deletes them, and it is applied by ``_reclaim_paths`` through ``timeseries_discard_arm``,
        not here. The set returned here is empty for the ``timeseries`` class either way, and the argument is what a
        caller states about which of the two arms it is on; the name set itself is ``_timeseries_drop_names``.
        Resolving these names to concrete Paths needs self.scen_paths and is _reclaim_paths' job.
        """
        cls = TRITONSWMM_sim_post_processing
        if "timeseries" not in cls._reclaim_classes(policy):
            return ()
        # Both consolidation arms apply nothing here; `consolidation_on` selects only which reason the caller logs.
        _ = consolidation_on
        return ()

    def _reclaim_paths(
        self,
        model_type: str,
        *,
        policy,
        consolidation_on: bool,
        discard_timeseries: bool = False,
        which: Literal["TRITON", "SWMM", "both"] = "both",
    ) -> list[tuple[str, Path]]:
        """Resolve the drop set to ``(artifact_class, path)`` pairs for this scenario.

        The class travels WITH the path rather than being re-derived from the filename at
        deletion time, so the per-class log record cannot drift from what was actually
        removed. Classes: ``timeseries_triton``, ``timeseries_swmm``, ``raw_swmm_binaries``.
        ``discard_timeseries`` is the one arm that applies the ``timeseries`` class here
        (``timeseries_discard_arm``); ``_reclaim_attrs`` stays the D24 (b) answer.
        """
        out: list[tuple[str, Path]] = []
        attrs = self._reclaim_attrs(model_type, policy=policy, consolidation_on=consolidation_on, which=which)
        if discard_timeseries and "timeseries" in self._reclaim_classes(policy):
            attrs = self._timeseries_drop_names(model_type, which=which)
        for attr in attrs:
            p = getattr(self.scen_paths, attr, None)
            if p is None:
                continue
            klass = "timeseries_swmm" if self._attr_is_swmm_side(attr) else "timeseries_triton"
            out.append((klass, Path(p)))
        if _is_coupled(model_type) and "raw_swmm_binaries" in self._reclaim_classes(policy):
            out_dir = getattr(self.scen_paths, _triton_family.family_for(model_type).raw_out_dir_attr)
            if out_dir is not None and out_dir.exists():
                for p in sorted(out_dir.glob("**/swmm/*")):
                    if p.is_file() and p.suffix in _RECLAIM_COUPLED_SWMM_SUFFIXES:
                        out.append(("raw_swmm_binaries", p))
        return out

    @staticmethod
    def _remove_reclaimed(path: Path, scenario_dir: Path, verbose: bool) -> None:
        """Delete one reclaimed artifact through the unified deletion tool."""
        from hhemt.du_sentinels import delete_and_account

        if verbose:
            print(f"[reclaim] removing {path}", flush=True)
        delete_and_account([path], scope_dir=scenario_dir, scope="scenario")

    def _remove_series_stores(self, stores: list[Path], verbose: bool) -> None:
        """Delete series stores with their completion flag, parts and NetCDF intermediate, through one tool call.

        Reuses the consolidation's ``_delete_cleared_stores`` so the list of companions exists once: a flag left
        beside a deleted store would assert a completion the directory no longer shows.
        """
        from types import SimpleNamespace

        from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as _PA

        if verbose:
            for store in stores:
                print(f"[reclaim] removing {store} and its completion flag, parts and intermediate", flush=True)
        _PA._delete_cleared_stores(SimpleNamespace(scen_paths=self.scen_paths), stores)

    @staticmethod
    def _capture_landed(path) -> bool:
        """True iff a capture artifact exists AND OPENS. Both legs, never just one.

        STATICMETHOD, not a closure, and the distinction is the point. As a closure
        inside the reclaim method this could not be reached without running the
        function that uses it, so its two negative arms would never be asserted, and a
        check whose negative arms are never exercised cannot tell "examined and found
        nothing" from "examined nothing". At class scope it is directly testable.

        Openability, not just existence: a zarr store is a DIRECTORY, so `.exists()`
        is True for an empty one and there is no meaningful `st_size` to fall back on.
        A comment in `processing_analysis` records the same reasoning for the analysis tree --
        "a present-but-corrupt zarr (a write that crashed mid-stream) .exists() as True".
        """
        if path is None or not Path(path).exists():
            return False
        try:
            open_store(str(path), kind="zarr").close()
        except Exception:
            return False
        return True

    @staticmethod
    def _hydrology_capture_consolidated(scen) -> bool:
        """True iff the scenario's log records its per-node inflow capture as consolidated into the tree.

        The second way the ``hydrographs`` reclaim's capture gate is satisfied. Once the analysis consolidation
        has read every slice of ``processed/hydrology_inflow_summary.zarr`` back from the ``swmm_node_hydro``
        groups and cleared the store, the capture is gone and ``_capture_landed`` is False, yet the data the
        hydrographs would be rebuilt from is in the tree (``pending`` or ``done`` both mean it was read back
        equal). Without this arm a scenario reaching the reclaim AFTER its clearing would decline forever and keep
        ``tseries.hyg`` and ``loc.txt`` that the tree can regenerate. The record names the stem it covers, so a
        record of the report capture alone does not satisfy it.
        """
        from hhemt.summary_paths import parse_summary_clearing_record

        field = getattr(scen.log, "consolidated_hydrology_cleared", None)
        record = parse_summary_clearing_record(None if field is None else field.get())
        return record is not None and "hydrology_inflow_summary" in record["stems"]

    @staticmethod
    def _declared_nonzero_subcatchments(inp_path) -> int | None:
        """Count `[SUBCATCHMENTS]` rows whose authored Area is nonzero, or None if unknown.

        This is the DISCRIMINATOR the capture decision needs, and the nonzero-Area
        restriction is the whole point rather than a refinement. SWMM's summary emitter
        loops `j < Nobjects[SUBCATCH]` and does `a = Subcatch[j].area; if (a == 0.0)
        continue;` -- `a` is the divisor of every depth column, so the skip is a
        divide-by-zero guard that cannot be configured away. A bare row count therefore
        over-predicts the summary on any model carrying a zero-area subcatchment, and a
        legal model would be declined forever.

        The authored token and the runtime member differ by a unit conversion:
        `subcatch.c` assigns `Subcatch[j].area = x[3] / UCF(LANDAREA)`, where
        `UCF(LANDAREA)` is a strictly positive finite `const` (`{2.2956e-5, 0.92903e-5}`)
        with no configuration path to zero. Division by a positive constant preserves the
        zero/nonzero partition exactly, and because both factors are ~1e-5 the division
        scales UP, so a small nonzero area cannot underflow to zero. The count is exact.

        `Nobjects[SUBCATCH]` is incremented at one site only, keyed on the
        `[SUBCATCHMENT` section keyword, so rows and objects are the same population.

        None means UNAVAILABLE, never zero: an unreadable file or a missing section is
        absence of evidence, and the caller must not read it as "zero declared".
        """
        from pathlib import Path as _Path

        try:
            text = _Path(inp_path).read_text(encoding="latin-1")
        except OSError:
            return None
        seen_section = False
        n = 0
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                if seen_section:
                    break
                seen_section = stripped.upper().startswith("[SUBCATCHMENT")
                continue
            if not seen_section or not stripped or stripped.startswith(";"):
                continue
            tok = stripped.split()
            if len(tok) < 4:
                return None
            try:
                area = float(tok[3])
            except ValueError:
                return None
            if area != 0.0:
                n += 1
        if not seen_section:
            return None
        return n

    @staticmethod
    def _truncate_coupled_rpt(rpt_path: Path, verbose: bool) -> bool:
        """Truncate a finalized coupled rpt to header+summaries+trailer. Returns True iff written.

        STREAMING by construction: the Norfolk rpt is ~318 MB / ~5M lines, so this reads
        line-by-line and never `read_text()`s the file. Peak memory is the HEAD, which is
        bounded by node/link count (measured ~544 KB on the reference model).

        Two refusals, both fail-closed, and neither is theoretical:
        - no trailer  -> the rpt is NOT finalized, so `rpt_is_complete` is already False and
          truncating would destroy the evidence of an incomplete run.
        - no body start -> either already truncated (the idempotent no-op) or a structure
          this was never measured against; in both cases doing nothing is correct.
        """
        head: list[str] = []
        trailer_lines: list[str] = []
        trailer_started = False
        n_dropped = 0
        body_started = False
        with open(rpt_path, errors="replace") as fh:
            for line in fh:
                if not body_started:
                    if _RPT_BODY_START_SENTINEL in line:
                        body_started = True
                    else:
                        head.append(line)
                        continue
                n_dropped += 1
                if _RPT_TRAILER_SENTINEL in line:
                    trailer_started = True
                if trailer_started:
                    # BLOCK, not LINE. MEASURED on two real rpts (2026-08-17):
                    # test_data/swmm_refactoring_reference/hydraulics.rpt and a real
                    # Norfolk swmm/hydro.rpt both end
                    #     Analysis begun on:  ...
                    #     Analysis ended on:  ...
                    #     Total elapsed time: HH:MM:SS
                    # so a single-line trailer keyed on "Analysis ended on" DROPS
                    # "Total elapsed time". That line is not decorative:
                    # swmm_output_parser.retrieve_swmm_performance_stats_from_rpt
                    # RAISES ValueError when it is absent (there is no graceful
                    # branch), and parse_total_elapsed returns None, which silently
                    # empties the SWMM-only series in sensitivity_benchmarking.
                    # Capturing from the sentinel to EOF is bounded by construction
                    # (SWMM writes at most three lines after it) and stays idempotent,
                    # because a second pass finds no body start and returns early.
                    trailer_lines.append(line)
                    n_dropped -= 1
        if not body_started:
            if verbose:
                print(f"[reclaim] {rpt_path}: no time-series body found -- already truncated, skipping.", flush=True)
            return False
        if not trailer_lines:
            print(
                f"[reclaim] REFUSING to truncate {rpt_path}: no {_RPT_TRAILER_SENTINEL!r} line. "
                "The coupled SWMM report is not finalized, so this run is not complete and the "
                "untruncated file is the evidence of that.",
                flush=True,
            )
            return False
        tmp = rpt_path.with_suffix(rpt_path.suffix + ".hhemt-tmp")
        with open(tmp, "w") as out:
            out.writelines(head)
            out.write(_RPT_TRUNCATION_MARKER.format(n_dropped=n_dropped))
            out.writelines(trailer_lines)
        os.replace(tmp, rpt_path)
        # An in-place rewrite (os.replace of a smaller file) is a WRITE; the scenario's
        # DU sentinel is re-derived at consolidate_scenario, so it is not adjusted here.
        if verbose:
            print(f"[reclaim] truncated {rpt_path}: dropped {n_dropped} time-series line(s).", flush=True)
        return True

    @_deferred_log_writes
    def remove_after_processing(
        self,
        *,
        model_type: str,
        which: Literal["TRITON", "SWMM", "both"] = "both",
        verbose: bool = False,
    ) -> None:
        """Reclaim redundant per-scenario artifacts once the summaries are PROVABLY intact.

        Repair-and-rename of the former ``_clear_full_timeseries_outputs``, which was
        emitted by no Snakefile and therefore unreachable in production. Four defects are
        fixed here and each is load-bearing:

        1. WHERE IT FIRES. The process runner calls this only after its completion gate
           has checked, for this model, that the log records the summaries as written,
           that the summary files exist on disk, and that they open -- so all three legs
           of the proof have already passed when it runs -- and BEFORE it writes the
           d_process completion flag, so a reclaim that raises leaves no flag and the
           scenario re-runs from raws still on disk. The old call ran before those
           checks, so it cleared on the strength of the log alone.
        2. WHAT IT GATES ON. The old body re-read ``self.log.*_summary_written``; this one
           does not re-derive the proof at all -- the caller owns it, and a second, weaker
           copy of a gate is how the two drift apart.
        3. COVERAGE. The old body touched only the three ``output_tritonswmm_*`` paths, so a
           triton-only or swmm-only analysis reclaimed nothing while printing a message
           about a TRITON summary it does not have. The pairing table above covers all
           three model types.
        4. THE PERFORMANCE TIMESERIES. Absent from the old body; present in the pairing.

        The policy is read from ``cfg_analysis.remove_after_processing``, which the process
        runner loads from the PERSISTED config (the runner is a subprocess, so a
        driver-side in-memory mutation never reaches here). It NEVER re-derives intent from
        ``clear_raw``; the two are orthogonal axes.
        """
        policy = getattr(self._analysis.cfg_analysis, "remove_after_processing", "none")
        classes = self._reclaim_classes(policy)
        if not classes:
            return

        # D24 (b): the `timeseries` class is not applied here under the default policy. Resolved from the persisted
        # config (the runner is a subprocess) and passed down as arguments, so the static helpers never read it.
        # One arm applies it: consolidation off, `clear_raw` covering every enabled model and the class NAMED in a
        # `remove_after_processing` list (`timeseries_discard_arm`). The caller of this method has verified the
        # summaries (log, existence, openability) before it runs, so the series are deleted only after that check.
        cfg = self._analysis.cfg_analysis
        consolidation_on = bool(getattr(cfg, "toggle_consolidate_timeseries", False))
        _clearing = getattr(cfg, "toggle_clear_scenario_timeseries_after_consolidation", None)
        clearing_on = consolidation_on if _clearing is None else bool(_clearing)
        _enabled = getattr(self._analysis, "_get_enabled_model_types", None)
        enabled_models = list(_enabled()) if callable(_enabled) else [model_type]
        # With observation points set the consolidation reads the per-scenario gridded store even with
        # consolidation off (the observation groups are unconditional), so that store is kept until then.
        cfg_system = getattr(getattr(self._analysis, "_system", None), "cfg_system", None)
        observation_kept = getattr(cfg_system, "observation_points", None) is not None
        discard_timeseries = timeseries_discard_arm(cfg, enabled_models)
        if discard_timeseries and observation_kept:
            print(
                f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: 'timeseries' is named with "
                "consolidation off, but observation_points is set -- declining that class here. The observation "
                "groups of the consolidation read the per-scenario gridded store, which is kept until they are "
                "consolidated.",
                flush=True,
            )
            classes = tuple(c for c in classes if c != "timeseries")
            if not classes:
                return
            discard_timeseries = False
        if "timeseries" in classes:
            if discard_timeseries:
                print(
                    f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: 'timeseries' is named in "
                    "a remove_after_processing list with toggle_consolidate_timeseries off and clear_raw covering "
                    "every enabled model -- the per-scenario series are deleted now that the summaries are "
                    "verified, and no consolidated copy is written.",
                    flush=True,
                )
            elif consolidation_on and not clearing_on:
                print(
                    f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: 'timeseries' is elected "
                    "but toggle_clear_scenario_timeseries_after_consolidation is off -- declining that class. The "
                    "per-scenario series stay in the per-scenario store because clearing is off; the consolidated "
                    "tree holds a copy.",
                    flush=True,
                )
            elif consolidation_on:
                print(
                    f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: 'timeseries' discharged "
                    "by consolidation -- the per-scenario series are deleted by the consolidation's verified "
                    "clearing after the read-back, not by this step.",
                    flush=True,
                )
            else:
                print(
                    f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: 'timeseries' is elected "
                    "but toggle_consolidate_timeseries is off -- declining that class. With no consolidated "
                    "copy the per-scenario series are the processed output and exist nowhere else. Name "
                    "'timeseries' in a remove_after_processing list, with clear_raw covering every enabled "
                    "model, to delete them.",
                    flush=True,
                )

        # The raw_swmm_binaries class no-ops when clear_raw == "none", and the decline is
        # LOGGED rather than silent. Its only reader, eda.raw_byte_identity.compare_swmm_raw,
        # needs out_tritonswmm/swmm/hydraulics.out ALONGSIDE the raw H/QX/QY/MH set that
        # clear_raw governs; on a preserve-raws run those .out files are still live evidence.
        # A policy that silently declines is indistinguishable from one that ran, which is the
        # whole failure this feature's disclosure half exists to prevent.
        if "raw_swmm_binaries" in classes and self._resolve_clear_raw(None) == "none":
            print(
                f"[reclaim] scenario {self._scenario.event_iloc} model {model_type}: "
                "'raw_swmm_binaries' is elected but clear_raw == 'none' -- declining that "
                "class. eda.raw_byte_identity.compare_swmm_raw reads "
                "out_tritonswmm/swmm/*.out together with the raw H/QX/QY/MH set that "
                "clear_raw preserves, so those files are still live evidence on this run.",
                flush=True,
            )
            classes = tuple(c for c in classes if c != "raw_swmm_binaries")
            if not classes:
                return

        # coupled_rpt is TRUNCATION, not deletion, so it does not join the _reclaim_paths
        # drop set -- that set is deleted wholesale and the rpt must survive as the
        # completion signal. It is also tritonswmm-only: no other model writes
        # out_tritonswmm/swmm/hydraulics.rpt.
        truncated_rpt = False
        if "coupled_rpt" in classes and _is_coupled(model_type):
            rpt = getattr(self.scen_paths, _swmm_family.family_for(model_type).rpt_attr)
            if rpt is not None and rpt.exists():
                truncated_rpt = self._truncate_coupled_rpt(rpt, verbose)

        effective_policy = list(classes)
        removed: set[str] = set()
        series_stores: list[Path] = []
        for klass, path in self._reclaim_paths(
            model_type,
            policy=effective_policy,
            consolidation_on=consolidation_on,
            discard_timeseries=discard_timeseries,
            which=which,
        ):
            if discard_timeseries and klass.startswith("timeseries_"):
                # A series store goes with its completion flag, parts and intermediate (below), so it is not
                # deleted here path by path.
                series_stores.append(path)
                if path.exists():
                    removed.add(klass)
                continue
            if not path.exists():
                continue
            self._remove_reclaimed(path, self.scen_paths.sim_folder, verbose)
            removed.add(klass)
        if series_stores:
            self._remove_series_stores(series_stores, verbose)

        # Per-scenario disclosure ground truth, written by the ACTOR. analysis_validation's
        # CheckResult docstring (its `instrument` field) forbids deriving a provenance claim from
        # cfg_analysis; the symmetric error here would be labelling a scenario "reclaimed"
        # from the config value rather than from what this call actually removed.
        if "timeseries_triton" in removed and getattr(self.log, "full_TRITON_timeseries_cleared", None):
            self.log.full_TRITON_timeseries_cleared.set(True)
        if "timeseries_swmm" in removed and getattr(self.log, "full_SWMM_timeseries_cleared", None):
            self.log.full_SWMM_timeseries_cleared.set(True)
        if "raw_swmm_binaries" in removed and getattr(self.log, "raw_SWMM_binaries_reclaimed", None):
            self.log.raw_SWMM_binaries_reclaimed.set(True)
        if truncated_rpt and getattr(self.log, "coupled_rpt_truncated", None):
            self.log.coupled_rpt_truncated.set(True)
        return

    @property
    def TRITON_summary_processed(self) -> bool:
        """Check if TRITON summary has been created for current model log."""
        if self.log.TRITON_summary_written is not None:
            return bool(self.log.TRITON_summary_written.get())
        return False

    @property
    def SWMM_summary_processed(self) -> bool:
        """Check if SWMM summaries have been created for current model log."""
        node_ok = self.log.SWMM_node_summary_written and bool(self.log.SWMM_node_summary_written.get())
        link_ok = self.log.SWMM_link_summary_written and bool(self.log.SWMM_link_summary_written.get())
        return node_ok and link_ok


def timeseries_discard_arm(cfg_analysis, enabled_models) -> bool:
    """True iff the process runner DELETES the per-scenario series stores of the ``timeseries`` class.

    The arm is: consolidation off, ``clear_raw`` covering every enabled model, and ``remove_after_processing`` given as
    a LIST that names ``timeseries``. The election is read from the VALUE: the persisted config cannot tell an
    omitted field from a stated one, and the blanket ``all`` is the default, so only a list is an explicit election.
    The default policy with consolidation off therefore keeps the series (D24 (b)): they are then the processed
    output, and a user who wants them gone says so by naming the class. A config without a field is read as the
    keeping value of that field.
    """
    if bool(getattr(cfg_analysis, "toggle_consolidate_timeseries", True)):
        return False
    remove = getattr(cfg_analysis, "remove_after_processing", "none")
    if not isinstance(remove, (list, tuple)) or "timeseries" not in remove:
        return False
    clear_raw = getattr(cfg_analysis, "clear_raw", "none")
    if clear_raw == "none":
        return False
    return clear_raw == "all" or set(enabled_models) <= set(clear_raw)


def reclaim_scenario_scoped_classes(scen, classes, *, verbose: bool = False) -> dict[str, bool]:
    """Reclaim the four SCENARIO-SCOPED artifact classes for one scenario.

    WHY THESE FOUR AND NOT THE OTHER THREE. The selector is the per-class SCOPE
    property the source documents, not the `model_type == "tritonswmm"` fence that
    used to implement it. Five of the seven classes carried that fence and only four
    are scenario-scoped, so the fence was never the property -- it was a guard against
    three enabled models racing to unlink one file. `hydro_out`, `prep_inputs`,
    `hydrographs` and `standalone_rpt` are each documented model-INDEPENDENT (a
    scenario-prep or per-model-report artifact, not a per-model output) and move here.
    `coupled_rpt` stays per-model because no model but tritonswmm writes
    out_tritonswmm/swmm/hydraulics.rpt; `raw_swmm_binaries` stays because it reads
    out_tritonswmm/ and is gated on the per-model `clear_raw` axis; `timeseries` is
    per-model by construction.

    WHY NO `_unrun` GUARD HERE. Both callers supply a stronger precondition.
    `rule consolidate_scenario` fans in on `d_process_{m}` for every enabled model;
    both that flag and the `c_run_{m}` it depends on are SUCCESS markers -- each runner
    refuses to write its flag and returns 1 on failure -- so arrival from it entails
    that every enabled model both RAN and PROCESSED.
    `consolidate_workflow.reclaim_unconsolidated_scenarios` reaches events that have no
    per-scenario consolidate flag, and calls this only after
    `summary_paths.scenario_summaries_present` confirms every enabled model's summaries
    are present (its SKIP 2). That is strictly stronger than the retired runtime guard, which
    tested run-completion only and inherited its soundness from a predicate that was a
    fixed point until 2026-08-31. A second, derivative gate behind a structural one is
    a second thing to keep true, not defence in depth.

    NOTE FOR THE NEXT READER, so it is not re-derived: constructing the
    `TRITONSWMM_scenario` this takes runs `_create_directories()`, which mkdirs `dats/`
    and `extbc/` -- two of the three paths `prep_inputs` removes. Nothing reads their
    existence as an inputs-present predicate (checked), so the consequence is bounded
    to empty directories reappearing after the reclaim empties them.

    Returns a per-class outcome map so the CALLER records what was actually removed
    rather than what the config elected -- the same actor-writes-the-record rule the
    per-model disclosure block follows.
    """
    scenario_dir = Path(scen.scen_paths.sim_folder)
    _P = TRITONSWMM_sim_post_processing
    reclaimed_hydro_out = False
    removed_prep_inputs = False
    removed_hydrographs = False
    removed_standalone_rpt = False

    # hydro.out is the SWMM hydrology output that write_hydrograph_files reads to build
    # TRITON's inflow hydrographs. It is safe to reclaim ONLY because that function has an
    # already-written gate: without the gate, every subsequent re-prep would
    # re-open this file and fail. Do NOT enable this class in a tree whose
    # swmm_runoff_modeling.py predates that gate.
    if "hydro_out" in classes:
        _hydro_out = Path(str(scen.scen_paths.swmm_hydro_inp).replace(".inp", ".out"))
        if _hydro_out.exists():
            _P._remove_reclaimed(_hydro_out, scenario_dir, verbose)
            reclaimed_hydro_out = True

    # T0 -- regenerable by prepare_scenario template-fill, no solver. No capture gate:
    # nothing is lost that a re-prep cannot rebuild from persistent inputs.
    if "prep_inputs" in classes:
        for _p in (
            scen.scen_paths.dir_weather_datfiles,
            scen.scen_paths.extbc_dir,
            scen.scen_paths.weather_timeseries,
        ):
            if _p is not None and Path(_p).exists():
                _P._remove_reclaimed(Path(_p), scenario_dir, verbose)
                removed_prep_inputs = True

    # T1 -- CAPTURE-GATED, and the gate is the whole safety property.
    if "hydrographs" in classes:
        _cap = Path(scen.scen_paths.sim_folder) / "processed" / "hydrology_inflow_summary.zarr"
        if _P._capture_landed(_cap) or _P._hydrology_capture_consolidated(scen):
            for _p in (scen.scen_paths.hyg_timeseries, scen.scen_paths.hyg_locs):
                if _p is not None and Path(_p).exists():
                    _P._remove_reclaimed(Path(_p), scenario_dir, verbose)
                    removed_hydrographs = True
        elif verbose:
            print(
                f"[reclaim] scenario {scen.event_iloc}: 'hydrographs' elected but "
                f"the capture at {_cap} is absent or unopenable and the log records no consolidation of it -- "
                "declining. Re-run processing after the capture lands.",
                flush=True,
            )

    # T2 -- full.rpt is TRUNCATED (five live consumers read its head or trailer, and one
    # RAISES on a missing 'Total elapsed time'). hydro.rpt is capture-then-DELETE: the
    # truncator is a provable no-op on it (no time-series body) and 39% of it is the
    # Subcatchment Runoff Summary, the only per-subcatchment runoff-volume and
    # hydrology-continuity record on disk.
    if "standalone_rpt" in classes:
        _full_rpt = scen.scen_paths.swmm_full_rpt_file
        if _full_rpt is not None and Path(_full_rpt).exists():
            if _P._truncate_coupled_rpt(Path(_full_rpt), verbose):
                removed_standalone_rpt = True
        _hydro_rpt = Path(str(scen.scen_paths.swmm_hydro_inp).replace(".inp", ".rpt"))
        _hydro_cap = Path(scen.scen_paths.sim_folder) / "processed" / "hydrology_rpt_summary.zarr"
        if _hydro_rpt.exists() and not _P._capture_landed(_hydro_cap):
            from hhemt.swmm_output_parser import parse_hydrology_rpt_summary

            # The capture is written ONLY when it carries what the model declares. An
            # empty-but-openable store satisfies _capture_landed, so writing one here
            # would delete the .rpt on the strength of a capture holding nothing --
            # `parse_hydrology_rpt_summary` returns exactly that on a section it cannot
            # recognize, and its empty return is DELIBERATELY legal (a zero-subcatchment
            # hydrology model), so the parser cannot be the place this is caught.
            # Omit-rather-than-write-empty is the convention the `hydrographs` capture
            # already follows (swmm_runoff_modeling: `if not d_node_capture: return`),
            # which is why _capture_landed needs no change: absence IS the signal.
            #
            # The parse is guarded because it RAISES on a report it cannot read, one line
            # above the decision that would otherwise decline -- measured: a trailer-less
            # report gives `ValueError: Analysis end line not found in RPT file.`, and a
            # walltime-killed SWMM leaves precisely that file. Unguarded, a disk-hygiene
            # step fails rule consolidate_scenario over data whose validity is gated
            # elsewhere (the c_run flags and model_run_completed, not this parse). An
            # unreadable report IS the unavailable case, so it routes to the same decline.
            _ds = None
            _parse_error = None
            try:
                _ds = parse_hydrology_rpt_summary(_hydro_rpt, f_inp=scen.scen_paths.swmm_hydro_inp)
            except Exception as _exc:  # noqa: BLE001 -- any unreadable report is UNAVAILABLE
                _parse_error = f"{type(_exc).__name__}: {_exc}"
            _declared = _P._declared_nonzero_subcatchments(scen.scen_paths.swmm_hydro_inp)
            _captured = 0 if _ds is None else int(_ds.sizes.get("subcatchment_id", 0))
            if _ds is not None and _declared is not None and _captured == _declared:
                _hydro_cap.parent.mkdir(parents=True, exist_ok=True)
                # Written without the `_write_output` choke point, so the unit of every variable is stamped
                # here: the store is a stored output like the others and a variable with no unit is a defect.
                apply_cf_attributes(_ds, "hydrology_rpt_summary")
                write_zarr(_ds, _hydro_cap, chunks=None, encoding={})
                # A WRITE; the scenario's DU sentinel is re-derived at consolidate_scenario.
            elif verbose:
                # THREE reasons and THREE remedies, built together. Splitting the reason
                # while appending one remedy to all three is the shape this replaced: on a
                # count mismatch the report parsed fine, so "re-run processing once the
                # report parses" is false and re-running reproduces the identical decline
                # forever; on a missing [SUBCATCHMENTS] section the report is not
                # implicated at all; and an unparseable report needs the SIM re-run, not
                # processing. A remedy that is wrong for two of three cases is worse than
                # none, because it is actionable and the action does not work.
                if _parse_error is not None:
                    _why = f"the report did not parse ({_parse_error})"
                    _fix = (
                        "the simulation most likely did not finish -- check its log for a "
                        "walltime kill and re-run the SIMULATION; re-running processing "
                        "alone cannot repair an incomplete report"
                    )
                elif _declared is None:
                    _why = "the hydrology .inp declares no readable [SUBCATCHMENTS] section"
                    _fix = (
                        "the report is not implicated -- check scenario preparation, since "
                        "the .inp is not the file this reclaim expects"
                    )
                else:
                    _why = f"the capture holds {_captured} subcatchment(s) against {_declared} declared"
                    _fix = (
                        "the report parsed completely, so re-run PROCESSING for this "
                        "scenario; the capture is short, not unreadable"
                    )
                print(
                    f"[reclaim] scenario {scen.event_iloc}: 'standalone_rpt' elected but "
                    f"{_why} -- declining to capture, so hydro.rpt is kept. {_fix}.",
                    flush=True,
                )
        if _hydro_rpt.exists() and _P._capture_landed(_hydro_cap):
            _P._remove_reclaimed(_hydro_rpt, scenario_dir, verbose)
            removed_standalone_rpt = True

    return {
        "hydro_out": reclaimed_hydro_out,
        "prep_inputs": removed_prep_inputs,
        "hydrographs": removed_hydrographs,
        "standalone_rpt": removed_standalone_rpt,
    }


#: Name of the per-``event_iloc`` COORDINATE carrying the across-ALLOCATIONS
#: column-set finding. The shape is settled rather than chosen: a per-member
#: ``attrs`` stamp is DELETED by ``processing_analysis.py``'s
#: ``combine_attrs="drop_conflicts"`` join precisely when the members disagree --
#: which is the case being detected -- and a SCALAR coord is wrong under every
#: available reading of the concat defaults. The dimensioned ``event_iloc`` coord is
#: the toolkit's own idiom (the per-``event_iloc`` producing-sha coordinates
#: ``_write_output`` attaches) and is the ONE shape that survives BOTH joins a site-1 record
#: must cross: the pandas concat here, and the later ``xr.concat`` across members.
PERF_COLUMN_SET_COORD: str = "perf_column_set_across_allocations"

#: TRANSPORT ONLY, never the record. ``event_iloc`` does not exist inside
#: ``_aggregate_perf_tseries`` -- it is assigned by the caller at
#: ``_export_performance_tseries`` -- so a coord written here would be SCALAR by
#: construction. The aggregator therefore carries its one statement out on the
#: returned Dataset's ``attrs``, which is safe on exactly that hop because no combine
#: runs between the aggregator's return and the caller's ``expand_dims``. The caller
#: POPS it onto the coord, so exactly one carrier reaches disk.
_PERF_COLUMN_SET_ATTR: str = "_hhemt_perf_column_set_finding"

#: Sentinel written when an artifact predates this guard. NEVER backfilled onto a
#: historical store: the raw ``performance{N}.txt`` inputs a truthful value would have
#: to be recomputed from are routinely reclaimed by ``clear_raw``, so a backfill could
#: only fabricate a verdict. Same ground V0016/V0017 record for their own no-op bodies.
NAME_SET_UNKNOWN: str = "unknown (produced before the column-set guard shipped)"


def diagnose_name_set_heterogeneity(
    labels: Sequence[str],
    name_sets: Sequence[object],
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Diagnose column/variable-set heterogeneity across the objects about to be joined.

    Returns ``(union, short)``: ``union`` is every name seen across all objects, sorted;
    ``short`` maps each label whose object LACKS at least one union member to the sorted
    names it lacks. A homogeneous population yields an empty ``short``.

    This is the primitive both join sites share, and it is deliberately pure -- it takes
    name sets rather than frames or Datasets -- so the detection can be exercised without
    a pipeline. It is immune to what defeats the arithmetic identity check: NAMES survive
    ``sum`` and ``max``, which reduce over dims rather than over variables, whereas
    ``SWMM_XFER + SWMM_MPI + SWMM_STEP + SWMM_OTHER == SWMM`` holds only on an emitted
    PER-RANK row and is destroyed by the slowest-rank reduction (it overshoots on every
    multi-rank member, so it fires where nothing is wrong and points the wrong way).
    """
    sets = [frozenset(ns) for ns in name_sets]  # type: ignore[arg-type]
    union: frozenset[str] = frozenset().union(*sets) if sets else frozenset()
    short = {label: tuple(sorted(union - s)) for label, s in zip(labels, sets, strict=True) if union - s}
    return tuple(sorted(union)), short


def format_missing_names(names: Sequence[str], *, max_named: int = 8) -> str:
    """Render a missing-name list bounded in length.

    The finding is written into a stored coordinate value, so an unbounded enumeration
    over a 144-checkpoint member would put kilobytes of filenames into every consolidated
    tree. Bounded, and the overflow is COUNTED rather than dropped silently.
    """
    names = list(names)
    if len(names) <= max_named:
        return ", ".join(names)
    return ", ".join(names[:max_named]) + f", +{len(names) - max_named} more"


#: Opening of the no-heterogeneity finding. Shared by the PRODUCER below and by
#: ``column_set_verdict``, deliberately, so the one consumer that has to recognize the
#: uniform case cannot drift from the one site that writes it. Changing the wording here
#: changes both at once; changing it in only one of them is not expressible.
_UNIFORM_FINDING_PREFIX: str = "uniform: "


def describe_allocation_column_sets(labels: Sequence[str], column_sets: Sequence[object]) -> str:
    """The site-1 finding: one statement about this member's own allocation set.

    Says WHAT is missing, WHERE, and WHAT IT COSTS a downstream reader, because the
    acceptance condition is that the finding reach a reader of the PUBLISHED artifacts --
    and a reader of a consolidated tree has neither the source nor the runtime log.
    """
    union, short = diagnose_name_set_heterogeneity(labels, column_sets)
    n = len(labels)
    if not short:
        return f"{_UNIFORM_FINDING_PREFIX}all {n} performance{{N}}.txt file(s) carry the same {len(union)} column(s)"
    first_short = next(lbl for lbl in labels if lbl in short)
    missing_any = sorted({m for ms in short.values() for m in ms})
    return (
        f"HETEROGENEOUS across allocations: {len(short)} of {n} performance{{N}}.txt file(s) "
        f"lack column(s) {format_missing_names(missing_any)} (first: {first_short}). "
        "Those columns are NaN-filled for the reporting steps the short files cover, so "
        "every downstream sum over them is SHORT by the omitted steps while Total / "
        "Simulation / Init remain correct. Most likely this simulation resumed across a "
        "solver rebuild that changed the emitted timer set."
    )


#: The single value every no-heterogeneity member reduces to on a PANDAS surface. It is a
#: constant by construction, which is the whole reason it exists -- see ``column_set_verdict``.
UNIFORM_COLUMN_SET_VERDICT: str = "uniform across allocations"


def column_set_verdict(finding: str | None) -> str | None:
    """Reduce a stored column-set finding to a value that varies ONLY with the outcome.

    WHY THIS EXISTS, because the mapping looks redundant until you know. The stored finding
    is a SENTENCE, and its uniform form embeds ``len(labels)`` -- and ``labels`` is
    ``df_labels``, appended once per PARSED ``performance{N}.txt`` CHECKPOINT file, not once
    per allocation (three branches in that loop ``continue`` before the append: a 0-byte
    file from a kill, a malformed file from a concurrent-writer interleave, and a
    non-matching filename). So two members that agree PERFECTLY on their column set carry
    DIFFERENT stored strings whenever they ran different numbers of reporting steps, or
    whenever one of them lost a checkpoint. Measured: an identical 3-column set over 1 label
    versus 2 labels yields "uniform: all 1 ..." and "uniform: all 2 ...".

    That defeats a mechanism keeping this out of a homogeneous analysis's rendered
    appendix. ``report_renderers/scenario_status_appendix.py`` hid a column whose
    ``nunique(dropna=False)`` was 1; on the raw strings it is 2, so the column rendered on
    an analysis with no heterogeneity anywhere, where it carries no information.
    Mapping through here collapses every uniform member to one constant.

    THE COLLAPSE IS NECESSARY AND IS NOT SUFFICIENT, and this paragraph previously claimed
    it was sufficient -- that the hide predicate would then do what the appendix needs
    "without the renderer learning anything about this column". That is FALSE and is
    retired here rather than deleted, because the reasoning that produced it is the
    reasoning a future reader will repeat. A cardinality test reads only HOW MANY distinct
    values a column holds. A one-member analysis whose sole member is uniform must HIDE the
    column, and a one-member analysis whose sole member is heterogeneous must SHOW it, and
    both hold exactly one distinct value. No cardinality-only predicate is correct on both,
    so NO change to what this function returns can make the column hide exactly when no
    member is heterogeneous, by itself -- remapping
    the null, ignoring nulls, or collapsing the verdicts differently all change WHICH
    values appear and none of them changes that count. The whole value-domain family is
    excluded as a family.

    SO THE RENDERER IS COLUMN-AWARE, BY NECESSITY.
    ``report_renderers/scenario_status_appendix.py::_keep_column`` reads this column's
    VALUES: it recognizes ``UNIFORM_COLUMN_SET_VERDICT`` and ``NAME_SET_UNKNOWN`` by name
    and shows the column only when some member carries neither. The collapse below still
    earns its place and must not be removed as newly redundant -- without it the uniform
    members carry one distinct string PER CHECKPOINT COUNT, and the renderer's
    set-membership test would recognize none of them.

    WHAT IS DELIBERATELY NOT COLLAPSED. The heterogeneous finding passes through VERBATIM:
    it is the statement a reader needs, it names which files are short and what it costs
    them, and flattening it to a flag would strand that reader with a boolean and no route
    to the full text. ``NAME_SET_UNKNOWN`` also passes through unchanged -- it is already a
    constant, so it cannot reintroduce the count variance, and it is a DIFFERENT claim from
    "uniform" (we did not measure, versus we measured and nothing was short) that must not
    be laundered into one. An absent finding maps to ``None``, never to a sentinel: a member
    consolidated before the coordinate shipped carries no stamp at all, and inventing one
    here would assert a record no artifact holds.

    THE ZARR IS NOT TOUCHED BY ANY OF THIS. The stored coordinate keeps the full sentence,
    count included; this function governs only what a pandas column carries.
    """
    if finding is None:
        return None
    return UNIFORM_COLUMN_SET_VERDICT if finding.startswith(_UNIFORM_FINDING_PREFIX) else finding


def stamp_perf_column_set(ds: xr.Dataset) -> xr.Dataset:
    """Move the transported site-1 finding onto the dimensioned ``event_iloc`` coord.

    MUST be called only AFTER ``expand_dims("event_iloc")``: the whole point of the shape
    is that the coord is dimensioned, and stamping before the dim exists produces the
    SCALAR coord the design prohibits. Extracted as a free function so the shape clause of
    the construction check can be evaluated on the stamped object directly, without
    standing up a ``TRITONSWMM_sim_post_processing``.
    """
    if "event_iloc" not in ds.dims:
        raise ProcessingError(
            "stamp performance column-set record",
            filepath=None,
            reason=(
                "stamp_perf_column_set was called on a Dataset with no 'event_iloc' DIM. "
                "The record must be a DIMENSIONED event_iloc coordinate; a scalar coord "
                "does not survive the across-member concat. Call this after expand_dims."
            ),
        )
    finding = str(ds.attrs.pop(_PERF_COLUMN_SET_ATTR, NAME_SET_UNKNOWN))
    return ds.assign_coords({PERF_COLUMN_SET_COORD: ("event_iloc", [finding])})


def _aggregate_perf_tseries(
    raw_perf_dir: Path,
    min_per_tstep: float = 1.0,
    *,
    resume_steps: Sequence[int],
) -> xr.Dataset:
    """Parse per-checkpoint ``performance{N}.txt`` files into an :class:`xr.Dataset`
    of corrected per-rank deltas.

    The diff fix vs the pre-V0008 implementation: prior code called ``pd.diff()`` on a
    ``(timestep, Rank)`` MultiIndex frame, which crossed rank boundaries and produced
    inter-rank-skew rather than per-rank deltas. ``groupby(level='Rank').diff()`` keeps
    the diff within each rank's checkpoint sequence.

    Module-level so the V0008 migration and the production ``_export_performance_tseries``
    aggregator share one source of truth. The optional ``min_per_tstep`` argument lets
    production preserve its prior coord-value semantics (``timestep = filename_int *
    min_per_tstep``); the default ``1.0`` matches V0008's prescription and the
    regression-test fixtures.
        ``resume_steps`` is REQUIRED and keyword-only, deliberately: it is the caller's
    ``TRITONSWMM_model_log.resume_reporting_tsteps`` (``[]`` when the sim never resumed).
    There is no default and no inference fallback -- a defaulted value would let a caller
    silently reintroduce the ``(deltas <= 0).all(axis=1)`` guess this parameter replaces,
    which is the failure mode the parameter exists to make impossible.
    """
    import re

    files = sorted(
        raw_perf_dir.glob("performance*.txt"),
        key=lambda f: int(re.search(r"(\d+)", f.name).group(1) or 0) if re.search(r"(\d+)", f.name) else 0,
    )
    files = [f for f in files if re.search(r"performance(\d+)", f.name)]
    if not files:
        raise FileNotFoundError(f"Performance directory {raw_perf_dir} contains no performance{{N}}.txt files.")

    # Integer reporting-step index of every file actually parsed. The reset-row
    # selection below joins on THIS, never on the `timestep` coord: that coord is
    # `tstep_iloc * min_per_tstep` where `min_per_tstep = TRITON_reporting_timestep_s/60`,
    # which is not exactly representable when the reporting interval is not a clean
    # multiple of 60 s -- a float `.loc[]` lookup would then match nothing and drop the
    # correction silently.
    tstep_ilocs_seen: set[int] = set()
    dfs = []
    # Parallel to `dfs` and appended at the same site, so the detection below can NAME
    # which checkpoint files are short rather than only counting them. A finding that
    # says "some file is missing a column" costs the reader the search the guard exists
    # to save.
    df_labels: list[str] = []
    perfs_with_negatives: list[str] = []
    empty_perfs: list[str] = []
    malformed_perfs: list[tuple[str, str]] = []
    dfs_with_negatives: list[pd.DataFrame] = []
    for f in files:
        m = re.search(r"performance(\d+)", f.name)
        if m is None:
            continue
        if f.stat().st_size == 0:
            # A hard kill (walltime, SIGKILL, or the deterministic multi-resume
            # harness) can leave a 0-byte performance{N}.txt — the perf dump for a
            # checkpoint created but killed before any row was written. It carries
            # no timing data; skip it (the wallclock series simply omits that
            # reporting step, which the per-rank diff/reset logic below already
            # tolerates) rather than let pandas.read_csv raise EmptyDataError and
            # fail the whole process rule. Empirically: synth_cc_resume_triton
            # member_gpu_1_r1 left performance110.txt at 0 bytes of 144 perf files.
            empty_perfs.append(str(f))
            continue
        tstep_iloc = int(m.group(1))
        # Parse BEFORE recording the iloc. Ordering is load-bearing: `tstep_ilocs_seen`
        # feeds the ledger-driven reset-row join below, which converts an iloc to a
        # `timestep` coord and looks it up in `full.index`. Recording an iloc whose
        # file was then skipped yields a coord that is absent from the index, `idx`
        # comes back empty, and the resume correction is dropped SILENTLY -- the exact
        # failure the join's own comment was written to prevent. The 0-byte branch above
        # avoids this by `continue`-ing before the add; this branch must too.
        try:
            df_ranks, _ = parse_performance_file(f)
        except ProcessingError as exc:
            # A concurrent-writer interleave (see parse_performance_file's structural
            # validation). Skip this checkpoint rather than fail the whole process rule:
            # the per-rank `groupby(level='Rank').diff()` below telescopes across a gap,
            # so omitting one reporting step of ~1081 leaves the cumulative sum intact.
            # Measured incidence 10/1080 and 3/1080 across two synth_sensitivity trees.
            # Raising instead would cost the member its `d_process` flag and, with
            # it, the whole fixture tree.
            malformed_perfs.append((str(f), exc.reason or str(exc)))
            continue
        tstep_ilocs_seen.add(tstep_iloc)
        df_ranks = df_ranks.reset_index()
        df_ranks["timestep"] = tstep_iloc * min_per_tstep
        df_ranks = df_ranks.set_index(["timestep", "Rank"])
        dfs.append(df_ranks)
        df_labels.append(f.name)
        if (df_ranks < 0).any().any():
            perfs_with_negatives.append(str(f))
            dfs_with_negatives.append(df_ranks)

    if perfs_with_negatives:
        all_files = "\n    - ".join(perfs_with_negatives)
        warnings.warn(
            (
                f"Negative times encountered in {len(perfs_with_negatives)} performance.txt files.\n"
                f"E.g., {perfs_with_negatives[0]}:\n{dfs_with_negatives[0].to_markdown()}\n"
                "This is a known issue in some versions of TRITON-SWMM that should\n"
                " not cause significant bias in performance measurement.\n"
                f" Files with negative time values: {all_files}"
            ),
            UserWarning,
            stacklevel=2,
        )

    if empty_perfs:
        warnings.warn(
            (
                f"Skipped {len(empty_perfs)} empty (0-byte) performance.txt file(s) "
                "left by a hard kill (walltime / SIGKILL / deterministic-resume harness); "
                "the wallclock series omits those reporting steps.\n"
                f" Skipped files: {chr(10).join('    - ' + p for p in empty_perfs)}"
            ),
            UserWarning,
            stacklevel=2,
        )

    if malformed_perfs:
        _detail = chr(10).join(f"    - {p}: {why}" for p, why in malformed_perfs)
        warnings.warn(
            (
                f"Skipped {len(malformed_perfs)} MALFORMED performance.txt file(s) in "
                f"{raw_perf_dir}; the wallclock series omits those reporting steps.\n"
                "These files are the on-disk fingerprint of TWO PROCESSES writing this "
                "performance directory CONCURRENTLY -- each writing from offset 0 with "
                "a slightly different formatted length, leaving one writer's overhang "
                "behind. TRITON's own writer truncates (output.h uses a default-mode "
                "std::ofstream), so a single process cannot produce this. Treat it as "
                "evidence of duplicate simulation execution for this scenario (two "
                "copies of the simulation running against the same scenario directory "
                "at once), NOT as a TRITON output-format bug. Every other artifact this sim wrote "
                "is under the same doubt; the performance dump is merely the only one "
                "where the interleave is textually visible.\n"
                f" Skipped files:\n{_detail}"
            ),
            UserWarning,
            stacklevel=2,
        )

    if not dfs:
        # Every file was skipped (0-byte and/or malformed). `pd.concat([])` raises an
        # opaque `ValueError: No objects to concatenate` two frames below the real
        # cause; the `if not files:` guard above covers "no files on disk", not "all
        # files skipped". Reachable through the ALREADY-SHIPPED 0-byte branch alone, so
        # this hole predates the malformed branch, which merely widens it.
        raise ProcessingError(
            "aggregate TRITON performance time series",
            filepath=Path(raw_perf_dir),
            reason=(
                f"all {len(empty_perfs) + len(malformed_perfs)} performance{{N}}.txt "
                f"file(s) were skipped ({len(empty_perfs)} empty, "
                f"{len(malformed_perfs)} malformed); no timing data remains to "
                "aggregate."
            ),
        )

    # COLUMN-SET HETEROGENEITY DETECTION -- SITE 1, immediately before the join.
    #
    # WHY HERE AND NOWHERE ELSE: `dfs` is still a LIST of frames each carrying its own
    # header. One line below, `pd.concat` performs its default OUTER join and NaN-fills
    # any column a frame lacks, and from that moment the distinction between "this
    # allocation never emitted the column" and "this allocation emitted it as NaN" does
    # not exist in the data. This is the last frame in which the question is answerable.
    #
    # WHY NOT THE ARITHMETIC IDENTITY: `SWMM_XFER + SWMM_MPI + SWMM_STEP + SWMM_OTHER ==
    # SWMM` closes only on an emitted PER-RANK row. `_export_performance_summary` reduces
    # with `.sum(dim="timestep").max(dim="Rank")`, and `max` applies PER VARIABLE, so
    # post-reduction the children OVERSHOOT their parent on every multi-rank member --
    # the identity fires where nothing is wrong, and in the mixed case it points the
    # other way. Names survive both reductions; the identity does not. The identity is
    # NOT the detector.
    #
    # DELIVER, DO NOT STOP. This records and continues. The condition describes data
    # already on disk rather than an operator error caught before cost, and the columns
    # that ARE short are the SWMM decomposition, never Total / Simulation / Init -- so
    # refusing here would make the consolidated tree unbuildable for exactly the corpus
    # whose headline figure is intact. Raising would also cost the member its d_process
    # flag, the same cost the malformed-checkpoint branch above declines to pay.
    _column_set_finding = describe_allocation_column_sets(df_labels, [df.columns for df in dfs])

    full = pd.concat(dfs).sort_index()
    # Per-rank diff (BUGFIX V0008): keep within each rank's checkpoint sequence.
    deltas = full.groupby(level="Rank").diff()
    # First checkpoint per rank produces NaN from groupby.diff() — fill with the
    # absolute cumulative at that first checkpoint (TRITON starts the timer at
    # process construction; see triton.h:362).
    first_per_rank = full.groupby(level="Rank").head(1)
    deltas.loc[first_per_rank.index, :] = first_per_rank
    # LEDGER-DRIVEN reset correction. `resume_steps` is the caller's
    # `TRITONSWMM_model_log.resume_reporting_tsteps` — the REALIZED reporting step of
    # each hotstart resume, appended in run_simulation.py's hotstart branch BEFORE the
    # attempt launches. It is the ONLY admissible source: inferring resets from the
    # perf data itself is foreclosed, because the inferred predicate
    # `(deltas <= 0).all(axis=1)` requires EVERY column to decrease and `Init` INCREASES
    # at a real boundary (the restarted process re-pays init: measured 0.05694 -> 0.07816
    # on member_serial_6_r1). One positive column defeated `.all()` and a whole segment was
    # subtracted instead of added -- 56 of 112 sims on the synth_cc campaign, every
    # resumed sim on both models.
    #
    # Join: TRITON writes config_N.cfg 1-based contiguous and performance{N}.txt shares
    # that index, so a resume FROM step t produces its first post-restart checkpoint at
    # the smallest surviving index > t. Selection is on the INTEGER file index captured
    # during the parse loop, NEVER on the `timestep` coord -- that coord is
    # `tstep_iloc * min_per_tstep` and is not exactly representable when the reporting
    # interval is not a clean multiple of 60 s, so a float `.loc[]` lookup would match
    # nothing and drop the correction silently.
    reset_ilocs: set[int] = set()
    for _t in sorted({int(v) for v in resume_steps}):
        _after = [i for i in sorted(tstep_ilocs_seen) if i > _t]
        if _after:
            reset_ilocs.add(_after[0])
        else:
            warnings.warn(
                f"Resume ledger names a resume at reporting step {_t}, but no "
                f"performance{{N}}.txt survives above it in {raw_perf_dir}. That attempt "
                "wrote no checkpoint (hard kill before the first dump); no reset row to "
                "correct.",
                UserWarning,
                stacklevel=2,
            )
    # Compare in the SAME space the index was built in. `reset_ilocs` holds raw
    # performance{N}.txt file indices, but `full.index`'s first level is
    # `timestep = tstep_iloc * min_per_tstep` (the assignment in the parse loop above), so
    # comparing `int(t)` against a file index silently matches NOTHING whenever
    # min_per_tstep != 1.0 -- and production passes TRITON_reporting_timestep_s / 60, which
    # is 1.0 only for a 60 s reporting interval, while every test
    # and the V0018 migration use the 1.0 default, which is the one value where the two
    # spaces coincide. Measured: member_serial_6_r1 produced 89.51 s (the pure telescope to
    # performance144.txt) instead of 409.30 s, with a correct ledger and correct raw.
    # Deriving the coords by the identical multiplication keeps float equality exact even
    # when min_per_tstep is not representable, because both sides are the same product of
    # the same operands.
    _reset_coords = {iloc * min_per_tstep for iloc in reset_ilocs}
    idx = full.index[[t in _reset_coords for t, _ in full.index]]
    deltas.loc[idx, :] = full.loc[idx, :]

    # Reconciliation, NOT a fallback. The ledger decides; the data only corroborates.
    # `resume_reporting_tsteps` is cumulative and is never reset, so a sim that resumed,
    # lost its checkpoints, then ran FRESH to completion carries a stale list (the same
    # staleness channel documented for its sibling `n_resumes`). Surface the disagreement
    # loudly rather than silently mis-summing, and do NOT re-derive resets from the data.
    _wallclock_drop = (deltas["Total"] < 0) if "Total" in deltas.columns else None
    if _wallclock_drop is not None and bool(_wallclock_drop.any()):
        _unclaimed = sorted({int(t) for t, _ in deltas.index[_wallclock_drop]})
        warnings.warn(
            f"Cumulative 'Total' decreases at reporting step(s) {_unclaimed} in "
            f"{raw_perf_dir}, but the resume ledger claims resumes only at "
            f"{sorted({int(v) for v in resume_steps})}. The ledger is authoritative and "
            "was NOT overridden; these rows remain uncorrected. Most likely the analysis "
            "was re-run without start_from_scratch, leaving a stale "
            "resume_reporting_tsteps.",
            UserWarning,
            stacklevel=2,
        )
    _ds_out = deltas.to_xarray()
    # TRANSPORT, not the record -- see `_PERF_COLUMN_SET_ATTR`. The caller pops this onto
    # the dimensioned event_iloc coord as soon as that dim exists. Attrs survive
    # everywhere EXCEPT a combine, and there is no combine between this return and that
    # stamp, which is the whole (and only) hop this carrier has to be safe on.
    _ds_out.attrs[_PERF_COLUMN_SET_ATTR] = _column_set_finding
    return _ds_out


def _aggregate_perf_summary(
    raw_perf_dir: Path,
    min_per_tstep: float = 1.0,
    *,
    resume_steps: Sequence[int],
) -> xr.Dataset:
    """Reduce per-rank deltas to a slowest-rank wallclock summary.

    Computes ``_aggregate_perf_tseries(...).sum(dim='timestep', skipna=False)
    .max(dim='Rank')`` — the ``skipna=False`` is not incidental: it is what makes a
    column that only SOME allocations emitted reduce to NaN rather than to a finite,
    understated number. The max is deliberately left at its default; the asymmetry is
    argued in full at the inline reduction in ``_export_performance_summary``. The
    ``max(Rank)`` reduction is the slowest-rank cumulative per Hager-Wellein 2011 ch.5
    convention. Module-level so the V0008 migration and the regression test share one
    source of truth with the corrected aggregator.

    Note: the production instance method ``_export_performance_summary`` does NOT call
    this helper; it carries its own inline copy of the same ``max(Rank)`` reduction, kept
    in step with this one (see the comment below).
        ``resume_steps`` is REQUIRED and keyword-only, matching ``_aggregate_perf_tseries``
    exactly. The symmetry is load-bearing, not stylistic: this function's whole body
    forwards to that one, so a DEFAULT here would let ``_aggregate_perf_summary(dir)``
    keep compiling while silently supplying an empty ledger to a required parameter --
    reintroducing, one layer up, the very guess the required parameter removes. Callers
    pass ``[]`` only when they positively know the sim never resumed.
    """
    ds = _aggregate_perf_tseries(raw_perf_dir, min_per_tstep=min_per_tstep, resume_steps=resume_steps)
    # KEPT IN STEP WITH `_export_performance_summary`'s inline reduction DELIBERATELY. The
    # two are duplicated rather than one calling the other (the instance method was never
    # routed through this helper), so a `skipna` change applied to
    # only one of them leaves the OTHER understating -- and this is the arm the V0008 and
    # V0018 migrations call, so the untouched arm would re-write an understated number onto
    # a tree those migrations exist to repair. The full rationale for the asymmetry between
    # the two reductions is at the inline site; it is not restated here so the two cannot
    # drift as prose.
    # `keepdims=True` MUST MATCH the inline site's form. The full rationale for retaining
    # `Rank` as a size-one dimension -- the CF-1.13 section 7.3 / 7.3.2 admissibility
    # argument, the two measured defects in the scalar alternative, and the measured
    # shape-tolerance of both consumers -- is at the inline site and is not restated here so
    # the two cannot drift as prose. This is the arm the V0008 and V0018 migrations call, so a
    # form applied to only one of the two would re-write the OTHER shape onto a tree those
    # migrations exist to repair.
    _summed = ds.sum(dim="timestep", skipna=False)
    _out = _summed.max(dim="Rank", keepdims=True)

    # THE RANK-COHERENT AND MIN FAMILIES, DUPLICATED FROM `_export_performance_summary` FOR
    # THE SAME REASON THE REDUCTION ABOVE IS. The full rationale -- why the selector stays at
    # the default `skipna`, why the all-NaN case is guarded rather than left to raise, why the
    # selection is a mask-and-reduce rather than `isel`, and why `coherent_rank` is float -- is
    # stated ONCE at the inline site and is deliberately not restated here, so the two cannot
    # drift as prose. What they MUST not drift as is CODE: the block below is byte-identical to
    # the inline one modulo indentation and the target name, and
    # `tests/test_perf_rank_coherent_family.py::test_both_reduction_sites_agree_on_one_input`
    # drives both sites over one input and asserts identical output, so a one-sided edit is a
    # red test rather than an invisible divergence.
    if "Total" in _summed.data_vars:
        _rank_pos = xr.DataArray(np.arange(_summed.sizes["Rank"]), dims="Rank")
        _selectable = _summed["Total"].notnull().any(dim="Rank")
        _chosen = _rank_pos == _summed["Total"].fillna(-np.inf).argmax(dim="Rank")
        _coherent = _summed.where(_chosen).max(dim="Rank")
        for _name in _summed.data_vars:
            _out[f"{_name}_coherent"] = _coherent[_name].where(_selectable)
            _out[f"{_name}_min"] = _summed[_name].min(dim="Rank")
        _out["coherent_rank"] = _summed["Rank"].where(_chosen).max(dim="Rank").where(_selectable)
        _out["n_ranks"] = xr.full_like(_selectable, _summed.sizes["Rank"], dtype="int64")

    return _out


def parse_performance_file(filepath):
    """
    Parse a TRITON-SWMM performance metrics file.

    Returns a tuple containing:
    - DataFrame with performance metrics for each MPI rank
    - Series with average performance metrics

    Parameters
    ----------
    filepath : str or Path
        Path to the performance.txt file

    Returns
    -------
    tuple
        (df_ranks, s_average) where:
        - df_ranks: DataFrame with rank-specific performance metrics
          Index: Rank number (int), Columns: performance metric names (str)
        - s_average: Series with average performance metrics
          Index: performance metric names (str), Name: "Average"
    """
    # Read the file with flexible spacing around commas
    df = pd.read_csv(filepath, sep=r",\s*", engine="python")

    # Clean up column names (remove leading % and whitespace)
    df.columns = df.columns.str.lstrip("%").str.strip()

    # Structural validation, BEFORE any cast. TRITON writes this file from
    # output.h's `std::ofstream output(filedir)` (default mode -> truncating) as
    # exactly N integer-labelled rank rows plus one "Average" row, so any other
    # token in the Rank column is by construction not TRITON's output. Two shapes
    # are observed in the wild, and they have ONE cause:
    #   (a) a trailing numeric fragment after the Average row (e.g. a bare ".6453"
    #       line), which read_csv NaN-pads into a valid-looking row and which then
    #       explodes at the Rank astype(int) below;
    #   (b) a mangled Average row ("AAverage"), which leaves the file with no
    #       Average sentinel at all and explodes at the .iloc[0] below.
    # Both are the fingerprint of TWO PROCESSES writing one performance/ directory
    # concurrently, each from offset 0 with a slightly different formatted length.
    # The proof is not the junk token, it is that in
    # synth_sensitivity.setaside-20260824T0000Z member_2 performance911.txt the rank
    # row and the Average row carry DIFFERENT numbers (0.5636 vs 0.5606, 3.466 vs
    # 3.464) -- a single 1-rank TRITON process computes Average as the mean over
    # one element, so those lines are byte-identical in all healthy files.
    # Raise a TYPED error so the aggregator can skip this checkpoint narrowly; a
    # row-drop "repair" here would silently admit mixed-provenance timings.
    # Do NOT add a NaN check: both interleave shapes above are caught without one
    # (the Rank-token and Average-presence checks below), so a NaN clause would add a
    # rejection this detector does not need.
    if "Rank" not in df.columns:
        raise ProcessingError(
            "parse TRITON performance file",
            filepath=Path(filepath),
            reason="no 'Rank' column in the header row; the file is not a TRITON "
            "performance dump (likely a concurrent-writer interleave).",
        )
    _rank_tokens = df["Rank"].astype(str).str.strip()
    _junk = _rank_tokens[~(_rank_tokens.str.fullmatch(r"\d+") | (_rank_tokens == "Average"))]
    if len(_junk):
        raise ProcessingError(
            "parse TRITON performance file",
            filepath=Path(filepath),
            reason=f"unparseable Rank token(s) {sorted(set(_junk))}; expected integer "
            "rank labels and one 'Average'. Evidence of two processes writing this "
            "performance directory concurrently.",
        )
    if not (_rank_tokens == "Average").any():
        raise ProcessingError(
            "parse TRITON performance file",
            filepath=Path(filepath),
            reason="no 'Average' row. TRITON always writes one; its absence means the "
            "row was overwritten mid-line by a concurrent writer.",
        )

    # Separate average row from rank rows. NOTE: `s_average` is discarded by the
    # only production caller (`_aggregate_perf_tseries`, which unpacks
    # `df_ranks, _`). The Average-presence check above is therefore a DETECTOR, not
    # a functional prerequisite -- do not "fix" a future IndexError here by making
    # Average optional; that would remove one of the two clauses that catch the
    # interleave.
    s_average = df[df["Rank"] == "Average"].iloc[0].drop("Rank")
    s_average.name = "Average"

    # Get rank rows and convert Rank to int
    df_ranks = df[df["Rank"] != "Average"].copy()
    df_ranks["Rank"] = df_ranks["Rank"].astype(int)
    df_ranks.set_index("Rank", inplace=True)

    # Ensure all numeric columns are float
    df_ranks = df_ranks.astype(float)
    s_average = s_average.astype(float)

    return df_ranks, s_average


def return_filelist_by_tstep(fldr_out_triton: Path, fpattern_prefix, min_per_tstep, varname):
    lst_f_out = list(fldr_out_triton.glob(f"{fpattern_prefix}*"))
    if len(lst_f_out) == 0:
        return pd.Series()
    lst_reporting_tstep_min = []
    for f in lst_f_out:
        if "_" in f.name:
            tstep_parts = f.name.split(f"{fpattern_prefix}_")[-1].split(".")[0].split("_")
            if int(tstep_parts[1]) != 0:
                sys.exit(
                    f"problem parsing reporting timestep for file {f}\n"
                    "not expecting nonzero values behind the last underscore"
                )
            reporting_tstep_iloc = int(tstep_parts[0])
        else:
            tstep_parts = f.name.split(fpattern_prefix)[-1].split(".")[0]
            reporting_tstep_iloc = int(tstep_parts)

        reporting_tstep_min = reporting_tstep_iloc * min_per_tstep
        lst_reporting_tstep_min.append(reporting_tstep_min)
    s_outputs = pd.Series(index=lst_reporting_tstep_min, data=lst_f_out)
    s_outputs.index.name = "timestep"
    s_outputs.name = varname
    s_outputs = s_outputs.sort_index()
    return s_outputs


def return_fpath_wlevels(fldr_out_triton: Path, reporting_interval: int | float):
    ## retrive the reporting time interval from the cfg file
    min_per_tstep = reporting_interval / 60
    # associate filepaths to timesteps
    lst_out = [
        return_filelist_by_tstep(fldr_out_triton, _prefix, min_per_tstep, _var)
        for _prefix, _var in TRITON_RAW_VAR_BY_PREFIX.items()
    ]
    # THIS FUNCTION DESCRIBES WHAT IT FOUND. IT REFUSES NOTHING AND IT INVENTS NOTHING.
    # The refusal moved to `triton_raw_frame_or_raise` below, because it is a POLICY and
    # not a property of enumeration: of the eight consumption points measured at aaefe392,
    # SEVEN tolerate a partial frame by design (three in eda/raw_byte_identity.py, four
    # in the private estate, all of which carry their own `isinstance`/`dropna`/membership
    # guards) and exactly ONE wants the refusal. A fail-closed default here was a rule
    # imposed on callers whose requirements this function cannot know, and it broke every
    # one of the seven.
    # DROPPING an empty Series rather than NAMING it is deliberate. A
    # variable that contributed zero files yields a bare unnamed `pd.Series()` from
    # `return_filelist_by_tstep`, and `pd.concat` then labels it POSITIONALLY -- an
    # integer-named all-NaN column describing nothing the solver wrote, which also drops
    # the `timestep` index name. Naming it instead would relabel the fabrication; the
    # drop removes it, so an absent variable can produce no NaN cell at all and absence is
    # visible to a consumer as a missing column. Measured consequence that decided it: an
    # estate consumer's `"max_flood_depth" not in df.columns` check keeps working under the
    # drop and would have silently stopped firing under naming.
    # The empty-frame return is load-bearing, not defensive: `pd.concat([])` raises
    # ValueError, and `.empty` is the "no processable output" discriminator for BOTH
    # `triton_raw_frame_or_raise` and `compare_triton_raw_timeseries`.
    _present = [s for s in lst_out if len(s)]
    if not _present:
        return pd.DataFrame(index=pd.Index([], name="timestep", dtype=float))
    return pd.concat(_present, axis=1)


def triton_raw_frame_or_raise(fldr_out_triton, reporting_interval, *, model_label: str, fname_out=None):
    """The per-timestep raw-output frame, or a loud refusal naming which condition failed.

    ONE PREFLIGHT, SHARED BY BOTH TRITON EXPORTS, and the sharing is the point. The two
    arms previously grew two different preflights: the TRITON-only arm tested DIRECTORY
    emptiness (`any(dir.iterdir())`), which is TRUE when the directory holds only TRITON's
    `GR_*` ghost-ring side-files -- not processable output -- so control fell through and a
    later step raised on genuinely absent data; the coupled arm had no emptiness test at
    all. A predicate for "is there processable output here" that is expressed anywhere but
    in the enumerator can drift from it, which is the defect shape being removed, so this
    asks the ENUMERATOR: every condition below is a test on the frame the enumerator
    returned, and nothing here re-globs the directory.

    MODULE-LEVEL, not a method, and the body reads no instance state -- which is what lets
    the regression test call it the same way it called the enumerator, as a plain function
    rather than an unbound method against a stub `self`. A future edit adding a `self.`
    read here would break that test from a distance; being a free function makes that
    impossible rather than merely discouraged.

    Each refusal carries its own message, because each is a different fault and the
    remedy differs for each. ORDER IS LOAD-BEARING: the emptiness arm must precede the
    absent arm, or a `GR_*`-only directory is reported as "a variable is missing" and the
    purpose-built ghost-ring explanation is lost.
    """
    if fldr_out_triton is None or not Path(fldr_out_triton).exists():
        raise FileNotFoundError(
            f"Raw TRITON outputs not found for {model_label} at {fldr_out_triton}. "
            "Ensure the simulation completed and wrote outputs to the configured "
            "output directory."
        )
    df_outputs = return_fpath_wlevels(fldr_out_triton, reporting_interval)
    if df_outputs.empty:
        # ARM 2, WIDENED. An empty frame has two causes that need opposite remedies:
        # nothing was ever produced, or the raw was CONSUMED by the chapter writer and
        # cleared per chapter. The second is recoverable and the chapters hold the data,
        # so admit it -- but ONLY on the merge's own precondition, reused rather than
        # restated: a non-empty flagged set whose index is contiguous from 0
        # (utils.merge_chapters_to_unified, which asserts both conjuncts in this order).
        # THE `_parts` GUARD ON THE SECOND RAISE IS LOAD-BEARING: an EMPTY chapters
        # directory is the genuinely-empty fault, not an incomplete-chapter fault, and
        # its remedy is not a rebuild-from-raw. Without the guard it would report
        # "index set [] is not contiguous from 0" and send an operator to rebuild from
        # raw that is already gone.
        if fname_out is not None and not unified_flag_for(fname_out).exists():
            _parts = completed_chapters(chapters_dir_for(fname_out))
            if _parts and sorted(_parts) == list(range(len(_parts))):
                return df_outputs
            if _parts:
                raise ProcessingError(
                    "triton_raw_frame_or_raise (raw consumed, chapters incomplete)",
                    filepath=fldr_out_triton,
                    reason=(
                        f"the raw directory holds no processable file for {model_label} and its "
                        f"chapter set is not usable: index set {sorted(_parts)} is not contiguous "
                        "from 0, so merge_chapters_to_unified would refuse it. Re-run processing "
                        "with override_force_rerun to rebuild the chapter set from raw, which "
                        "requires the raw outputs to still exist."
                    ),
                )
        raise FileNotFoundError(
            f"No processable TRITON output files (MH, H, QX, QY) found for {model_label} "
            f"in {fldr_out_triton}. The directory exists but holds no file the frame "
            "builder recognises -- TRITON's GR_* ghost-ring side-files alone produce "
            "this state, as does a directory whose raw was already cleared. Ensure the "
            "simulation completed successfully."
        )
    _absent = [_v for _v in CANONICAL_TRITON_VARS if _v not in df_outputs.columns]
    if _absent:
        raise ProcessingError(
            "triton_raw_frame_or_raise (raw output frame missing a variable entirely)",
            filepath=fldr_out_triton,
            reason=(
                f"{model_label} requires all four TRITON raw variables; this directory "
                f"emitted NONE of: {_absent}. A variable absent at EVERY timestep is "
                "usually a CONFIGURATION outcome rather than corruption -- TRITON writes "
                "H/QX/QY only for the letters named in the cfg's print_option, and writes "
                "MH only when max_value_print_option is non-empty, and the toolkit supplies "
                "no default for either, so a cfg omitting max_value_print_option emits no "
                "MH tree-wide. CHECK THE CFG FIRST: re-running an unchanged cfg reproduces "
                "this state forever, which is why this message does not tell you to force a "
                "re-run. Refused here because nothing downstream fails on it -- the chapter "
                "writer iterates whatever columns it is given, verify_and_flag_chapter "
                "checks only the timestep count, xr.concat fills a missing variable with "
                "NaN, and the summary RECONSTRUCTS max_flood_depth from flood_depth -- so an "
                "absent variable would be written, flagged complete and merged with no "
                "error raised anywhere."
            ),
        )
    _var_prefix = {_v: _p for _p, _v in TRITON_RAW_VAR_BY_PREFIX.items()}
    _missing = {
        _var_prefix[_c]: sorted(float(_t) for _t in df_outputs.index[df_outputs[_c].isna()])
        for _c in df_outputs.columns
        if df_outputs[_c].isna().any()
    }
    if _missing:
        raise ProcessingError(
            "triton_raw_frame_or_raise (ragged raw output frame)",
            filepath=fldr_out_triton,
            reason=(
                "the four per-variable timestep index sets are NOT equal; short variable(s) and "
                f"missing timestep values: {_missing}. This frame is refused rather than "
                "joined, because an outer join would fabricate NaN cells the consumer treats as "
                "paths (the AttributeError: 'float' object has no attribute 'exists' class). "
                "Produced by an interrupted raw clear (MH deleted first) or an interrupted solver "
                "write (MH written last); do NOT repair by hand or delete raw selectively -- re-run "
                "the simulation via a force at stage='simulate' naming this model arm."
            ),
        )
    return df_outputs


def publish_chapters_to_netcdf(chapters: Path, fname_out, *, scenario_dir: Path, compression_level: int = 5) -> None:
    """Publish a flagged chapter set as ONE NetCDF file at ``fname_out``, then flag it, then drop the chapters.

    This is the ``nc`` arm of the gridded TRITON timeseries writer; the ``zarr`` arm is
    ``utils.merge_chapters_to_unified``. Both consume the same flagged chapter stores, and both
    end in the same three-state order, which is what makes a crash at any point resumable:

    1. The file is written under ``{fname_out}.tmp`` and moved onto ``fname_out`` with
       ``os.replace``, so ``fname_out`` is either absent or a complete NetCDF file. Writing
       ``fname_out`` directly would leave a truncated file there on a crash, because
       ``utils.write_netcdf`` has no temp-and-rename of its own.
    2. The ``{fname_out}.done`` flag is written only after that move. The writer returns early
       when the flag exists, so a flag written before the file is published would make a
       truncated or missing file permanent.
    3. The chapters are deleted only after the flag. Raw outputs are cleared chapter by chapter
       as the chapters are written, so the chapters are the sole copy of the data until the
       flag certifies the published file.

    A write that raises leaves no file at ``fname_out``, no flag, and every chapter in place;
    the next invocation finds the chapters already cover every timestep and publishes again.

    Deliberately NOT ``utils.merge_chapters_to_unified`` followed by a conversion: that function
    writes the flag and deletes the chapters as soon as its zarr store is published, so a crash
    during the conversion would leave neither the chapters nor the NetCDF file.
    """
    final = Path(fname_out)
    flag = unified_flag_for(final)
    tmp = final.with_name(final.name + ".tmp")
    parts = completed_chapters(chapters)
    if not parts:
        raise ProcessingError(
            operation="publish_chapters_to_netcdf",
            filepath=str(chapters),
            reason="no flagged chapter stores to publish",
        )
    if sorted(parts) != list(range(len(parts))):
        raise ProcessingError(
            operation="publish_chapters_to_netcdf",
            filepath=str(chapters),
            reason=(
                f"chapter index set {sorted(parts)} is not contiguous from 0; a flagged chapter's "
                "store is missing and publishing would write a file with an interior gap and flag it complete"
            ),
        )
    # A temp left by a process killed mid-write is a partial file and is never promoted.
    if tmp.exists():
        tmp.unlink()  # EXEMPT-DU: transient-intermediate
    stores = [open_store(parts[k], kind="zarr") for k in sorted(parts)]
    try:
        ds = xr.concat(stores, dim="timestep")
        try:
            write_netcdf(ds, tmp, compression_level)
        except BaseException:
            if tmp.exists():
                tmp.unlink()  # EXEMPT-DU: transient-intermediate
            raise
    finally:
        for store in stores:
            store.close()
    os.replace(tmp, final)
    _publish_flag_crash_safe(flag)
    from hhemt.du_sentinels import delete_and_account

    delete_and_account([chapters], scope_dir=scenario_dir, scope="scenario")


# %% SUMMARIZATION FUNCTIONS

#: One sentence, identical for every event, stamped on the coupled datasets that carry pollutant results.
SWMM_QUALITY_LIMITATION = (
    "Coupled TRITON-SWMM water quality: no subcatchment washoff reaches the coupled network; pollutant mass "
    "leaving to the 2D surface is counted in Quality Routing Continuity External Outflow and is not "
    "transported; concentrations are read from the SWMM report at 0.001 of each pollutant's unit."
)
QUALITY_STATS_COMPUTED = "computed"
QUALITY_STATS_REPLAY = "computed: resumed by exact replay"
QUALITY_STATS_WITHHELD = (
    "withheld: resumed from a snapshot; SWMM water-quality state is not carried across a snapshot resume"
)
#: Statistics kept for an event that resumed from a snapshot written by a build that carries SWMM
#: water-quality state (`scenario.SWMM_QUALITY_SNAPSHOT_SHAS`); the route stays a recorded fact.
QUALITY_STATS_SNAPSHOT = "computed: resumed from a snapshot that carries SWMM water-quality state"
#: Water-quality statistics set to NaN for an event that resumed from a snapshot (the continuity tables are
#: matched by prefix in `_apply_quality_stats_rule`). Outfall volume and the concentration series are kept.
_QUALITY_STATS_VARIABLES = frozenset(
    {"pollutant_max_conc", "pollutant_time_of_max_conc", "outfall_total_load", "outfall_emc", "link_total_load"}
)


def summarize_swmm_simulation_results(ds, event_iloc, tstep_dimname="date_time"):
    """
    Summarize SWMM simulation results by computing max and last values for time-variant variables.

    Parameters
    ----------
    ds : xr.Dataset
        SWMM timeseries dataset
    event_iloc : int
        Event index for coordinate assignment
    tstep_dimname : str, optional
        Name of timestep dimension (default: "date_time")

    Returns
    -------
    xr.Dataset
        Summarized dataset with event_iloc coordinate and expanded dimensions
    """
    tsteps = ds[tstep_dimname].to_series()
    if tsteps.empty:
        ds_summary = ds.copy()
        ds_summary = ds_summary.drop_dims(tstep_dimname)
        ds_summary = ds_summary.assign_coords(coords=dict(event_iloc=event_iloc))
        ds_summary = ds_summary.expand_dims("event_iloc")
        return ds_summary
    # Pollutant concentration series are reduced by explicit rules below, NOT by the generic
    # `_max`/`_last` pair: the cross-simulation identity check compares every `_max` that has a
    # `_last` partner, so a generic pair would enter its compared set for every water-quality member.
    quality_series = [v for v in ("pollutant_conc", "link_pollutant_conc") if v in ds.data_vars]
    # The exchange flux gets no generic `_max`/`_last` pair for the same reason, and its summary is the eight
    # static statistics written beside it, which carry no time dimension and pass through unchanged. The three
    # per-interval path-3 account series of the coupling diagnostics are dropped likewise: a maximum or a last value
    # of a per-interval volume or count would be a named summary no one asked for, and the series themselves are
    # consolidated through the `timeseries` group.
    # The two interval series a driven open-water outfall adds are dropped on the same ground.
    ds = ds.drop_vars(
        [
            v
            for v in ("coupling_exchange_flow", *COUPLING_NODE_DIAGNOSTIC_VARIABLES, *OPEN_WATER_OUTFALL_NODE_VARIABLES)
            if v in ds.data_vars
        ]
    )
    lst_time_variant_vars = []
    for var in ds.data_vars:
        if var not in quality_series and tstep_dimname in ds[var].coords:
            lst_time_variant_vars.append(var)

    if "pollutant_conc" in quality_series:
        conc = ds["pollutant_conc"]
        ds["pollutant_max_conc"] = conc.max(dim=tstep_dimname, skipna=True)
        # The peak's time was measured when the report was parsed (the simulation start is known there) and rides
        # as the declared variable `pollutant_time_of_max_conc`. A caller that supplies none gets it from
        # the first reported step.
        if "pollutant_time_of_max_conc" not in ds.data_vars:
            ds["pollutant_time_of_max_conc"] = pollutant_time_of_max_conc(conc, None, tstep_dimname)
    ds = ds.drop_vars(quality_series)

    for var in lst_time_variant_vars:
        ds[f"{var}_max"] = ds[var].max(dim=tstep_dimname, skipna=True)
        ds[f"{var}_last"] = ds[var].sel(date_time=tsteps.max())
        ds = ds.drop_vars(var)
    ds = ds.drop_dims(tstep_dimname)

    # Assign event_iloc coordinate and expand dims
    ds = ds.assign_coords(coords=dict(event_iloc=event_iloc))
    ds = ds.expand_dims("event_iloc")

    return ds


def _streaming_argmax_with_companions(
    ds,
    primary_var,
    companion_vars,
    dim,
    chunksize_mb,
    verbose=False,
):
    """
    Compute per-cell max and argmax of ``primary_var`` along ``dim``, plus the
    values of each variable in ``companion_vars`` at the argmax timestep, using
    explicit per-chunk Python loops to bound peak working-set memory.

    This routine replaces the lazy-dask + ``.sel(<dask-array>)`` pattern in
    ``summarize_triton_simulation_results`` that triggered full-timeseries
    materialization inside a single dask task. The per-chunk loop keeps peak RSS
    bounded by ``chunksize_mb`` plus a small per-cell scratch state, regardless
    of timeseries length or grid resolution.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset (typically lazy / dask-backed). Must contain
        ``primary_var``, all ``companion_vars``, and ``dim``.
    primary_var : str
        Variable name whose max-along-``dim`` is computed. May be a name that is
        NOT in ``ds.data_vars`` if it is constructed by the caller and assigned
        to ``ds`` before invocation (e.g., ``unit_discharge_magnitude``).
    companion_vars : list[str]
        Names of variables to sample at the per-cell argmax timestep. Each name
        must exist in ``ds.data_vars`` and share ``dim``.
    dim : str
        Name of the dimension to reduce along (typically ``"timestep"``).
    chunksize_mb : float
        Target memory budget per chunk, in MiB. Used by
        ``estimate_timesteps_per_chunk`` to derive ``chunk_timesteps``.
    verbose : bool, optional
        Print per-chunk progress messages.

    Returns
    -------
    dict[str, np.ndarray]
        Keys:
        - ``f"max_{primary_var}"``: float64 (ny, nx) — per-cell maximum.
        - ``f"argmax_{dim}"``: float64 (ny, nx) — value of ``dim`` coordinate at argmax;
          NaN for all-NaN cells.
        - ``f"{cv}_at_argmax"`` for each ``cv`` in ``companion_vars``:
          float64 (ny, nx) — value of ``cv`` at the argmax timestep; NaN for all-NaN cells.

    Examples
    --------
    >>> # Helper call with primary='unit_discharge_magnitude',
    >>> # companions=['unit_discharge_x','unit_discharge_y']:
    >>> # result.keys() = {'max_unit_discharge_magnitude', 'argmax_timestep',
    >>> #                  'unit_discharge_x_at_argmax', 'unit_discharge_y_at_argmax'}

    Notes
    -----
    First-occurrence tie semantics match ``xr.DataArray.idxmax(skipna=True)``:
    when multiple timesteps share the per-cell maximum, the earliest (lowest
    ``dim`` index) wins. This is enforced via strict ``>`` in the running-state
    update and via ``np.argmax`` (which returns first occurrence) inside each
    chunk.

    Memory bound: ``peak_bytes ≈ chunk_timesteps × ny × nx × 8 × n_active_arrays``
    where ``n_active_arrays = 1 (primary) + len(companion_vars) + 1 (intermediate scratch)``.
    Per-cell running state adds ``(2 + len(companion_vars)) × ny × nx × 8`` bytes.
    """
    from hhemt.utils import estimate_timesteps_per_chunk

    if dim not in ds.dims:
        raise ValueError(f"dim {dim!r} not in ds.dims {tuple(ds.dims)}")
    if primary_var not in ds.data_vars:
        raise ValueError(f"primary_var {primary_var!r} not in ds.data_vars")
    for cv in companion_vars:
        if cv not in ds.data_vars:
            raise ValueError(f"companion_var {cv!r} not in ds.data_vars")

    ny = len(ds["y"])
    nx = len(ds["x"])
    dim_values = ds[dim].values
    total_timesteps = len(dim_values)

    n_variables = 1 + len(companion_vars) + 1  # primary + companions + scratch
    chunk_size = estimate_timesteps_per_chunk(
        rds_dem=ds[primary_var].isel({dim: 0}),
        n_variables=n_variables,
        memory_budget_MiB=chunksize_mb,
    )
    n_chunks = (total_timesteps + chunk_size - 1) // chunk_size

    if verbose:
        print(
            f"[Streaming Argmax] primary={primary_var}, companions={companion_vars}, "
            f"chunk_timesteps={chunk_size}, n_chunks={n_chunks}, total={total_timesteps}",
            flush=True,
        )

    running_max = np.full((ny, nx), -np.inf, dtype=np.float64)
    argmax_idx = np.full((ny, nx), -1, dtype=np.int64)
    companion_at_argmax = {cv: np.full((ny, nx), np.nan, dtype=np.float64) for cv in companion_vars}

    for chunk_idx, chunk_start in enumerate(range(0, total_timesteps, chunk_size)):
        chunk_end = min(chunk_start + chunk_size, total_timesteps)

        if verbose:
            print(
                f"[Streaming Argmax] chunk {chunk_idx + 1}/{n_chunks}: timesteps {chunk_start}-{chunk_end - 1}",
                flush=True,
            )

        primary_chunk = ds[primary_var].isel({dim: slice(chunk_start, chunk_end)}).values
        companion_chunks = {cv: ds[cv].isel({dim: slice(chunk_start, chunk_end)}).values for cv in companion_vars}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            chunk_max = np.nanmax(primary_chunk, axis=0)
        chunk_argmax_local = np.argmax(
            np.where(np.isnan(primary_chunk), -np.inf, primary_chunk),
            axis=0,
        )
        chunk_argmax_global = chunk_argmax_local + chunk_start

        update_mask = chunk_max > running_max
        running_max = np.where(update_mask, chunk_max, running_max)
        argmax_idx = np.where(update_mask, chunk_argmax_global, argmax_idx)

        for cv, cv_chunk in companion_chunks.items():
            yi, xi = np.ogrid[:ny, :nx]
            cv_at_chunk_argmax = cv_chunk[chunk_argmax_local, yi, xi]
            companion_at_argmax[cv] = np.where(update_mask, cv_at_chunk_argmax, companion_at_argmax[cv])

        del primary_chunk
        del companion_chunks
        gc.collect()

    no_data_mask = argmax_idx == -1

    running_max_out = np.where(no_data_mask, np.nan, running_max).astype(np.float64)
    argmax_dim_values_out = np.where(no_data_mask, np.nan, dim_values[np.where(no_data_mask, 0, argmax_idx)]).astype(
        np.float64
    )

    result = {
        f"max_{primary_var}": running_max_out,
        f"argmax_{dim}": argmax_dim_values_out,
    }
    for cv in companion_vars:
        result[f"{cv}_at_argmax"] = np.where(no_data_mask, np.nan, companion_at_argmax[cv]).astype(np.float64)

    return result


#: The directory under a model's output folder in which TRITON writes the observation-point text files.
OBSERVATION_SERIES_DIR = "series"

#: Per-scenario observation variable -> (the file TRITON writes for it, the prefix of that file's header columns).
#: TRITON writes one global text file per printed variable (rank 0 gathers every rank's points), and the toolkit holds
#: ``print_option`` at ``huv``, so all three exist for a run that set ``observation_points``.
OBSERVATION_SERIES_FILES: dict[str, tuple[str, str]] = {
    "point_flood_depth": ("H_at_Xsec.txt", "H"),
    "point_unit_discharge_x": ("QX_at_Xsec.txt", "QX"),
    "point_unit_discharge_y": ("QY_at_Xsec.txt", "QY"),
}

#: The per-scenario dimension of the observation series' time axis. The nominal time of each row, in seconds.
OBSERVATION_TIME_DIM = "point_elapsed_s"


def read_observation_series_file(path: Path, prefix: str, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows of one TRITON observation text file as ``(simtime, values)``, in file order, resume duplicates kept.

    Line 1 is the header, ``Time(s),{prefix}_at_Point_1,...,{prefix}_at_Point_N``, which TRITON writes at a clean
    start and does not rewrite on a resume. It must name exactly ``n_points`` points: a different count means the
    file was written for another point set, and the refusal names the file and both counts. Every data row is
    ``simtime,v1,...,vN``. ``values`` has shape ``(rows, n_points)``, and ``(0, n_points)`` when the file holds a
    header and no data row (which the caller refuses with the scenario's expectations).
    """
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ProcessingError("read an observation series", path, f"{path.name} does not exist") from None
    if not lines:
        raise ProcessingError("read an observation series", path, f"{path.name} is empty; it must start with a header")
    header = [cell.strip() for cell in lines[0].split(",")]
    if header[0] != "Time(s)":
        raise ProcessingError(
            "read an observation series",
            path,
            f"line 1 of {path.name} is not TRITON's header (it must start with 'Time(s)', not {header[0]!r})",
        )
    if len(header) - 1 != n_points:
        raise ProcessingError(
            "read an observation series",
            path,
            f"{path.name} has {len(header) - 1} point column(s) in its header and the scenario's point file lists "
            f"{n_points}; the file was written for another point set",
        )
    expected = [f"{prefix}_at_Point_{i}" for i in range(1, n_points + 1)]
    if header[1:] != expected:
        raise ProcessingError(
            "read an observation series",
            path,
            f"the header of {path.name} names {header[1:]} where {expected} are expected",
        )
    times: list[float] = []
    rows: list[list[float]] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        cells = line.split(",")
        if len(cells) != n_points + 1:
            raise ProcessingError(
                "read an observation series",
                path,
                f"line {number} of {path.name} has {len(cells)} field(s) where {n_points + 1} are expected "
                "(simtime and one value per point); a write may have been cut off",
            )
        try:
            numbers = [float(c) for c in cells]
        except ValueError:
            raise ProcessingError(
                "read an observation series", path, f"line {number} of {path.name} holds a value that is not a number"
            ) from None
        times.append(numbers[0])
        rows.append(numbers[1:])
    return np.asarray(times, dtype="float64"), np.asarray(rows, dtype="float64").reshape(len(rows), n_points)


def nominal_observation_times(
    simtimes: np.ndarray, interval_s: float, duration_s: float, source: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(rows kept, label of each)`` for the raw rows of one observation file, under one rule for every file.

    TRITON writes the initial state, then one row per period at the first step at or after the period's time (its
    recorded ``simtime`` is that step's actual time), then one row at the end. A resumed run re-bases its schedule at
    the checkpoint time, so a ``simtime`` that goes BACKWARDS in file order is a restart: every earlier row at or
    after the restart time is superseded, whether or not the resumed rows repeat those ``simtime`` values.

    Labels. The initial row is 0 and each following periodic row of an uninterrupted file is ``k * interval``. After a
    restart at ``R`` the restart's own row is labelled ``R`` itself, and each later periodic row ``R + j * interval``,
    unless the restart time equals the ``simtime`` of a row it superseded: the checkpoint was then one of the
    observation rows, and the restart row takes that row's label so the grid continues. The final row keeps its actual
    time; when the remaining time is a whole number of periods the final write lands on the last period and the two
    are one row.

    A row count other than the restart row, ``floor((duration - R) / interval)`` periodic rows and the final row is
    refused with the counts named, because a missing period would otherwise shift every later row onto the wrong label.
    """
    if simtimes.size == 0:
        raise ProcessingError(
            "read an observation series",
            source,
            f"{source} holds a header and no data row; TRITON writes one at the start",
        )
    live: list[list[float]] = []  # [simtime, file position, label]
    segment = 0
    for position, time_s in enumerate(simtimes.tolist()):
        if live and time_s == live[-1][0]:
            live[-1][1] = position
        elif live and time_s < live[-1][0]:
            equal = [row for row in live if row[0] == time_s]
            base = equal[0][2] if equal else time_s
            live = [row for row in live if row[0] < time_s]
            live.append([time_s, position, base])
            segment = len(live) - 1
        else:
            live.append([time_s, position, live[-1][2] + interval_s if live else 0.0])
    start_s = live[segment][0]
    remaining = duration_s - start_s
    periods = int(math.floor(remaining / interval_s + 1e-9))
    whole = abs(periods * interval_s - remaining) <= 1e-6
    n_rows = len(live)
    after = n_rows - segment - 1
    if after == periods + 1:
        final = True
    elif after == periods and whole:
        final = False
    else:
        expected = segment + 1 + periods + 1
        raise ProcessingError(
            "read an observation series",
            source,
            f"{source} holds {n_rows} distinct row(s) after removing resume duplicates; a {duration_s} s simulation "
            f"written every {interval_s} s holds {expected} (the rows before the last restart, the restart row, "
            f"{periods} periodic row(s) and the final row)"
            + (f" or {expected - 1} when the final row falls on the last period" if whole else ""),
        )
    if abs(live[0][0]) > 1e-6:
        raise ProcessingError(
            "read an observation series", source, f"the first row of {source} is at simtime {live[0][0]} s, not 0 s"
        )
    labels = [row[2] for row in live[: segment + 1]]
    labels += [live[segment][2] + interval_s * j for j in range(1, periods + 1)]
    if final:
        labels.append(live[-1][0])
    nominal = np.asarray(labels, dtype="float64")
    if nominal.size > 1 and not np.all(np.diff(nominal) > 0):
        raise ProcessingError(
            "read an observation series",
            source,
            f"the final row of {source} (simtime {live[-1][0]} s) does not come after the last label "
            f"{labels[-2] if final else labels[-1]} s",
        )
    return np.asarray([row[1] for row in live], dtype="int64"), nominal


def build_observation_dataset(
    series_dir: Path,
    points: Sequence,
    cells: Sequence[tuple[int, int]],
    *,
    interval_s: float,
    duration_s: float,
) -> xr.Dataset:
    """One scenario's observation series as a Dataset on ``(point_elapsed_s, obs_point)``.

    ``points`` are the system's ``ObservationPoint`` rows in file order and ``cells`` the ``(row, col)`` of each on the
    processed DEM; the order is the identity of a column of the text files, which carry no names. The three variables
    must agree on their row times, since TRITON writes them in one pass.
    """
    series_dir = Path(series_dir)
    n_points = len(points)
    variables: dict[str, np.ndarray] = {}
    axis: np.ndarray | None = None
    axis_source = ""
    for name, (file_name, prefix) in OBSERVATION_SERIES_FILES.items():
        path = series_dir / file_name
        simtimes, values = read_observation_series_file(path, prefix, n_points)
        kept, nominal = nominal_observation_times(simtimes, interval_s, duration_s, str(path))
        if axis is None:
            axis, axis_source = nominal, file_name
        elif not np.array_equal(axis, nominal):
            raise ProcessingError(
                "read an observation series",
                path,
                f"{file_name} and {axis_source} do not hold the same row times after removing resume duplicates",
            )
        variables[name] = values[kept]
    assert axis is not None
    return xr.Dataset(
        {name: ((OBSERVATION_TIME_DIM, "obs_point"), arr) for name, arr in variables.items()},
        coords={
            OBSERVATION_TIME_DIM: axis,
            "obs_point": np.arange(n_points, dtype="int64"),
            "obs_point_id": ("obs_point", np.asarray([p.id for p in points], dtype=str)),
            "obs_x": ("obs_point", np.asarray([p.x for p in points], dtype="float64")),
            "obs_y": ("obs_point", np.asarray([p.y for p in points], dtype="float64")),
            "obs_row": ("obs_point", np.asarray([c[0] for c in cells], dtype="int64")),
            "obs_col": ("obs_point", np.asarray([c[1] for c in cells], dtype="int64")),
        },
    )


def summarize_triton_simulation_results(
    ds,
    event_iloc,
    target_dem_resolution,
    *,
    chunksize_mb,
    flood_velocity_min_depth_m=DEFAULT_FLOOD_VELOCITY_MIN_DEPTH_M,
    tstep_dimname="timestep",
    verbose=False,
):
    """
    Summarize TRITON simulation results by computing max unit discharge, time of max
    unit discharge, flood depth statistics, and final flood volume — using a streaming
    chunked reduction that bounds peak working-set memory by ``chunksize_mb``.

    Replaces a prior lazy-dask implementation whose final ``.compute()``
    triggered full-timeseries materialization via ``.sel(<lazy-dask-array>)``
    advanced indexing. The streaming refactor uses ``_streaming_argmax_with_companions``
    to compute the max + argmax + companion-at-argmax fields under explicit
    Python loop control, with chunk size derived from ``chunksize_mb`` and the
    grid dimensions.

    Parameters
    ----------
    ds : xr.Dataset
        TRITON timeseries dataset. Lazy / dask-backed is supported but no longer
        required: the streaming helper materializes per-chunk slices via
        ``.values`` directly.
    event_iloc : int
        Event index for coordinate assignment.
    target_dem_resolution : float
        Target DEM resolution for grid validation (meters).
    chunksize_mb : float
        Target memory budget per chunk, in MiB. Passed through to
        ``_streaming_argmax_with_companions``. Typically sourced from
        ``cfg_analysis.process_append_batch_memory_budget_mb`` (the job-RAM budget),
        not the smaller per-LOAD-chunk guard ``process_output_target_chunksize_mb``.
    flood_velocity_min_depth_m : float, optional
        Wet-depth threshold (m): at a print where the same-print ``flood_depth`` is at or below
        this value, or NaN, the flood velocity |q| / h is NaN (default
        ``DEFAULT_FLOOD_VELOCITY_MIN_DEPTH_M``, which the ``flood_velocity_min_depth_m`` config
        field also defaults to; the one production caller passes the configured value).
    tstep_dimname : str, optional
        Name of timestep dimension (default: ``"timestep"``).
    verbose : bool, optional
        Print progress messages (default: ``False``).

    Returns
    -------
    xr.Dataset
        Summarized dataset with ``event_iloc`` coordinate and expanded dims.
        Variables: ``max_flood_velocity``, ``time_of_max_flood_velocity``,
        ``x_flood_velocity_at_time_of_max_flood_velocity``,
        ``y_flood_velocity_at_time_of_max_flood_velocity`` (the maximum over prints of the
        depth-averaged flood velocity |q| / h, NaN where it is never defined), plus the
        unit-discharge and depth variables, whose schema is preserved from the prior implementation:
        ``max_unit_discharge``, ``time_of_max_unit_discharge``,
        ``unit_discharge_x_at_time_of_max_unit_discharge``,
        ``unit_discharge_y_at_time_of_max_unit_discharge``, ``max_flood_depth``,
        ``time_of_max_flood_depth``, ``flood_depth_last_tstep``,
        ``final_surface_flood_volume``.
    """
    if verbose:
        print(
            f"[Summary] Computing summary statistics (streaming chunked reduction, chunksize_mb={chunksize_mb})",
            flush=True,
        )

    tsteps = ds[tstep_dimname].to_series()

    # QX and QY are the solver's depth-integrated flow per meter of flow width (m2/s), so their
    # magnitude is a unit discharge, not a velocity. It is assigned lazily because the streaming
    # reduction needs a named variable of ``ds`` and the timeseries store does not hold it.
    ds_with_magnitude = ds.assign(
        unit_discharge_magnitude=(ds["unit_discharge_x"] ** 2 + ds["unit_discharge_y"] ** 2) ** 0.5
    )

    discharge_result = _streaming_argmax_with_companions(
        ds=ds_with_magnitude,
        primary_var="unit_discharge_magnitude",
        companion_vars=["unit_discharge_x", "unit_discharge_y"],
        dim=tstep_dimname,
        chunksize_mb=chunksize_mb,
        verbose=verbose,
    )
    del ds_with_magnitude
    gc.collect()

    # Flood velocity = unit discharge / depth, with BOTH taken from the SAME print (QX, QY and H of one
    # print come from one solver state; MH is a running maximum and is NOT the divisor). It is NaN, not 0,
    # where the depth is at or below the threshold or NaN: the streaming reduction starts its running
    # maximum at -inf and updates on a strict greater-than, so an always-dry cell filled with 0 would
    # report a maximum of 0 at the FIRST print, a fabricated time, whereas NaN keeps argmax_idx == -1 and
    # every output for that cell reads NaN. ``h_wet`` is the masked divisor, which also avoids a 0 / 0.
    h_wet = ds["flood_depth"].where(ds["flood_depth"] > flood_velocity_min_depth_m)
    ds_with_flood_velocity = ds.assign(
        flood_velocity_magnitude=(ds["unit_discharge_x"] ** 2 + ds["unit_discharge_y"] ** 2) ** 0.5 / h_wet,
        flood_velocity_h_wet=h_wet,
    )
    flood_velocity_result = _streaming_argmax_with_companions(
        ds=ds_with_flood_velocity,
        primary_var="flood_velocity_magnitude",
        companion_vars=["unit_discharge_x", "unit_discharge_y", "flood_velocity_h_wet"],
        dim=tstep_dimname,
        chunksize_mb=chunksize_mb,
        verbose=verbose,
    )
    del ds_with_flood_velocity, h_wet
    gc.collect()

    ds_summary = xr.Dataset()
    cell_dims = ("y", "x")
    cell_coords = {"y": ds["y"].values, "x": ds["x"].values}

    ds_summary["max_unit_discharge"] = xr.DataArray(
        discharge_result["max_unit_discharge_magnitude"], dims=cell_dims, coords=cell_coords
    )
    ds_summary["time_of_max_unit_discharge"] = xr.DataArray(
        discharge_result[f"argmax_{tstep_dimname}"], dims=cell_dims, coords=cell_coords
    )
    ds_summary["unit_discharge_x_at_time_of_max_unit_discharge"] = xr.DataArray(
        discharge_result["unit_discharge_x_at_argmax"], dims=cell_dims, coords=cell_coords
    )
    ds_summary["unit_discharge_y_at_time_of_max_unit_discharge"] = xr.DataArray(
        discharge_result["unit_discharge_y_at_argmax"], dims=cell_dims, coords=cell_coords
    )

    flood_velocity_comment = (
        f"maximum over reported timesteps of sqrt(qx^2 + qy^2) / h, where q is the unit discharge and h the "
        f"flood depth of the SAME timestep; NaN where h <= {flood_velocity_min_depth_m} m (the "
        f"flood_velocity_min_depth_m threshold) or h is NaN. A maximum over output prints only: a peak "
        f"between prints is not seen."
    )
    ds_summary["max_flood_velocity"] = xr.DataArray(
        flood_velocity_result["max_flood_velocity_magnitude"], dims=cell_dims, coords=cell_coords
    )
    ds_summary["time_of_max_flood_velocity"] = xr.DataArray(
        flood_velocity_result[f"argmax_{tstep_dimname}"], dims=cell_dims, coords=cell_coords
    )
    # Components are qx / h and qy / h at the time of the maximum, from the companions sampled there; where
    # the cell never had a defined flood velocity every companion is NaN, so the components are NaN too.
    h_at_max = flood_velocity_result["flood_velocity_h_wet_at_argmax"]
    ds_summary["x_flood_velocity_at_time_of_max_flood_velocity"] = xr.DataArray(
        flood_velocity_result["unit_discharge_x_at_argmax"] / h_at_max, dims=cell_dims, coords=cell_coords
    )
    ds_summary["y_flood_velocity_at_time_of_max_flood_velocity"] = xr.DataArray(
        flood_velocity_result["unit_discharge_y_at_argmax"] / h_at_max, dims=cell_dims, coords=cell_coords
    )
    for _name in (
        "max_flood_velocity",
        "time_of_max_flood_velocity",
        "x_flood_velocity_at_time_of_max_flood_velocity",
        "y_flood_velocity_at_time_of_max_flood_velocity",
    ):
        ds_summary[_name].attrs["comment"] = flood_velocity_comment

    if "max_flood_depth" in ds.data_vars and tstep_dimname in ds.max_flood_depth.dims:
        ds_summary["max_flood_depth"] = (
            ds.max_flood_depth.sel(timestep=ds.max_flood_depth.timestep.to_series().max())
            .reset_coords(drop=True)
            .compute()
        )
        flood_depth_argmax_result = _streaming_argmax_with_companions(
            ds=ds,
            primary_var="flood_depth",
            companion_vars=[],
            dim=tstep_dimname,
            chunksize_mb=chunksize_mb,
            verbose=verbose,
        )
        ds_summary["time_of_max_flood_depth"] = xr.DataArray(
            flood_depth_argmax_result[f"argmax_{tstep_dimname}"],
            dims=cell_dims,
            coords=cell_coords,
        )
    elif "max_flood_depth" in ds.data_vars:
        ds_summary["max_flood_depth"] = ds["max_flood_depth"].compute()
        flood_depth_argmax_result = _streaming_argmax_with_companions(
            ds=ds,
            primary_var="flood_depth",
            companion_vars=[],
            dim=tstep_dimname,
            chunksize_mb=chunksize_mb,
            verbose=verbose,
        )
        ds_summary["time_of_max_flood_depth"] = xr.DataArray(
            flood_depth_argmax_result[f"argmax_{tstep_dimname}"],
            dims=cell_dims,
            coords=cell_coords,
        )
    else:
        flood_depth_result = _streaming_argmax_with_companions(
            ds=ds,
            primary_var="flood_depth",
            companion_vars=[],
            dim=tstep_dimname,
            chunksize_mb=chunksize_mb,
            verbose=verbose,
        )
        ds_summary["max_flood_depth"] = xr.DataArray(
            flood_depth_result["max_flood_depth"], dims=cell_dims, coords=cell_coords
        )
        ds_summary["time_of_max_flood_depth"] = xr.DataArray(
            flood_depth_result[f"argmax_{tstep_dimname}"], dims=cell_dims, coords=cell_coords
        )

    ds_summary["flood_depth_last_tstep"] = (
        ds["flood_depth"].sel(timestep=tsteps.max()).reset_coords(drop=True).compute()
    )
    ds_summary["flood_depth_last_tstep"].attrs["notes"] = (
        "this is the flood depth in the last reported time step for computing mass balance"
    )

    x_dim = ds.x.to_series().diff().mode().iloc[0]
    y_dim = ds.y.to_series().diff().mode().iloc[0]
    tolerance = 1e-6

    if not np.isclose(abs(x_dim), abs(y_dim), atol=tolerance, rtol=0):
        raise ValueError(
            f"X and Y dimensions do not match within tolerance. "
            f"x_dim: {x_dim}, y_dim: {y_dim}, "
            f"Difference: {abs(abs(x_dim) - abs(y_dim)):.2e}m, "
            f"Tolerance: {tolerance}m"
        )

    if not np.isclose(abs(x_dim), target_dem_resolution, atol=tolerance, rtol=0):
        raise ValueError(
            f"Grid dimension does not match target DEM resolution within tolerance. "
            f"Target: {target_dem_resolution}, Actual: {abs(x_dim)}, "
            f"Difference: {abs(abs(x_dim) - target_dem_resolution):.2e}m, "
            f"Tolerance: {tolerance}m"
        )

    ds_summary["final_surface_flood_volume"] = (ds_summary["flood_depth_last_tstep"] * abs(x_dim) * abs(y_dim)).sum()
    ds_summary["final_surface_flood_volume"].attrs["units"] = "m3"

    ds_summary = ds_summary.assign_coords(coords=dict(event_iloc=event_iloc))
    ds_summary = ds_summary.expand_dims("event_iloc")

    if verbose:
        print("[Summary] Summary generation complete", flush=True)

    return ds_summary
