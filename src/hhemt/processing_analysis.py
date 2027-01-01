"""Consolidate one analysis's per-scenario summaries into a hierarchical DataTree zarr.

Each scenario's processing step writes small per-model summary stores; nothing
analysis-level exists until they are joined. This module concatenates them along
``event_iloc`` into ``analysis_datatree.zarr``, records where the members' variable sets
differ, and stamps provenance and resume evidence on the tree root.
"""

import hashlib
import json
import os
import re
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from hhemt.adapters import _swmm_family, _triton_family, base, registry
from hhemt.cf_conventions import (
    apply_cf_attributes,
    apply_global_attributes,
    known_variable_names,
)
from hhemt.constants import LST_SWMM_SYSTEM_SUMMARY_VARIABLES
from hhemt.exceptions import ProcessingError
from hhemt.member_identity import resolve_member_id_column
from hhemt.regrid import check_mesh_store, is_mesh_dataset, is_mesh_group
from hhemt.scenario import TRITONSWMM_scenario
from hhemt.summary_paths import SUMMARY_CLEARING_FIELD, parse_summary_clearing_record, summary_clearing_record
from hhemt.surface.locator import SurfaceProducts, check_common_grid_id
from hhemt.utils import (
    CONSOLIDATION_STAMP_ATTRS,
    EXPERIMENT_TREE_NAME,
    append_zarr,
    current_datetime_string,
    deferred_consolidation,
    get_file_size_MiB,
    open_store,
    return_dic_zarr_encodings,
    update_zarr_root_attrs,
    write_region,
    zarr_root_attrs,
    zarr_store_has_index,
)

if TYPE_CHECKING:
    from .analysis import TRITONSWMM_analysis

#: Scenario-log field recording that a scenario's SWMM hydrology stores (the per-node inflow capture and the
#: Subcatchment Runoff Summary capture) were deleted after every slice was read back from the ``swmm_node_hydro`` and
#: ``swmm_subcatchment_hydro`` groups. Same record shape as ``SUMMARY_CLEARING_FIELD``; kept in the SCENARIO log
#: because the hydrology model is family-independent and neither store is a model output.
HYDROLOGY_CLEARING_FIELD = "consolidated_hydrology_cleared"


class WriteThroughRefused(ProcessingError):
    """The allocation step refused a store or the events; the allocation rule fails, naming
    ``toggle_timeseries_two_pass_fallback``, the transient setting that routes the series to the two passes of
    ``consolidate_timeseries`` instead."""


#: Name of the per-``event_iloc`` COORDINATE carrying the across-MEMBERS variable-set
#: finding, stamped immediately before the member concat below. Same shape as the
#: column-set record (``PERF_COLUMN_SET_COORD``, from
#: ``process_simulation.stamp_perf_column_set``) and the producing-sha coordinates
#: ``_retrieve_combined_output`` normalizes: a DIMENSIONED
#: ``event_iloc`` coord. A per-member ``attrs`` stamp is the natural-looking alternative
#: and it is exactly wrong -- the concat's ``combine_attrs="drop_conflicts"`` deletes any
#: attr whose value DISAGREES across members, which is precisely the condition being
#: recorded, so the record would vanish in the only case it exists for.
VARIABLE_SET_COORD: str = "variable_set_across_members"

#: The two ``_MODE_CONFIG`` modes whose variable set is the TRITON coupled-timer column
#: set, and therefore the only two at which a differing variable set can be attributed to
#: a differing solver build.
#:
#: THIS IS NOT A DETECTION ALLOWLIST and must not become one. The heterogeneity DETECTION
#: is deliberately general across all eight modes -- the join NaN-fills identically at
#: every one of them, and because the guard records rather than raises, a false positive
#: costs one coordinate string. What is NOT general is the CAUSAL attribution: at
#: ``swmm_only_node``, ``tritonswmm_swmm_link`` or ``tritonswmm_triton`` a differing
#: variable set has nothing to do with solver builds or timer columns, so a confident
#: solver-build sentence there is a wrong explanation stamped onto a published artifact in
#: the voice of a diagnostic. This tuple selects a CLAUSE OF PROSE and nothing else, which
#: is why a two-name mirror list is acceptable here where a detection allowlist would not
#: be. ``test_the_performance_mode_names_are_real_mode_config_keys`` fails if either name
#: stops being a live mode, which is the drift this mirror could otherwise suffer silently.
_PERFORMANCE_MODES: frozenset[str] = frozenset(
    {"tritonswmm_performance", "triton_only_performance", "triton_loose_performance"}
)


#: The two surface-only TRITON families (TRITON alone, and TRITON driven by the loose SWMM flooding source) and what
#: each names in the mode tables below (DR-9). One helper, ``_surface_triton_rows``, generates every one of their
#: rows, so the two families cannot drift apart; each entry repeats the names its ``_triton_family.TritonFamily``
#: record declares, and ``tests/test_tritonloose_consolidation.py`` holds the two equal.
_SURFACE_TRITON_FAMILIES: tuple[dict[str, str], ...] = (
    {
        "mode": "triton_only",
        "key": "triton",
        "tree": "triton_only",
        "stem": "TRITON_only",
        "summary": "output_triton_only_summary",
        "performance_summary": "output_triton_only_performance_summary",
        "series": "output_triton_only_timeseries",
        "performance_series": "output_triton_only_performance_timeseries",
    },
    {
        "mode": "triton_loose",
        "key": "tritonloose",
        "tree": "triton_loose",
        "stem": "TRITON_loose",
        "summary": "output_tritonloose_summary",
        "performance_summary": "output_tritonloose_performance_summary",
        "series": "output_tritonloose_timeseries",
        "performance_series": "output_tritonloose_performance_timeseries",
    },
)


def _surface_triton_rows(table: str) -> dict:
    """The rows the surface-only TRITON families contribute to one mode table of ``ProcessingAnalysis``.

    ``table`` names the class table: ``mode_config`` (``_MODE_CONFIG``), ``mode_tree`` (``_MODE_TO_TREE_PATH``),
    ``mode_stem`` (``_MODE_STEM``), ``ts_config`` (``_TIMESERIES_MODE_CONFIG``), ``ts_tree``
    (``_TIMESERIES_MODE_TO_TREE_PATH``), ``ts_model`` (``_TIMESERIES_MODE_MODEL``), ``ts_cleared``
    (``_TIMESERIES_CLEARED_FIELDS``) and ``by_rank`` (``_PERFORMANCE_BY_RANK_GROUPS``). The ``triton_only`` rows are
    exactly the literals this helper replaced.
    """
    rows: dict = {}
    for family in _SURFACE_TRITON_FAMILIES:
        mode, tree, key = family["mode"], family["tree"], family["key"]
        if table == "mode_config":
            rows[mode] = (family["summary"], ["x", "y"])
            rows[f"{mode}_performance"] = (family["performance_summary"], None)
        elif table == "mode_tree":
            rows[mode] = f"{tree}/surface/summary"
            rows[f"{mode}_performance"] = f"{tree}/performance/summary"
        elif table == "mode_stem":
            rows[mode] = f"{family['stem']}_summary"
            rows[f"{mode}_performance"] = f"{family['stem']}_perf_summary"
        elif table == "ts_config":
            rows[f"{mode}_triton_ts"] = family["series"]
            rows[f"{mode}_performance_ts"] = family["performance_series"]
            rows[f"{mode}_observation_ts"] = family["series"]
        elif table == "ts_tree":
            rows[f"{mode}_triton_ts"] = f"{tree}/surface/timeseries"
            rows[f"{mode}_performance_ts"] = f"{tree}/performance/timeseries"
            rows[f"{mode}_observation_ts"] = f"{tree}/triton_observation/timeseries"
        elif table == "ts_model":
            for suffix in ("triton_ts", "performance_ts", "observation_ts"):
                rows[f"{mode}_{suffix}"] = key
        elif table == "ts_cleared":
            for suffix, kind in (
                ("triton_ts", "triton"),
                ("performance_ts", "performance"),
                ("observation_ts", "observation"),
            ):
                rows[f"{mode}_{suffix}"] = (
                    f"consolidated_{kind}_timeseries_cleared",
                    f"consolidated_{kind}_timeseries_clearing_pending",
                )
        elif table == "by_rank":
            rows[f"{mode}_performance"] = (
                f"{tree}/performance/summary_by_rank",
                family["performance_summary"],
                family["performance_series"],
            )
        else:
            raise KeyError(table)
    return rows


def _coupled_enabled(enabled_models) -> bool:
    """Whether any enabled adapter couples a surface solver to a drainage network.

    ``Descriptor.is_coupled`` is DR-4's own derivation, so this asks the seam rather than
    comparing a model name with a literal (DR-3, chunk 2.3's boundary rule).
    """
    return any(registry.is_registered(key) and registry.descriptor(key).is_coupled for key in enabled_models)


def _tree_families() -> tuple[str, ...]:
    """Every consolidated-tree family a registered adapter declares: coupled first, then registration order.

    The base's literals listed ``tritonswmm`` first, and ``assert_summary_branch_layout`` names
    the first family that hits, so the order is behaviour. An adapter that declared no family
    contributes none.
    """
    declaring = [key for key in registry.keys() if _triton_family.declares(key) or _swmm_family.declares(key)]
    coupled = [key for key in declaring if registry.descriptor(key).is_coupled]
    ordered = coupled + [key for key in declaring if key not in coupled]
    out: list[str] = []
    for key in ordered:
        family = registry.family_for(key)
        if family not in out:
            out.append(family)
    return tuple(out)


def _heterogeneity_cause(mode: str) -> str:
    """The cause sentence for a short-member finding, licensed by the mode.

    Returned rather than interpolated inline so the performance and non-performance
    wordings sit beside each other and neither can be edited without seeing the other.
    """
    if mode in _PERFORMANCE_MODES:
        return "Most likely these members were produced by different solver builds emitting different column sets."
    return (
        "The cause is mode-specific and is not diagnosed here -- for this mode the live "
        "candidates are differing model configuration between the members or a differing "
        "parse of a member's model outputs, NOT a differing solver build."
    )


def describe_member_variable_sets(
    labels: list[str],
    variable_sets: list[object],
    *,
    mode: str,
) -> list[str]:
    """Per-member finding strings for the objects about to be joined at the member concat.

    One string per member, positionally aligned with ``labels``. A SHORT member names what
    IT lacks; a COMPLETE member in a mixed population says so and reports the population
    count, so a reader who opens ANY member learns whether the population was mixed rather
    than only a reader who happens to open a short one. A homogeneous population yields the
    same uniform string on every member.
    """
    from hhemt.process_simulation import (  # function-local: keeps the import graph acyclic
        diagnose_name_set_heterogeneity,
        format_missing_names,
    )

    union, short = diagnose_name_set_heterogeneity(labels, variable_sets)
    n = len(labels)
    if not short:
        return [f"uniform: all {n} member(s) carry the same {len(union)} variable(s) for mode {mode!r}"] * n
    missing_any = sorted({m for ms in short.values() for m in ms})
    out: list[str] = []
    for label in labels:
        if label in short:
            out.append(
                f"HETEROGENEOUS: this member (event_iloc {label}) LACKS variable(s) "
                f"{format_missing_names(short[label])} for mode {mode!r}; {len(short)} of {n} "
                "member(s) are short of the analysis-wide union. The join fills those "
                "variables with NaN for this member, so any cross-member statistic over "
                f"them is computed on a subset of the members. {_heterogeneity_cause(mode)}"
            )
        else:
            out.append(
                f"HETEROGENEOUS: this member (event_iloc {label}) carries the full variable "
                f"set for mode {mode!r}, but {len(short)} of {n} member(s) are short of it "
                f"(missing across the analysis: {format_missing_names(missing_any)}). "
                "Cross-member statistics over those variables are computed on a subset."
            )
    return out


def is_surface_group(group: str) -> bool:
    """Whether ``group`` is a ``{family}/surface/{summary|timeseries}`` group, read from its path alone."""
    parts = group.strip("/").rsplit("/", 2)
    return len(parts) == 3 and parts[1] == "surface" and parts[2] in ("summary", "timeseries")


def _assert_store_index_current(store, operation: str) -> None:
    """Raise ``ProcessingError`` if the store just written does not carry a current consolidated-metadata index.

    The end-of-step run of ``analysis_validation.check_consolidated_metadata_current``: the store was published
    by ``write_datatree_zarr`` a moment ago, so a difference here is a defect in the write path and not a
    legacy store, and it must stop the step rather than reach a reader that trusts the index.
    """
    from hhemt.analysis_validation import check_consolidated_metadata_current
    from hhemt.exceptions import ProcessingError

    verdict = check_consolidated_metadata_current(store)
    if not verdict.passed:
        raise ProcessingError(operation=operation, filepath=str(store), reason=verdict.summary)


def _chunk_non_object_variables(ds: "xr.Dataset") -> "xr.Dataset":
    """Chunk every non-object variable of ``ds`` as ``open_datatree(..., chunks="auto")`` does.

    ``open_datatree`` with ``chunks="auto"`` refuses any object-dtype variable ("Can not use auto
    rechunking with object dtype"), so an already-stored tree holding one (a text column written
    before fixed-width encoding, or a cftime date column) would fail to open for every consumer.
    Open the tree without chunking and dask-chunk each non-object variable with dask's automatic
    sizing seeded by its stored chunk shape (the same sizing ``chunks="auto"`` applies), leaving
    object-dtype variables as lazy unchunked arrays.
    """
    from dask.array.core import normalize_chunks

    chunked_data_vars = {}
    chunked_coords = {}
    for name, variable in ds.variables.items():
        if variable.dtype.hasobject or name in ds.xindexes:
            continue
        preferred = variable.encoding.get("preferred_chunks") or {}
        previous_chunks = tuple(preferred.get(dim) for dim in variable.dims)
        if variable.shape:
            if any(size is None for size in previous_chunks):
                previous_chunks = None
            chunk_shape = normalize_chunks(
                tuple("auto" for _ in variable.dims),
                shape=variable.shape,
                dtype=variable.dtype,
                previous_chunks=previous_chunks,
            )
            chunks = dict(zip(variable.dims, chunk_shape, strict=True))
        else:
            chunks = "auto"
        chunked = variable.chunk(chunks)
        if name in ds.data_vars:
            chunked_data_vars[name] = chunked
        else:
            chunked_coords[name] = chunked
    if chunked_data_vars:
        ds = ds.assign(chunked_data_vars)
    if chunked_coords:
        ds = ds.assign_coords(chunked_coords)
    return ds


def _open_datatree_object_columns_unchunked(path) -> "xr.DataTree":
    """Open a DataTree zarr lazily, chunking every variable except object-dtype ones."""
    tree = open_store(path, chunks=None, cache=False)
    for _, node in tree.subtree_with_keys:
        node.dataset = _chunk_non_object_variables(node.to_dataset(inherit=False))
    return tree


class TRITONSWMM_analysis_post_processing:
    """Analysis-level consolidation for one TRITONSWMM_analysis.

    Reads each scenario's summary store (and, opt-in, its SWMM timeseries stores),
    concatenates them along ``event_iloc``, and writes ``analysis_datatree.zarr``.
    """

    # Maps consolidation mode to: (scenario_path_attr, spatial_coords)
    _MODE_CONFIG = {
        "tritonswmm_triton": (
            "output_tritonswmm_triton_summary",
            ["x", "y"],
        ),
        "tritonswmm_swmm_node": (
            "output_tritonswmm_node_summary",
            "node_id",
        ),
        "tritonswmm_swmm_link": (
            "output_tritonswmm_link_summary",
            "link_id",
        ),
        **_surface_triton_rows("mode_config"),
        "tritonswmm_performance": (
            "output_tritonswmm_performance_summary",
            None,
        ),
        "swmm_only_node": (
            "output_swmm_only_node_summary",
            "node_id",
        ),
        "swmm_only_link": (
            "output_swmm_only_link_summary",
            "link_id",
        ),
        # The standalone SWMM system summary shares the node summary's stem and selects the twelve system reductions
        # from it (`_STEM_VARIABLE_SELECTION`); it has no spatial dimension.
        "swmm_only_system": (
            "output_swmm_only_node_summary",
            None,
        ),
        "hecras2dpipe_swmm_node": (
            "output_hecras2dpipe_node_summary",
            "node_id",
        ),
        "hecras2dpipe_swmm_link": (
            "output_hecras2dpipe_link_summary",
            "link_id",
        ),
    }

    # Mode -> (how the mode picks variables from its per-scenario stem, the variable names). A stem that feeds two
    # groups (the standalone SWMM node summary store holds the system reductions beside the node variables, D19) is
    # split so that each variable lands in exactly one group: ``"include"`` keeps only the named variables and
    # ``"exclude"`` drops them. A mode absent here passes every variable of its stem through.
    _STEM_VARIABLE_SELECTION = {
        "swmm_only_system": ("include", tuple(LST_SWMM_SYSTEM_SUMMARY_VARIABLES)),
        "swmm_only_node": ("exclude", tuple(LST_SWMM_SYSTEM_SUMMARY_VARIABLES)),
    }

    # Every group of the consolidated tree is `{family}/{kind}` and holds TWO branches, `summary` (one
    # statistic per event and entity, REBUILDABLE from the per-scenario summary stores and rewritten per group
    # in place) and `timeseries` (APPEND-ONLY, one scenario at a time). The summary modes write the first.
    _MODE_TO_TREE_PATH = {
        "tritonswmm_triton": "tritonswmm/surface/summary",
        "tritonswmm_swmm_node": "tritonswmm/swmm_node/summary",
        "tritonswmm_swmm_link": "tritonswmm/swmm_link/summary",
        "tritonswmm_performance": "tritonswmm/performance/summary",
        **_surface_triton_rows("mode_tree"),
        "swmm_only_node": "swmm_only/swmm_node/summary",
        "swmm_only_link": "swmm_only/swmm_link/summary",
        "swmm_only_system": "swmm_only/system/summary",
        "hecras2dpipe_swmm_node": "hecras2dpipe/swmm_node/summary",
        "hecras2dpipe_swmm_link": "hecras2dpipe/swmm_link/summary",
    }

    # Mode -> the per-scenario summary stem the mode reads. Two modes can read one stem (the standalone SWMM node
    # store holds the system reductions beside the node variables), and a stem's record in the model log names every
    # `summary` group it fed and the variables each group received.
    _MODE_STEM = {
        "tritonswmm_triton": "TRITONSWMM_TRITON_summary",
        "tritonswmm_swmm_node": "TRITONSWMM_SWMM_node_summary",
        "tritonswmm_swmm_link": "TRITONSWMM_SWMM_link_summary",
        "tritonswmm_performance": "TRITONSWMM_perf_summary",
        **_surface_triton_rows("mode_stem"),
        "swmm_only_node": "SWMM_only_node_summary",
        "swmm_only_system": "SWMM_only_node_summary",
        "swmm_only_link": "SWMM_only_link_summary",
        "hecras2dpipe_swmm_node": "HECRAS2DPIPE_SWMM_node_summary",
        "hecras2dpipe_swmm_link": "HECRAS2DPIPE_SWMM_link_summary",
    }

    # The coupled node summary mode keeps the coupling-node flag in its `timeseries` group alone once its summary
    # branch is append-only, so a variable is never stored in two groups of one tree.
    _COUPLING_FLAG = "is_coupling_node"

    # Per-scenario TIMESERIES modes (opt-in via analysis_config.toggle_consolidate_timeseries).
    # Maps mode -> the scenario-path attr for the per-scenario series store: the SWMM node and link stores and the
    # gridded TRITON store (`timestep`, `y`, `x`) of EVERY model family that writes series: the coupled model,
    # the SWMM-only model (node and link) and the TRITON-only model (gridded). The per-rank performance series
    # (`timestep`, `Rank`) of the two TRITON families is consolidated too, on `elapsed_s` and a `Rank` axis fixed to the
    # largest rank count the compute configuration admits. Each lands in its own `timeseries`
    # group of analysis_datatree.zarr on that group's own `elapsed_s` axis. The gridded store is the large
    # one -- about 1 GB uncompressed per scenario per kept variable on a Norfolk grid -- which is why its slice is
    # written and read back in blocks and why the keep-list prune (`timeseries_keep_triton_gridded`) runs
    # before it is consolidated.
    _TIMESERIES_MODE_CONFIG = {
        "tritonswmm_swmm_node_ts": "output_tritonswmm_node_time_series",
        "tritonswmm_swmm_link_ts": "output_tritonswmm_link_time_series",
        "tritonswmm_triton_ts": "output_tritonswmm_triton_timeseries",
        "swmm_only_swmm_node_ts": "output_swmm_only_node_time_series",
        "swmm_only_swmm_link_ts": "output_swmm_only_link_time_series",
        "swmm_only_system_ts": "output_swmm_only_system_time_series",
        **_surface_triton_rows("ts_config"),
        "tritonswmm_performance_ts": "output_tritonswmm_performance_timeseries",
        # The observation-point series ride in the gridded store of the same model, as three more variables on their own
        # dimensions, so these four modes read the gridded store's path attribute and no store of their own exists.
        # The `summary` group is derived from the series slice (the maximum depth and its time per point), so it needs
        # no per-scenario summary stem.
        "tritonswmm_observation_ts": "output_tritonswmm_triton_timeseries",
    }

    # The observation modes: consolidated whenever the system config sets `observation_points`, whatever
    # `toggle_consolidate_timeseries` says, because the developer's ruling is that the points "must ultimately end up
    # consolidated in the main analysis level / experiment level .zarr".
    _OBSERVATION_SERIES_MODES = frozenset(
        {"tritonswmm_observation_ts", *(f"{family['mode']}_observation_ts" for family in _SURFACE_TRITON_FAMILIES)}
    )
    _OBSERVATION_MODES = _OBSERVATION_SERIES_MODES

    _TIMESERIES_MODE_TO_TREE_PATH = {
        "tritonswmm_swmm_node_ts": "tritonswmm/swmm_node/timeseries",
        "tritonswmm_swmm_link_ts": "tritonswmm/swmm_link/timeseries",
        "tritonswmm_triton_ts": "tritonswmm/surface/timeseries",
        "swmm_only_swmm_node_ts": "swmm_only/swmm_node/timeseries",
        "swmm_only_swmm_link_ts": "swmm_only/swmm_link/timeseries",
        "swmm_only_system_ts": "swmm_only/system/timeseries",
        **_surface_triton_rows("ts_tree"),
        "tritonswmm_performance_ts": "tritonswmm/performance/timeseries",
        "tritonswmm_observation_ts": "tritonswmm/triton_observation/timeseries",
    }

    # Mode -> the model whose per-scenario log records that mode's clearing. A model has one log of its own
    # (`log_{model}.json`), so the cleared and pending fields of the three tables below are read from, and written
    # to, the log of the model that wrote the store: the coupled model's log for the coupled modes, the standalone
    # SWMM model's for the SWMM-only modes, the standalone TRITON model's for the TRITON-only mode.
    _TIMESERIES_MODE_MODEL = {
        "tritonswmm_swmm_node_ts": "tritonswmm",
        "tritonswmm_swmm_link_ts": "tritonswmm",
        "tritonswmm_triton_ts": "tritonswmm",
        "swmm_only_swmm_node_ts": "swmm",
        "swmm_only_swmm_link_ts": "swmm",
        "swmm_only_system_ts": "swmm",
        **_surface_triton_rows("ts_model"),
        "tritonswmm_performance_ts": "tritonswmm",
        "tritonswmm_observation_ts": "tritonswmm",
    }

    # Mode -> (the log bool that records the store's clearing as done, the log list that records it as pending).
    _TIMESERIES_CLEARED_FIELDS = {
        "tritonswmm_swmm_node_ts": (
            "consolidated_node_timeseries_cleared",
            "consolidated_node_timeseries_clearing_pending",
        ),
        "tritonswmm_swmm_link_ts": (
            "consolidated_link_timeseries_cleared",
            "consolidated_link_timeseries_clearing_pending",
        ),
        "tritonswmm_triton_ts": (
            "consolidated_triton_timeseries_cleared",
            "consolidated_triton_timeseries_clearing_pending",
        ),
        "swmm_only_swmm_node_ts": (
            "consolidated_node_timeseries_cleared",
            "consolidated_node_timeseries_clearing_pending",
        ),
        "swmm_only_swmm_link_ts": (
            "consolidated_link_timeseries_cleared",
            "consolidated_link_timeseries_clearing_pending",
        ),
        "swmm_only_system_ts": (
            "consolidated_system_timeseries_cleared",
            "consolidated_system_timeseries_clearing_pending",
        ),
        **_surface_triton_rows("ts_cleared"),
        "tritonswmm_performance_ts": (
            "consolidated_performance_timeseries_cleared",
            "consolidated_performance_timeseries_clearing_pending",
        ),
        # The observation series group and its summary group are cut from ONE store and cleared together, so one pair
        # of fields serves both and the pending list names the variables of both groups.
        "tritonswmm_observation_ts": (
            "consolidated_observation_timeseries_cleared",
            "consolidated_observation_timeseries_clearing_pending",
        ),
    }

    # Bytes one write chunk of a series group, and one read-back block, is sized to. 32 MB is the developer-
    # facing chunk the shape fixes; a Norfolk gridded step is 537 x 551 float32 = 1.18 MB, so the block is 27 steps.
    _TIMESERIES_BLOCK_BYTES = 32_000_000

    # Bytes of one variable in a SPAN, the run of whole blocks a gridded event is decoded, written and read back in
    # (``_write_gridded_event``). A scenario's own gridded store is chunked deep in time and narrow in space (Norfolk:
    # 70 steps by 68 by 68), while a block of the consolidated group is shallow in time and spans the whole domain (27
    # steps), so decoding one block at a time would re-decompress every source chunk once per block that overlaps it.
    # A span is decoded once into one buffer held in memory (about this many bytes per variable being handled) and
    # each of its source chunks is read once per span it touches. 1 GiB holds one Norfolk source chunk row (about
    # 835 MB of one variable), so a chunk straddling a span edge is read twice at most; it is 33 blocks on that grid.
    # The SWMM, performance and observation read-back (``_stored_slice_equals``) uses the same bound.
    _TIMESERIES_VERIFY_SPAN_BYTES = 1_073_741_824

    # The two per-scenario hydrology capture stems (`processed/{stem}.zarr`) and the run-level report figures that
    # become data variables of `swmm_subcatchment_hydro/summary` (the capture stores them as attributes, which the
    # combine-attributes rule of a cross-event join would drop when two events differ).
    _HYDROLOGY_INFLOW_STEM = "hydrology_inflow_summary"
    _HYDROLOGY_RPT_STEM = "hydrology_rpt_summary"
    _HYDROLOGY_RUN_LEVEL_ATTRS = ("runoff_continuity_error", "flow_continuity_error", "system_flooding")

    def __init__(self, analysis: "TRITONSWMM_analysis") -> None:
        self._analysis = analysis

    def _observation_points_set(self) -> bool:
        """Whether the system config names an observation-point file (the observation groups are then unconditional)."""
        cfg_system = getattr(getattr(self._analysis, "_system", None), "cfg_system", None)
        return getattr(cfg_system, "observation_points", None) is not None

    # 2: the SWMM node/link time series left the datatree for analysis_timeseries.zarr (elapsed_s axis), the
    # coupling-node flag is always present in a coupled node store, and the flux and clearing toggles join the
    # fingerprint. Every tree consolidated at version 1 rebuilds once.
    # 3: every group holds a `summary` and a `timeseries` branch inside analysis_datatree.zarr, and
    # analysis_timeseries.zarr does not exist. Every tree consolidated at version 2 rebuilds its summary branches once
    # and its series branches not at all.
    # 4: the SWMM hydrology results are groups of the tree (`swmm_node_hydro` series and summary,
    # `swmm_subcatchment_hydro` summary), so every tree consolidated at version 3 rebuilds once and the next
    # consolidation appends the new groups from the per-scenario stores still on disk; a scenario whose stores were
    # already removed has no source for them and is refused by name.
    # 5: an analysis whose system config sets `observation_points` holds `{family}/triton_observation/timeseries` and
    # `{family}/triton_observation/summary` groups. A tree consolidated at version 4 holds none, because no scenario
    # of it had observation points, so the bump records that the group set changed and no group is added to such a tree.
    # 6: the experiment master carries every data group of a member tree, so the seven `coupling_diagnostics`
    # captures and any group added later reach experiment_datatree.zarr (the master had copied only `summary` and
    # `timeseries` groups by name), and every TRITON-bearing family holds a `performance/summary_by_rank` group (the
    # performance columns summed over `timestep`, dims `(event_iloc, Rank)`, beside the maximum-over-ranks
    # `performance/summary`). Every tree consolidated at version 5 rebuilds once; a member whose per-scenario
    # capture stores were removed and whose tree is gone has no source and is refused by name, as at version 4.
    CONSOLIDATION_VERSION = 6

    def _consolidation_inputs_fingerprint(self) -> str:
        """Hash of every input that determines the SHAPE of the consolidated tree.

        The consolidate guard rebuilds when this differs from the stamped value, so a
        consolidation-affecting config change invalidates an otherwise-complete tree
        with no operator action and no artifact deletion.

        Evaluated against ``self._analysis.cfg_analysis`` — which, because every consolidate
        Snakemake rule runs ``consolidate_workflow`` as a separate process that reads a persisted
        analysis config, is the config that SUBPROCESS loaded from disk, i.e. the same object
        the toggle-gated loops below read. That is why this predicate works where a
        driver-side kwarg cannot: the driver's in-memory config never reaches here.

        MAINTENANCE CONTRACT: add a field here whenever a config value starts gating
        WHAT LANDS in the tree. Do NOT add values that affect only bytes
        (``compression_level``) or provenance (git sha, timestamps) — those change on
        every run and would force a spurious rebuild every time.

        ONE TERM HERE IS NOT A CONFIG VALUE, AND THAT IS DELIBERATE. ``scenario_ids``
        hashes the SET of scenarios the tree is keyed by. Without it the guard is
        asymmetric: adding a scenario leaves every config field unchanged, so a
        complete-and-stamped tree is reused and the new scenario silently never lands.
        A count would not close it either — remove one scenario and add another and the
        count is identical. Do NOT remove this term as a contract violation; the
        contract is about what gates WHAT LANDS, and the scenario set gates it directly.
        """
        import hashlib
        import json

        from hhemt.scenario import compute_event_id_slug

        payload = {
            "consolidation_version": self.CONSOLIDATION_VERSION,
            "toggle_consolidate_timeseries": bool(
                getattr(self._analysis.cfg_analysis, "toggle_consolidate_timeseries", False)
            ),
            "toggle_coupling_exchange_flow": bool(
                getattr(self._analysis.cfg_analysis, "toggle_coupling_exchange_flow", False)
            ),
            "toggle_clear_scenario_timeseries_after_consolidation": bool(
                getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False)
            ),
            "timeseries_keep": self._timeseries_keep_for_fingerprint(),
            "enabled_model_types": sorted(self._analysis._get_enabled_model_types()),
            "toggle_use_swmm_for_hydrology": bool(
                getattr(
                    getattr(getattr(self._analysis, "_system", None), "cfg_system", None),
                    "toggle_use_swmm_for_hydrology",
                    False,
                )
            ),
            "observation_points_set": self._observation_points_set(),
            "scenario_ids": sorted(
                compute_event_id_slug(self._analysis._retrieve_weather_indexer_using_integer_index(ei))
                for ei in self._analysis.df_sims.index
            ),
        }
        # The runoff source joins the payload ONLY when it departs from the default, for the same reason as the group
        # below: a store consolidated under `rain_on_grid` is a different tree from one under `swmm_hydrographs`.
        from hhemt.runoff import selected_runoff_source

        _runoff_source = selected_runoff_source(self._analysis.cfg_analysis)
        if _runoff_source != "swmm_hydrographs":
            payload["runoff_source"] = _runoff_source
        # The coupling-diagnostics group joins the payload ONLY when the analysis departs from the defaults, so an
        # analysis that never sets these fields keeps the fingerprint it had before they existed and its stamped
        # tree is not rebuilt once for nothing.
        diagnostics = self._coupling_diagnostics_fingerprint()
        if diagnostics:
            payload["coupling_diagnostics"] = diagnostics
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _consolidated_root_attrs(self, inputs_fingerprint: str) -> dict:
        """The attributes of the consolidated store's root.

        ``runoff_source`` (DR-10) is stamped on every store the run writes, so a reader of the tree can tell a
        rain-on-grid run from a SWMM-hydrograph run without opening the config. A store consolidated before the
        stamp existed carries none and reads as ``swmm_hydrographs``, which is what every such run used.
        """
        from hhemt.runoff import selected_runoff_source

        cfg_analysis = self._analysis.cfg_analysis
        root_attrs = {
            "analysis_id": str(cfg_analysis.analysis_id),
            "output_creation_date": current_datetime_string(),
            "consolidation_version": self.CONSOLIDATION_VERSION,
            "consolidation_inputs_fingerprint": inputs_fingerprint,
            "runoff_source": selected_runoff_source(cfg_analysis),
        }
        # T3 of the coupling diagnostics: the two coupling-schedule values the run used, so a reader of the tree can
        # tell a baseline from a counterfactual without opening the config. Stamped only for a coupled analysis,
        # which is the only one the keys act on.
        if _coupled_enabled(self._analysis._get_enabled_model_types()):
            root_attrs["swmm_coupling_interval"] = int(getattr(cfg_analysis, "swmm_coupling_interval", 1))
            root_attrs["swmm_coupling_lag"] = int(getattr(cfg_analysis, "swmm_coupling_lag", 0))
            if getattr(cfg_analysis, "swmm_allow_ungraded_coupling_interval", False):
                from hhemt.swmm_utils import (
                    COUPLING_INTERVAL_STATUS_ATTR,
                    UNGRADED_COUPLING_INTERVAL_STATUS,
                    ungraded_coupling_interval,
                )

                if ungraded_coupling_interval(cfg_analysis, self._analysis._system.cfg_system.SWMM_model):
                    root_attrs[COUPLING_INTERVAL_STATUS_ATTR] = UNGRADED_COUPLING_INTERVAL_STATUS
        return root_attrs

    def _coupling_diagnostics_fingerprint(self) -> dict:
        """The config values that gate the coupling-diagnostics groups and attributes of the tree, non-defaults only.

        The captures gate which ``tritonswmm/coupling_diagnostics/*`` groups land; the two T3 values are stamped on
        the root as attributes, so a change to either changes the tree.
        """
        cfg = self._analysis.cfg_analysis
        out: dict = {}
        captures = [c.name for c in self._coupling_captures()]
        if captures:
            out["captures"] = captures
        if getattr(cfg, "swmm_coupling_interval", 1) != 1:
            out["swmm_coupling_interval"] = int(cfg.swmm_coupling_interval)
        if getattr(cfg, "swmm_coupling_lag", 0) != 0:
            out["swmm_coupling_lag"] = int(cfg.swmm_coupling_lag)
        if getattr(cfg, "swmm_substep", False):
            out["swmm_substep"] = True
        if getattr(cfg, "swmm_stock_ponding", False):
            out["swmm_stock_ponding"] = True
        if getattr(cfg, "swmm_flood_head_cap", 0) != 0:
            out["swmm_flood_head_cap"] = int(cfg.swmm_flood_head_cap)
        if getattr(cfg, "swmm_surcharge_method", "auto") in ("EXTRAN", "SLOT"):
            out["swmm_surcharge_method"] = cfg.swmm_surcharge_method
        if getattr(cfg, "swmm_head_tolerance_m", None) is not None:
            out["swmm_head_tolerance_m"] = float(cfg.swmm_head_tolerance_m)
        if getattr(cfg, "swmm_node_area_mean", 0) != 0:
            out["swmm_node_area_mean"] = int(cfg.swmm_node_area_mean)
        if getattr(cfg, "swmm_exchange_end_of_step", 0) != 0:
            out["swmm_exchange_end_of_step"] = int(cfg.swmm_exchange_end_of_step)
        if getattr(cfg, "swmm_node_volume_exact", 0) != 0:
            out["swmm_node_volume_exact"] = int(cfg.swmm_node_volume_exact)
        if getattr(cfg, "swmm_slot_full_area_flow", 0) != 0:
            out["swmm_slot_full_area_flow"] = int(cfg.swmm_slot_full_area_flow)
        if getattr(cfg, "swmm_allow_ungraded_coupling_interval", False):
            from hhemt.swmm_utils import (
                COUPLING_INTERVAL_STATUS_ATTR,
                UNGRADED_COUPLING_INTERVAL_STATUS,
                ungraded_coupling_interval,
            )

            if ungraded_coupling_interval(cfg, self._analysis._system.cfg_system.SWMM_model):
                out[COUPLING_INTERVAL_STATUS_ATTR] = UNGRADED_COUPLING_INTERVAL_STATUS
        return out

    def _coupling_captures(self) -> tuple:
        """The coupling-diagnostics captures this analysis asks for, none when the coupled model is not enabled."""
        from hhemt.process_simulation import expected_coupling_captures

        if not _coupled_enabled(self._analysis._get_enabled_model_types()):
            return ()
        return expected_coupling_captures(self._analysis.cfg_analysis)

    def _timeseries_keep_for_fingerprint(self) -> dict[str, list[str]]:
        """The RESOLVED keep-lists, per kind and enabled family, sorted so a reordered list does not rebuild.

        The keep-lists gate which variables land in the ``timeseries`` branches, so what they RESOLVE to (not the
        raw field text: ``None`` and ``"all"`` are one selection) joins the fingerprint.
        """
        from hhemt.timeseries_selection import FAMILIES_BY_KIND, keep_setting, resolve_keep

        enabled = set(self._analysis._get_enabled_model_types())
        families = {registry.family_for(m) for m in enabled if registry.is_registered(m)}
        out: dict[str, list[str]] = {}
        for kind, kind_families in FAMILIES_BY_KIND.items():
            value = keep_setting(self._analysis.cfg_analysis, kind)
            for family in kind_families:
                if family in families:
                    out[f"{kind}/{family}"] = sorted(resolve_keep(kind, family, value))
        return out

    def consolidate_to_datatree(
        self,
        compression_level: int = 5,
        verbose: bool = False,
        *,
        df_status=None,
    ) -> Path:
        """Assemble per-scenario summaries directly into a hierarchical DataTree zarr.

        No intermediate master-level per-mode flat zarrs are produced. The
        DataTree IS the canonical master-level artifact; per-scenario summaries
        are its only inputs.

        This method has no overwrite parameter. An existing tree is reused only when it
        is present, its log marks it complete, and both the inputs fingerprint and the
        consolidation build stamp still match; otherwise it is rebuilt. A forced rerun is
        requested through ``override_force_rerun`` on ``TRITONSWMM_analysis.run`` or
        ``submit_workflow``.
        """
        fname_out = self._analysis.analysis_paths.analysis_datatree_zarr
        if fname_out is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")

        # .exists() alone is an unreliable completion signal — a
        # present-but-corrupt zarr (a write that crashed mid-stream) .exists()
        # as True. Align with open_datatree()'s canonical signal: "already
        # consolidated" iff it exists AND datatree_consolidation_complete is True
        # (set only on a successful full write below). Present-but-incomplete
        # falls through to a clean rebuild.
        self._analysis._refresh_log()
        _log_complete = (
            hasattr(self._analysis.log, "datatree_consolidation_complete")
            and self._analysis.log.datatree_consolidation_complete.get() is True
        )
        # Staleness, distinct from the corruption signal above. A tree can be
        # intact AND complete and still have been built from different inputs than
        # the ones now on disk (the 2026-07-20 case: toggle_consolidate_timeseries
        # flipped ON in every persisted per-sub config, consolidation re-ran, output
        # silently unchanged). An ABSENT stamp is treated as stale, not as a match —
        # every tree consolidated before this stamp existed rebuilds exactly once.
        _inputs_fingerprint = self._consolidation_inputs_fingerprint()
        _stamped_fingerprint = (
            self._analysis.log.consolidation_inputs_fingerprint.get()
            if hasattr(self._analysis.log, "consolidation_inputs_fingerprint")
            else None
        )
        _inputs_match = _stamped_fingerprint == _inputs_fingerprint
        # Third reuse input, alongside _log_complete and _inputs_match. The reuse
        # early-return is the FIRST branch below, so this term must appear in BOTH
        # conditions: a disjunct added only to the rebuild branch would be unreachable.
        from hhemt.provenance import store_build_mismatch

        _stamped_build = (
            self._analysis.log.consolidation_build_stamp.get()
            if hasattr(self._analysis.log, "consolidation_build_stamp")
            else None
        )
        _build_why = store_build_mismatch(fname_out, _stamped_build)
        _build_mismatch = _build_why is not None
        # Fourth reuse input: the STORE's own root stamp. The summary branches are written in place and the root
        # attributes last (``_write_summary_branches``), and the reprocess delete removes them first, so a store
        # whose root carries no stamp, or another build's, is one a write or a delete was interrupted in. It is
        # read as incomplete however the log reads, and every summary group is then rewritten.
        _root_attrs = zarr_root_attrs(fname_out) if fname_out.exists() else {}
        _stamp_match = (
            _root_attrs.get("consolidation_version") == self.CONSOLIDATION_VERSION
            and _root_attrs.get("consolidation_inputs_fingerprint") == _inputs_fingerprint
        )
        # An allocated store is only as finished as its records and layout say, whatever its stamps and index say:
        # checked before the reuse path, so a store with its index still cannot be returned over a missing, stale or
        # unfinished event record. A re-allocation that removed the index also keeps it off the reuse path.
        allocation = self._write_through_allocation()
        # A store holding an allocation record while the transient two-pass setting is on is a MIXED store (DR-19):
        # some events may have written through, groups may be half-extended. It never takes the reuse path, and the
        # serial step finishes it below.
        mixed_store = False
        if allocation is not None:
            if self.two_pass_fallback_active() and self._unfinished_events(allocation):
                mixed_store = True
            else:
                self._refuse_unverified_allocation(allocation)
        elif self.two_pass_fallback_active() and self._allocation_record_on_disk() is not None:
            mixed_store = True
        if fname_out.exists() and _log_complete and _inputs_match and not _build_mismatch and not _stamp_match:
            if verbose:
                print(f"DataTree zarr present at {fname_out} but its root carries no current stamp — rewriting groups.")
        if (
            fname_out.exists()
            and _log_complete
            and _inputs_match
            and not _build_mismatch
            and _stamp_match
            and (allocation is None or zarr_store_has_index(fname_out))
            and not mixed_store
        ):
            if verbose:
                print(f"DataTree zarr already present at {fname_out} and log complete. Not overwriting.")
            # The tree is complete and verified, so this return follows the same state the full path ends in: a
            # removal killed midway (record pending) is finished and a scenario that became eligible is removed
            # (D22, D24 (e)). Nothing is rebuilt here.
            self._remove_cleared_scenario_directories(df_status=df_status)
            return fname_out
        if fname_out.exists() and _log_complete and (not _inputs_match or _build_mismatch):
            # NO PRE-DELETE, and for a stronger reason than before: this store holds the `timeseries` branches,
            # which with the clearing switch on exist nowhere else, so nothing here may remove or replace the
            # store as a whole. The summary groups are rewritten one by one in place (_write_summary_branches).
            # A reason this tier also owns: _retrieve_combined_output below raises FileNotFoundError when a
            # summary is absent, and when this method is called from the master's member-ensure loop that
            # exception is swallowed by allow_incomplete=True and the member is skipped -- so a pre-delete here
            # would destroy the member's store AND drop it from the master tree in one pass, silently.
            if verbose:
                _why = (
                    _build_why
                    if _build_mismatch
                    else (
                        "consolidation inputs changed "
                        f"(stamped={_stamped_fingerprint!r}, current={_inputs_fingerprint!r})"
                    )
                )
                print(f"DataTree zarr present at {fname_out} but {_why} — rebuilding.")
        if fname_out.exists() and not _log_complete:
            # NO PRE-DELETE -- see the sibling arm above.
            if verbose:
                print(f"DataTree zarr present at {fname_out} but log incomplete — rebuilding (treating as corrupt).")

        # An allocated store (``allocate_timeseries_store``) took each event's series from that event's own job, so
        # the serial step reads none of it; its records were checked above, before anything is written.

        start_time = time.time()
        tree_dict: dict[str, xr.Dataset] = {}
        from hhemt.run_plan import run_plan

        planned_families = {registry.family_for(key) for key in run_plan(self._analysis).adapter_keys}
        for mode, tree_path in self._MODE_TO_TREE_PATH.items():
            if tree_path.split("/", 1)[0] not in planned_families:
                continue
            scen_path_attr = self._MODE_CONFIG[mode][0]
            first_scen = TRITONSWMM_scenario(self._analysis.df_sims.index[0], self._analysis)
            if getattr(first_scen.scen_paths, scen_path_attr) is None:
                continue
            ds = self._retrieve_combined_output(mode)
            if mode in self._STEM_VARIABLE_SELECTION and not ds.data_vars:
                # A mode that selects variables from a shared stem has nothing to write when no scenario's stem holds
                # them (a stem written before the system reductions existed); an empty group would only mislead.
                continue
            apply_cf_attributes(ds, mode)
            tree_dict[tree_path] = ds

        # The native-mesh peak groups of the HEC-RAS keys (DR-3): `{key}/mesh/summary`, read back by
        # `hhemt.comparison.surface_fields`. Not `_MODE_CONFIG` modes: a scenario's mesh store is never cleared and the
        # group is never append-only, so no summary clearing record names it.
        for mesh_key, mesh_group in self._native_mesh_groups().items():
            mesh_ds = self._retrieve_mesh_output(mesh_key, mesh_group, fname_out)
            if mesh_ds is not None:
                tree_dict[mesh_group] = mesh_ds

        # Per-scenario time series (opt-in, default OFF) are NOT built into this in-memory tree: they are appended
        # one scenario at a time to the `timeseries` branches of the same store, inside the write block of
        # `_write_summary_branches` below. Rebuilding the summaries therefore never touches a series, which with
        # the clearing toggle on exists nowhere else. A missing per-scenario store raises FileNotFoundError there
        # exactly as the summary path does, which the master's member-ensure loop already tolerates under
        # allow_incomplete=True.

        root_attrs = self._consolidated_root_attrs(_inputs_fingerprint)
        tree_dict["/"] = xr.Dataset(attrs=root_attrs)
        tree = xr.DataTree.from_dict(tree_dict)
        apply_global_attributes(tree, analysis_id=str(self._analysis.cfg_analysis.analysis_id))

        from hhemt.cf_conventions import apply_producing_stamp, apply_provenance_core
        from hhemt.provenance import emit_provenance

        # BOTH halves, from one pass. `emitted_attrs` is what makes the crate's descriptors
        # STORE-SOURCED; omitting it here leaves the crate on the static base map and therefore
        # override-blind, which publishes the static base-map label for a mode whose store stamps a
        # different `long_name`. This is the only production call threading
        # `emitted_attrs` into the analysis/member-tier crate; the experiment tier's own
        # call is in sensitivity_analysis.py.
        _emitted_vars, _emitted_attrs = emitted_vars_and_attrs(
            [_ds for _p, _ds in tree_dict.items() if _p != "/"] + self._observation_crate_datasets()
        )
        _core_json, _graph_json = emit_provenance(
            self._analysis, emitted_vars=_emitted_vars, emitted_attrs=_emitted_attrs
        )
        apply_provenance_core(tree, core_json_str=_core_json)

        # Re-derive the scalar producing-stamp fast-path on the
        # root from the per-event coordinates that rode up on the assembled mode
        # datasets. Set only when uniform across ALL events (else absent + a
        # divergent breadcrumb); the per-event coordinate stays authoritative.
        _sha_vals: list[str] = []
        _semver_vals: list[str] = []
        for _mode_path, _mode_ds in tree_dict.items():
            if _mode_path == "/":
                continue
            if "hhemt_producing_sha" in _mode_ds.coords:
                _sha_vals.extend(str(v) for v in _mode_ds["hhemt_producing_sha"].values.tolist())
            if "hhemt_producing_version" in _mode_ds.coords:
                _semver_vals.extend(str(v) for v in _mode_ds["hhemt_producing_version"].values.tolist())
        apply_producing_stamp(tree, _sha_vals, _semver_vals)

        _stamp_triton_provenance(tree, self._analysis)
        _stamp_coupled_resume_evidence(tree, self._analysis, df_status=df_status)

        self._write_summary_branches(tree, fname_out, compression_level=compression_level, verbose=verbose)
        _assert_store_index_current(fname_out, "consolidate_to_datatree")

        from hhemt.metadata import write_rocrate_sidecar

        write_rocrate_sidecar(self._analysis.analysis_paths.analysis_dir, graph_json=_graph_json)

        # ARM REFRESH AT THE WRITE BOUNDARY. Three other sites write this file: eda(), publish()
        # (publishing._deposit_set), and the sensitivity master's consolidate_sensitivity_datatree,
        # which writes it when the directory runs as a master. A regular analysis that
        # CONSOLIDATED AND STOPPED runs none of them, so without this write it left
        # cfg_analysis.yaml asserting the PRIOR arm while the newest store beside it
        # was the current arm's. Written here, at the boundary that just wrote the store,
        # the file describes the store it sits next to.
        # UNCONDITIONAL and idempotent: no read of the on-disk arm is performed, because a
        # divergence test would have to parse and trust the value this write replaces, and
        # would decline to fire on a malformed file -- the state most in need of repair.
        # Perturbs no scheduling: this file is a declared input of NO emitted Snakemake
        # rule, and the mtime-preserving rewrite primitive is migration-only.
        # DOES NOT cover readers for which this file is the ONLY record of the arm: an
        # archived tree, a bundle emitted from a root whose file was already stale, and a
        # migration still cannot detect that a directory's arm was changed back.
        import yaml as _yaml

        (self._analysis.analysis_paths.analysis_dir / "cfg_analysis.yaml").write_text(
            _yaml.safe_dump(self._analysis.cfg_analysis.model_dump(mode="json"))
        )

        self._analysis._refresh_log()
        if hasattr(self._analysis.log, "datatree_consolidation_complete"):
            self._analysis.log.datatree_consolidation_complete.set(True)
        if hasattr(self._analysis.log, "consolidation_version"):
            self._analysis.log.consolidation_version.set(self.CONSOLIDATION_VERSION)
        if hasattr(self._analysis.log, "consolidation_inputs_fingerprint"):
            self._analysis.log.consolidation_inputs_fingerprint.set(_inputs_fingerprint)
        # The convergent operand for the build gate: stamp the CONSOLIDATION build that
        # just wrote this store, minted inline per producing_stamp()'s rule that a stamp
        # records the code that actually ran the stage. Placed beside the fingerprint set
        # deliberately: both are written by the stage they gate and read back by that same
        # stage's reuse check, which is what lets each converge. Deliberately NOT the tree
        # root's hhemt_producing_sha: that value is frozen at PROCESSING time, so comparing
        # it against the running consolidation build mismatches on every call -- each
        # rebuild re-derives the same processing-stage sha, and the next consolidation
        # rebuilds again, indefinitely.
        if hasattr(self._analysis.log, "consolidation_build_stamp"):
            from hhemt.provenance import _write_consolidate_manifest
            from hhemt.provenance import producing_stamp as _producing_stamp

            _stamp = _producing_stamp()
            self._analysis.log.consolidation_build_stamp.set(str(_stamp.get("hhemt_sha") or ""))
            _write_consolidate_manifest(self._analysis.analysis_paths.analysis_dir, _stamp)
        elapsed_s = time.time() - start_time
        self._analysis.log.add_sim_processing_entry(fname_out, get_file_size_MiB(fname_out), elapsed_s, True)
        # AFTER THE LAST CLEARING (D24 (e)): the stores of every scenario are in the tree and read back, the complete
        # flag above is set, so a scenario that holds nothing the tree lacks has its directory removed.
        self._remove_cleared_scenario_directories(df_status=df_status)

        # Write the analysis-level DU sentinel. Compare-and-write semantics in
        # du_sentinels.write_du_sentinel preserve mtime on idempotent re-runs,
        # so consumer rules that declare _du.json as input: are not cascade-rerun.
        from hhemt.du_sentinels import _infer_scope, sum_child_sentinels

        # DERIVED, never hardcoded. `scope` here is a BEHAVIOURAL SWITCH, not a label:
        # sum_child_sentinels (du_sentinels.py) tests `scope == "analysis"` to add
        # _EPHEMERAL_TOP_LEVEL_DIRS = {"_test"} to its skip set, so the value changes the
        # computed total and not merely the recorded string.
        #
        # There are three production call sites -- consolidate_workflow.main (the runner,
        # both the master/multisim path and the per-member `--member-id` path), the
        # per-member loop inside sensitivity_analysis's consolidate_sensitivity_datatree
        # (which calls this for every member unconditionally), and
        # TRITONSWMM_analysis._consolidate_analysis_outputs. A member's own
        # `analysis_paths.analysis_dir` IS its member root, so a literal "analysis"
        # mislabels every member root any of them touches; the site where this derivation
        # does the real work is that per-member loop, which runs for every member each
        # time the master consolidate runs.
        #
        # The per-member DU-sentinel write in consolidate_workflow.main (a scope="member" sentinel,
        # written when `--member-id` is passed) corrected the label on the
        # per-member RULE path -- but it fires as a rule SIDE-EFFECT. Deriving here
        # removes the dependency on any rule firing again.
        _du_scope_dir = self._analysis.analysis_paths.analysis_dir
        sum_child_sentinels(
            _du_scope_dir,
            scope=_infer_scope(_du_scope_dir, _du_scope_dir),
            child_scope_dirs=["members", "sims"],
        )

        if verbose:
            print(f"Wrote DataTree zarr to {fname_out} in {elapsed_s:.1f}s")
        return fname_out

    def _write_summary_branches(
        self,
        tree: "xr.DataTree",
        store: Path,
        *,
        compression_level: int = 5,
        verbose: bool = False,
    ) -> None:
        """Write the ``summary`` groups of ``tree`` into ``store`` IN PLACE, then the series, the clearing, the root.

        The store is never replaced as a whole (``write_datatree_zarr``'s publish through a rename-aside is not
        used for it), because it also holds the ``timeseries`` branches, which are append-only and which with the
        clearing switch on are the only copy of the series. One ``deferred_consolidation`` block covers the whole
        write, so the zarr index is rebuilt once at the end, and a kill inside it leaves a store with no index
        that the next consolidation reads as incomplete. Order inside the block: (1) the root stamp is removed, so
        an interrupted write is recognisable; (2) each summary group is written by ``_write_summary_group``, which
        rewrites the group whole while every scenario still holds its own summary store and otherwise plans each
        event; (3) a ``summary`` group of a mode the analysis no longer produces is removed unless a scenario's
        record names it; (4) the ``timeseries`` branches are appended when the toggle is on, except in a store the
        allocation step created, whose event jobs wrote them (``write_event_series``); (5) with the clearing
        switch on, each scenario's per-scenario summary stores are deleted once every slice reads back; (6) the root
        attributes, stamp included, are written last. A scenario recorded as cleared that has left the analysis
        refuses before anything is written, because its slice is the only copy and a whole-group rewrite would drop it.
        """
        from hhemt.du_sentinels import delete_and_account

        at_layout_30 = self._groups_holding_layout_30_arrays(Path(store))
        if at_layout_30:
            from hhemt.version_migration.constants import LAYOUT_VERSION

            raise ProcessingError(
                "write the summary branches of the consolidated tree",
                str(store),
                f"{at_layout_30[0]} holds a summary directly at its layout-30 path (and {len(at_layout_30) - 1} other "
                f"group(s) like it); layout {LAYOUT_VERSION} stores it at {{family}}/{{kind}}/summary. Writing a "
                "`summary` group inside it would leave a hybrid tree, so migrate the tree (hhemt migrate) first.",
            )
        self._assert_no_cleared_event_dropped(Path(store), tree)
        written: set[str] = set()
        clear = bool(
            getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False)
        )
        with deferred_consolidation(store):
            update_zarr_root_attrs(store, remove=CONSOLIDATION_STAMP_ATTRS)
            for path, node in tree.subtree_with_keys:
                if not node.has_data:
                    continue
                group = path.lstrip("/")
                self._write_summary_group(Path(store), group, node.dataset, compression_level=compression_level)
                written.add(group)
            for stale in sorted(set(self._MODE_TO_TREE_PATH.values()) - written):
                stale_dir = Path(store) / stale
                if stale_dir.exists() and not self._group_named_by_a_record(stale):
                    delete_and_account(
                        [stale_dir], scope_dir=self._analysis.analysis_paths.analysis_dir, scope="analysis"
                    )
            if getattr(self._analysis.cfg_analysis, "toggle_consolidate_timeseries", False):
                self._consolidate_series_groups(verbose=verbose)
                self.consolidate_hydrology(verbose=verbose, compression_level=compression_level)
            elif self._observation_points_set():
                # The observation groups are unconditional: the developer's ruling is that observation points end up
                # consolidated in the analysis-level zarr, and the toggle names the gridded and SWMM series.
                self.consolidate_timeseries(verbose=verbose, observation_only=True)
            self._consolidate_coupling_diagnostics(Path(store), compression_level=compression_level, verbose=verbose)
            self._consolidate_performance_by_rank(Path(store), compression_level=compression_level, verbose=verbose)
            if clear:
                self._clear_summary_stores(Path(store), drop_flag=self._exclude_coupling_flag())
            # The write merges, and a graded run must not keep the status of the run whose results it replaced.
            from hhemt.swmm_utils import COUPLING_INTERVAL_STATUS_ATTR

            update_zarr_root_attrs(store, dict(tree.attrs), remove=(COUPLING_INTERVAL_STATUS_ATTR,))

    # ------------------------------------------------------------------------------------------------
    # The coupling-diagnostics groups
    # ------------------------------------------------------------------------------------------------

    #: Tree path of the per-capture groups: ``tritonswmm/coupling_diagnostics/{name}``.
    _COUPLING_DIAGNOSTICS_GROUP = "tritonswmm/coupling_diagnostics"
    #: Longest chunk along a capture's own (non-event) dimension; a per-step capture has millions of rows.
    _COUPLING_DIAGNOSTICS_CHUNK = 1 << 20
    #: Bytes above which one chunk of a coupling-diagnostics capture is split further. Half the 2 GiB the Blosc codec
    #: accepts, so a chunk of the widest variable plus the codec's own header and shuffle buffer stays under it.
    _COUPLING_DIAGNOSTICS_CHUNK_BYTES = 1 << 30

    @staticmethod
    def _stored_variable_names(paths, engine: str) -> xr.Dataset:
        """A Dataset holding one scalar per data-variable name of the stores at ``paths``, nothing loaded."""
        names: dict[str, None] = {}
        for path in paths:
            open_kwargs = {"chunks": None, "engine": engine, "decode_timedelta": False}
            if engine == "zarr":
                open_kwargs["consolidated"] = zarr_store_has_index(path)
            with xr.open_dataset(path, **open_kwargs) as stored:
                names.update(dict.fromkeys(str(name) for name in stored.data_vars))
        return xr.Dataset({name: 0 for name in names})

    def _consolidate_coupling_diagnostics(
        self, store: Path, *, compression_level: int = 5, verbose: bool = False
    ) -> list[str]:
        """Write one group per requested capture, each holding every scenario's store on ``event_iloc``.

        Must be called inside ``deferred_consolidation(store)``. A group is rewritten whole from the per-scenario
        stores when every scenario still holds its own. When some scenario's store is gone (its directory was
        removed after an earlier consolidation) and the group already exists in the tree, the group is left as it is:
        it was written while every store existed and the removed scenario's slice is only there. A scenario store
        that is missing with no group to fall back on is refused.

        The captures are ragged across scenarios (a longer event writes more steps), so the scenarios are joined on
        the union of their step or interval index and the shorter ones are padded with NaN. Returns the groups
        written.

        Raises
        ------
        FileNotFoundError
            If a scenario's store is absent and the tree holds no group for the capture.
        """
        from hhemt.process_simulation import coupling_capture_store_path

        written: list[str] = []
        out_type = self._analysis.cfg_analysis.target_processed_output_type
        engine = self._open_engine()
        plans = []
        for capture in self._coupling_captures():
            group = f"{self._COUPLING_DIAGNOSTICS_GROUP}/{capture.name}"
            event_ilocs = [int(i) for i in self._analysis.df_sims.index]
            paths = {
                ei: coupling_capture_store_path(
                    TRITONSWMM_scenario(ei, self._analysis).scen_paths, capture.name, out_type
                )
                for ei in event_ilocs
            }
            absent = [self._event_slug(ei) for ei, path in paths.items() if not path.exists()]
            if absent:
                if self._timeseries_group_state(store, group) is not None:
                    if verbose:
                        print(f"{group}: scenario store(s) {absent} are gone and the group exists; leaving it.")
                    continue
                raise FileNotFoundError(
                    f"coupling-diagnostics store {capture.name} is absent for scenario(s) {absent}; "
                    "reprocess them (hhemt reprocess) before consolidating"
                )
            # Every capture is checked from its stores' variable names, without loading them, before the first
            # group is written, so a refusal leaves the store as it was.
            self._refuse_unknown_variables(self._stored_variable_names(paths.values(), engine), group)
            plans.append((capture, group, paths))
        for capture, group, paths in plans:
            pieces = []
            for ei, path in paths.items():
                open_kwargs = {"chunks": None, "engine": engine, "decode_timedelta": False}
                if engine == "zarr":
                    open_kwargs["consolidated"] = zarr_store_has_index(path)
                with xr.open_dataset(path, **open_kwargs) as piece:
                    piece = piece.load()
                # An outer join needs every dimension indexed; a flat list dimension such as ``nonconverged_entry``
                # of the step capture has no coordinate and xarray refuses to align two sizes of it.
                piece = piece.assign_coords({d: np.arange(piece.sizes[d]) for d in piece.dims if d not in piece.coords})
                piece = piece.expand_dims(event_iloc=[ei]).assign_coords(
                    event_id=("event_iloc", [self._event_slug(ei)])
                )
                pieces.append(piece)
            ds = xr.concat(pieces, dim="event_iloc", join="outer", data_vars="all", coords="different", compat="equals")
            ds.attrs = {"capture": capture.name, "source_file": capture.raw_file}
            chunks = {
                d: (1 if d == "event_iloc" else min(int(ds.sizes[d]), self._COUPLING_DIAGNOSTICS_CHUNK))
                for d in ds.dims
            }
            # A variable over two long dimensions (the link-flow capture: 1,153,321 steps by 1,145 links) would take
            # a 4.8 GB chunk, which the Blosc codec refuses above 2 GiB ("Codec does not support buffers of >
            # 2147483647 bytes"). The longest dimension of the variable with the largest chunk is halved until that
            # chunk fits, so a capture whose chunks already fit keeps the shape it has always had.
            while True:
                worst = max(
                    ds.data_vars.values(),
                    key=lambda v: v.dtype.itemsize * int(np.prod([chunks[d] for d in v.dims], dtype="float64")),
                    default=None,
                )
                if worst is None:
                    break
                if worst.dtype.itemsize * int(np.prod([chunks[d] for d in worst.dims], dtype="float64")) <= (
                    self._COUPLING_DIAGNOSTICS_CHUNK_BYTES
                ):
                    break
                longest = max((d for d in worst.dims if d != "event_iloc"), key=lambda d: chunks[d])
                if chunks[longest] <= 1:
                    break
                chunks[longest] = -(-chunks[longest] // 2)
            prepared = ds.chunk(chunks)
            # A variable keeps the chunk shape its own scenario store wrote it with, and one that does not depend on
            # the event (the ``simtime`` coordinate) keeps it unchanged through the join. A dimension longer than
            # ``_COUPLING_DIAGNOSTICS_CHUNK`` is cut into several dask chunks here, and ``to_zarr`` refuses to write
            # them under an encoded chunk that spans two of them (measured: 1,153,321 rows against 1,048,576).
            for variable in prepared.variables.values():
                variable.encoding.pop("chunks", None)
                variable.encoding.pop("preferred_chunks", None)
            # The caller's block already holds this store open, and a block opened on a held store leaves the one
            # index rebuild to the outer block; stating the block here keeps the `consolidate=False` write inside
            # its own, which is what the write discipline checks.
            with deferred_consolidation(store):
                append_zarr(
                    prepared,
                    store,
                    group=group,
                    consolidate=False,
                    mode="w",
                    encoding=return_dic_zarr_encodings(prepared, compression_level),
                )
            written.append(group)
        return written

    # ------------------------------------------------------------------------------------------------
    # The per-rank performance summary groups
    # ------------------------------------------------------------------------------------------------

    #: Mode -> (the group, the per-scenario performance summary path attribute whose store names the per-rank store,
    #: the per-scenario performance series path attribute). The group is `{family}/performance/summary_by_rank`, beside
    #: the family's `performance/summary` (DR-19). Not a `_MODE_CONFIG` key and not a `_MODE_TO_TREE_PATH` value: its
    #: per-scenario store is never cleared by the summary clearing record and the group is never append-only.
    _PERFORMANCE_BY_RANK_GROUPS = {
        "tritonswmm_performance": (
            "tritonswmm/performance/summary_by_rank",
            "output_tritonswmm_performance_summary",
            "output_tritonswmm_performance_timeseries",
        ),
        **_surface_triton_rows("by_rank"),
    }

    def _event_performance_by_rank(self, scen, mode: str, summary_attr: str, series_attr: str) -> xr.Dataset | None:
        """One scenario's per-rank performance summary, or None when the scenario holds no source for it.

        The source is the scenario's own per-rank store when its processing log records the write as returned, else
        the scenario's per-rank performance series store reduced by ``performance_summary_by_rank`` (a scenario
        processed before the per-rank store existed), else none. A scenario whose directory was removed holds none.
        """
        from hhemt.process_simulation import performance_summary_by_rank, performance_summary_by_rank_store_path
        from hhemt.scenario_records import event_is_removed

        summary_path = getattr(scen.scen_paths, summary_attr)
        if summary_path is None or event_is_removed(
            self._analysis.analysis_paths.analysis_dir, self._event_slug(int(scen.event_iloc))
        ):
            return None
        outputs = scen.get_log(self._mode_model(mode)).processing_log.outputs
        engine = self._open_engine()

        def recorded(path) -> bool:
            if path is None or not Path(path).exists():
                return False
            entry = outputs.get(Path(path).name)
            return entry is not None and bool(entry.success)

        def load(path) -> xr.Dataset:
            open_kwargs = {"chunks": None, "engine": engine, "decode_timedelta": False}
            if engine == "zarr":
                open_kwargs["consolidated"] = zarr_store_has_index(path)
            with xr.open_dataset(path, **open_kwargs) as opened:
                return opened.load()

        by_rank_path = performance_summary_by_rank_store_path(summary_path)
        if recorded(by_rank_path):
            return load(by_rank_path)
        series_path = getattr(scen.scen_paths, series_attr)
        if recorded(series_path):
            return performance_summary_by_rank(load(series_path))
        return None

    def _consolidate_performance_by_rank(
        self, store: Path, *, compression_level: int = 5, verbose: bool = False
    ) -> list[str]:
        """Write each TRITON-bearing family's ``performance/summary_by_rank`` group, every scenario on ``event_iloc``.

        Must be called inside ``deferred_consolidation(store)``. The group is rewritten whole when every scenario
        holds a source for it (``_event_performance_by_rank``). When some scenario holds none and the group already
        exists, the group is left as it is: it was written while every source existed and a removed scenario's slice
        is only there. When some scenario holds none and the group does not exist, the group is not written and the
        scenarios are named in a warning, because a group with rows for some events only would pass for the whole
        analysis. Dims are ``(event_iloc, Rank)``; ``Rank`` is the union over the scenarios and a scenario with fewer
        ranks is NaN at the others. Returns the groups written.
        """
        from hhemt.process_simulation import NAME_SET_UNKNOWN, PERF_COLUMN_SET_COORD

        event_ilocs = [int(i) for i in self._analysis.df_sims.index]
        first = TRITONSWMM_scenario(event_ilocs[0], self._analysis)
        built: list[tuple[str, xr.Dataset]] = []
        written: list[str] = []
        for mode, (group, summary_attr, series_attr) in self._PERFORMANCE_BY_RANK_GROUPS.items():
            if getattr(first.scen_paths, summary_attr, None) is None:
                continue
            scens = {ei: TRITONSWMM_scenario(ei, self._analysis) for ei in event_ilocs}
            pieces = {
                ei: self._event_performance_by_rank(scens[ei], mode, summary_attr, series_attr) for ei in event_ilocs
            }
            absent = [self._event_slug(ei) for ei, piece in pieces.items() if piece is None]
            if absent:
                if self._timeseries_group_state(store, group) is not None:
                    if verbose:
                        print(f"{group}: scenario source(s) {absent} are gone and the group exists; leaving it.")
                else:
                    warnings.warn(
                        f"{group} was not written: scenario(s) {absent} hold neither a per-rank performance summary "
                        "store nor a per-rank performance series store to build it from. Reprocess them "
                        "(hhemt reprocess) and consolidate again.",
                        UserWarning,
                        stacklevel=2,
                    )
                continue
            lst_ds = []
            for ei in event_ilocs:
                piece = pieces[ei].assign_coords(event_iloc=[ei])
                # The producing-stamp and column-set coordinates are normalized exactly as `_retrieve_combined_output`
                # normalizes them, so a store written before either existed joins a stamped one.
                if "hhemt_producing_sha" not in piece.coords:
                    piece = piece.assign_coords(hhemt_producing_sha=("event_iloc", ["unknown"]))
                if "hhemt_producing_version" not in piece.coords:
                    piece = piece.assign_coords(hhemt_producing_version=("event_iloc", ["unknown"]))
                lst_ds.append(piece)
            if any(PERF_COLUMN_SET_COORD in d.coords for d in lst_ds):
                lst_ds = [
                    d
                    if PERF_COLUMN_SET_COORD in d.coords
                    else d.assign_coords({PERF_COLUMN_SET_COORD: ("event_iloc", [NAME_SET_UNKNOWN])})
                    for d in lst_ds
                ]
            ds = xr.concat(lst_ds, dim="event_iloc", combine_attrs="drop_conflicts", join="outer")
            ds = ds.assign_coords(event_id=("event_iloc", [self._event_slug(ei) for ei in event_ilocs]))
            # Every group is built and checked before the first one is written, so a refusal leaves the store as it was.
            self._refuse_unknown_variables(ds, group)
            apply_cf_attributes(ds, f"{mode}_by_rank")
            prepared = ds.chunk({d: max(int(ds.sizes[d]), 1) for d in ds.dims})
            for variable in prepared.variables.values():
                variable.encoding.pop("chunks", None)
                variable.encoding.pop("preferred_chunks", None)
            built.append((group, prepared))
        for group, prepared in built:
            with deferred_consolidation(store):
                append_zarr(
                    prepared,
                    store,
                    group=group,
                    consolidate=False,
                    mode="w",
                    encoding=return_dic_zarr_encodings(prepared, compression_level),
                )
            written.append(group)
        return written

    # ------------------------------------------------------------------------------------------------
    # The native-mesh peak groups
    # ------------------------------------------------------------------------------------------------

    def _native_mesh_groups(self) -> dict[str, str]:
        """Each planned adapter key that declares a native-mesh summary group, with the group's tree path (DR-3)."""
        from hhemt.adapters._hecras_family import MESH_SUMMARY_RENDERER
        from hhemt.run_plan import run_plan

        groups: dict[str, str] = {}
        for key in run_plan(self._analysis).adapter_keys:
            declared = registry.descriptor(key).consolidated_groups.get(MESH_SUMMARY_RENDERER)
            if declared is not None:
                groups[key] = declared.lstrip("/")
        return groups

    def _retrieve_mesh_output(self, key: str, group: str, store: Path) -> xr.Dataset | None:
        """Every scenario's peak results on adapter ``key``'s native mesh, joined on ``event_iloc``, or ``None``.

        Each scenario's own store (``consolidate`` of the adapter) holds the output-print series beside the peaks; the
        series are dropped, because their length differs between events, and what is left is face-valued. One group
        holds one mesh: the mesh variables are stored once, and a scenario whose mesh differs from the first's refuses
        the consolidation by name. A scenario whose directory was removed has no source; when ``group`` already exists
        in ``store`` it is kept as written (``None``), and when it does not, the consolidation refuses by name.
        A scenario with no store raises ``FileNotFoundError``, as a missing per-scenario summary does.
        """
        from hhemt.adapters._hecras_family import mesh_summary_path, peak_mesh_fields
        from hhemt.cf_conventions import apply_cf_attributes
        from hhemt.regrid import MESH_FACE_ID, MESH_FACE_NODES, MESH_NODE_ID, MESH_NODE_X, MESH_NODE_Y
        from hhemt.scenario import compute_event_id_slug
        from hhemt.scenario_records import event_is_removed

        events = [int(i) for i in self._analysis.df_sims.index]
        analysis_dir = self._analysis.analysis_paths.analysis_dir
        gone = [self._event_slug(ei) for ei in events if event_is_removed(analysis_dir, self._event_slug(ei))]
        if gone:
            if Path(store).is_dir() and self._timeseries_group_state(Path(store), group) is not None:
                return None
            raise ProcessingError(
                "consolidate a native-mesh summary group",
                store,
                f"scenario(s) {', '.join(gone)} have their directory removed, so {group} has no source for them and "
                "the group does not exist yet to keep",
            )
        pieces = []
        for ei in events:
            path = mesh_summary_path(self._event_sim_folder(ei), key)
            if not path.exists():
                raise FileNotFoundError(
                    f"Native-mesh summary store not found: {path}. Run {key} processing for scenario "
                    f"{self._event_slug(ei)} before consolidating."
                )
            opened = xr.open_dataset(
                path, engine="zarr", consolidated=zarr_store_has_index(path), chunks="auto", decode_timedelta=False
            )
            pieces.append(peak_mesh_fields(opened).expand_dims(event_iloc=[ei]))
        reference = pieces[0]
        for ei, piece in zip(events[1:], pieces[1:], strict=True):
            for name in (MESH_FACE_ID, MESH_NODE_ID, MESH_NODE_X, MESH_NODE_Y, MESH_FACE_NODES):
                if not np.array_equal(piece[name].values, reference[name].values):
                    raise ProcessingError(
                        "consolidate a native-mesh summary group",
                        store,
                        f"scenario {self._event_slug(ei)} holds a different mesh from scenario "
                        f"{self._event_slug(events[0])} ({name} differs); {group} holds one mesh",
                    )
        ds = xr.concat(pieces, dim="event_iloc", coords="minimal", compat="override", combine_attrs="drop_conflicts")
        event_ids = [
            compute_event_id_slug(self._analysis._retrieve_weather_indexer_using_integer_index(ei)) for ei in events
        ]
        ds = ds.assign_coords(event_id=("event_iloc", event_ids))
        apply_cf_attributes(ds, f"{key}_mesh")
        for name, entry in registry.descriptor(key).vocabulary_extension.items():
            if name in ds.data_vars:
                ds[name].attrs.update({attr: value for attr, value in entry.items() if value is not None})
        return ds

    # ------------------------------------------------------------------------------------------------
    # The `summary` branches: group writes, the per-scenario clearing record, and the branch read
    # ------------------------------------------------------------------------------------------------

    def _remove_cleared_scenario_directories(self, *, df_status=None) -> list[str]:
        """Remove ``sims/{event_id}/`` of every scenario that holds nothing the consolidated tree lacks (D24 (e)).

        A scenario is removed only when ALL of: the three switches are on (clearing, ``clear_raw`` covering every
        enabled model, every ``remove_after_processing`` class: ``removal_switches_on``); every enabled model
        completed; every enabled model's log records its summary stores and series stores cleared under a ``done``
        record (``scenario_stores_cleared``); and no zarr store is left under ``processed/`` (the hydrology and
        performance stores included, so a store no log names still blocks the removal). A failed,
        incomplete or unconsolidated scenario keeps its directory, logs and intermediates for diagnosis and resume.

        Order is D22's, in ``remove_scenario_directory``: record ``pending`` (full model logs, the last ``_du.json``,
        the directory listing, the completion verdicts, the ``df_status`` rows and, for a SWMM-only model, the
        report's ``Total elapsed time``), delete through ``delete_and_account``, record ``done``. A record found
        ``pending`` is finished without reading the directory. Returns the event ids removed this call.
        """
        from hhemt.scenario_records import (
            capture_system_overview_inps,
            event_is_removed,
            read_scenario_record,
            removal_switches_on,
            remove_scenario_directory,
            scenario_stores_cleared,
        )

        analysis = self._analysis
        analysis_dir = Path(analysis.analysis_paths.analysis_dir)
        enabled = list(analysis._get_enabled_model_types())
        switches_on = removal_switches_on(analysis.cfg_analysis, enabled)
        removed: list[str] = []
        for event_iloc in (int(i) for i in analysis.df_sims.index):
            evt = self._event_slug(event_iloc)
            sim = self._event_sim_folder(event_iloc)
            existing = read_scenario_record(analysis_dir, evt)
            if existing is not None and existing["state"] == "pending":
                remove_scenario_directory(analysis_dir, evt, sim)
                removed.append(evt)
                continue
            if not switches_on or event_is_removed(analysis_dir, evt) or not sim.is_dir():
                continue
            if not scenario_stores_cleared(sim, enabled):
                continue
            if any((sim / "processed").glob("*.zarr")) or any((sim / "processed").glob("*.nc")):
                continue
            scen = TRITONSWMM_scenario(event_iloc, analysis)
            verdicts = {m: bool(scen.model_run_completed(m)) for m in enabled}
            if not all(verdicts.values()):
                continue
            captured: dict = {}
            if df_status is not None and "event_iloc" in getattr(df_status, "columns", ()):
                rows = df_status[df_status["event_iloc"] == event_iloc]
                captured["df_status_rows"] = rows.drop(columns=["event_iloc"], errors="ignore").to_dict("records")
            rpt = scen.scen_paths.swmm_full_rpt_file
            # A scenario whose ONLY model is a standalone SWMM reader: it reads a SWMM model and
            # no TRITON one, which is what the report's own total elapsed is evidence of.
            only = enabled[0] if len(enabled) == 1 else None
            if (
                only is not None
                and not _triton_family.writes_triton_outputs(only)
                and _swmm_family.writes_swmm_outputs(only)
                and rpt is not None
                and Path(rpt).exists()
            ):
                from hhemt.swmm_output_parser import parse_total_elapsed

                captured["swmm_total_elapsed"] = parse_total_elapsed(Path(rpt))
            captured["system_overview_inp"] = capture_system_overview_inps(sim, analysis_dir)
            remove_scenario_directory(analysis_dir, evt, sim, run_completed=verdicts, captured=captured)
            removed.append(evt)
        return removed

    @staticmethod
    def _mode_model(mode: str) -> str:
        """The model whose per-scenario log records ``mode``'s summary stem: the model that wrote the store."""
        if mode.startswith("tritonswmm"):
            return "tritonswmm"
        # A surface-only TRITON family names its own modes, so the model is the family whose mode is a prefix of
        # ``mode``: ``triton_only*`` is ``triton`` and ``triton_loose*`` is ``tritonloose`` (DR-9).
        for key, family in _triton_family.families().items():
            if mode.startswith(family.mode):
                return key
        # Any other adapter names its modes ``{key}_...`` (DR-7), so the owner is the registered key that prefixes the
        # mode with an underscore, the longest key first so ``hecras2dpipe_swmm_link`` is never read as a shorter key's.
        for key in sorted(registry.keys(), key=len, reverse=True):
            if mode.startswith(f"{key}_"):
                return key
        return "swmm"

    def _mode_of_group(self, group: str) -> str | None:
        """The summary mode whose tree path ends ``group`` (a master's member prefix is ignored), or None."""
        for mode, tree_path in self._MODE_TO_TREE_PATH.items():
            if group == tree_path or group.endswith("/" + tree_path):
                return mode
        return None

    def _event_sim_folder(self, event_iloc: int) -> Path:
        """``sims/{event_id}`` of the event, built from the slug alone so no scenario is constructed."""
        return Path(self._analysis.analysis_paths.simulation_directory) / self._event_slug(int(event_iloc))

    def _summary_records(self, mode: str) -> dict[int, list[str]]:
        """Each event whose model log records ``mode``'s group as cleared, with the variable names the group received.

        Read straight from ``sims/{event_id}/log_{model}.json``, so it is cheap and builds no scenario. An event
        whose record does not name this mode's stem and group is not in the result, which is what keeps the two
        groups fed by one stem apart.
        """
        model = self._mode_model(mode)
        stem = self._MODE_STEM[mode]
        group = self._MODE_TO_TREE_PATH[mode]
        found: dict[int, list[str]] = {}
        for event_iloc in self._analysis.df_sims.index:
            record = summary_clearing_record(self._event_sim_folder(event_iloc), model)
            names = None if record is None else record["stems"].get(stem, {}).get(group)
            if names is not None:
                found[int(event_iloc)] = [str(n) for n in names]
        return found

    def _group_named_by_a_record(self, group: str) -> bool:
        """Whether any scenario's record names ``group``."""
        mode = self._mode_of_group(group)
        return mode is not None and bool(self._summary_records(mode))

    def _exclude_coupling_flag(self) -> bool:
        """Whether the coupled node summary leaves out the coupling-node flag.

        True when the clearing switch is on, and also when any scenario already records the node summary group as
        cleared: the group is then append-only, and turning the switch off later must not bring the flag into it as
        a new array beside the copy the node ``timeseries`` group already holds. With neither, nothing changes.
        """
        if bool(getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False)):
            return True
        return bool(self._summary_records("tritonswmm_swmm_node"))

    def _summary_tree_location(self) -> tuple[Path, str]:
        """The store holding this analysis's ``summary`` branches and the group prefix inside it.

        The analysis's own tree and no prefix, except for a sensitivity member whose log records its tree as moved
        (``pending`` or ``done``): its groups are then under ``{analysis_id}/`` of the master's
        ``experiment_datatree.zarr``, two directories above the member directory.
        """
        analysis = self._analysis
        analysis._refresh_log()
        moved = getattr(analysis.log, "member_tree_moved_to_master", None)
        if moved is not None and moved.get() in ("pending", "done"):
            member_dir = Path(analysis.analysis_paths.analysis_dir)
            return member_dir.parent.parent / EXPERIMENT_TREE_NAME, f"{analysis.cfg_analysis.analysis_id}/"
        store = analysis.analysis_paths.analysis_datatree_zarr
        if store is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")
        return Path(store), ""

    @staticmethod
    def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
        """Whether two arrays hold the same values, a missing value (NaN or NaT) matching a missing value."""
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" and b.dtype.kind in "fc":
            return bool(np.array_equal(a, b, equal_nan=True))
        if a.dtype.kind in "mM" and b.dtype.kind in "mM":
            gone_a, gone_b = np.isnat(a), np.isnat(b)
            return bool(np.array_equal(gone_a, gone_b) and np.array_equal(a[~gone_a], b[~gone_b]))
        return bool(np.array_equal(a, b))

    #: Smallest character width stored for a string coordinate along ``event_iloc``. The two per-event findings are
    #: sentences that grow with the variables they name, so they get far more room than an identifier or a stamp.
    _EVENT_STRING_WIDTH = {VARIABLE_SET_COORD: 2048, "perf_column_set_across_allocations": 2048}
    _EVENT_STRING_WIDTH_DEFAULT = 255
    #: Width of a string DATA variable along ``event_iloc`` (a per-entity attribute such as a node's ``type``): there is
    #: one value per entity and event, so the width is kept small, and a longer value is refused naming it.
    _EVENT_STRING_WIDTH_DATA = 64

    @staticmethod
    def _string_floor(name: str, is_coord: bool) -> int:
        """The fixed width of the string column ``name`` (a coordinate or a data variable) along ``event_iloc``."""
        cls = TRITONSWMM_analysis_post_processing
        default = cls._EVENT_STRING_WIDTH_DEFAULT if is_coord else cls._EVENT_STRING_WIDTH_DATA
        return cls._EVENT_STRING_WIDTH.get(str(name), default)

    @staticmethod
    def _prepare_summary_group(ds: xr.Dataset, compression_level: int) -> tuple[xr.Dataset, dict]:
        """``ds`` and the encoding that store a ``summary`` group one event per chunk, ready for ``to_zarr``.

        Chunk length 1 along ``event_iloc`` for every array that carries it, so an append or a region write of one
        event rewrites no chunk file that holds another event. A string coordinate along ``event_iloc`` is stored
        fixed-width at no less than ``_EVENT_STRING_WIDTH`` characters and compressed, because a fixed-width array
        keeps the width of the events present when it was created and a later event with a longer value would be cut
        short (a variable-length string is not used, since dask cannot size it when a reader opens the tree with
        automatic chunks).
        """
        prepared = ds.chunk({d: (1 if d == "event_iloc" else ds.sizes[d]) for d in ds.dims})
        encoding = return_dic_zarr_encodings(prepared, compression_level)
        import zarr

        compressor = zarr.codecs.BloscCodec(
            cname="zstd",
            clevel=compression_level,
            shuffle=zarr.codecs.BloscShuffle.shuffle,  # type: ignore
        )
        for name in [*prepared.coords, *prepared.data_vars]:
            coord = prepared[name]
            if coord.dtype.kind == "U" and "event_iloc" in coord.dims:
                floor = TRITONSWMM_analysis_post_processing._string_floor(str(name), name in prepared.coords)
                width = max(int(coord.dtype.itemsize // 4), floor)
                encoding[name] = {"dtype": f"<U{width}", "compressors": compressor}
        for name, var in prepared.variables.items():
            if "event_iloc" in var.dims:
                shape = tuple(1 if d == "event_iloc" else n for d, n in zip(var.dims, var.shape, strict=True))
                encoding.setdefault(name, {})["chunks"] = shape
        return prepared, encoding

    @staticmethod
    def _event_string_columns(ds: xr.Dataset) -> list[str]:
        """Names of every string-typed coordinate AND data variable of ``ds`` that runs along ``event_iloc``."""
        return [
            str(name)
            for name, var in ds.variables.items()
            if var.dtype.kind == "U" and "event_iloc" in var.dims and name != "event_iloc"
        ]

    @staticmethod
    def _set_string_column(ds: xr.Dataset, name: str, values: np.ndarray) -> xr.Dataset:
        """``ds`` with the string column ``name`` replaced by ``values`` (same dims and attributes)."""
        var = ds[name]
        if name in ds.coords:
            return ds.assign_coords({name: (var.dims, values, var.attrs)})
        return ds.assign({name: (var.dims, values, var.attrs)})

    @staticmethod
    def _widen_event_strings(ds: xr.Dataset, group: str = "") -> xr.Dataset:
        """``ds`` with every string coordinate and data variable along ``event_iloc`` cast to its fixed width.

        Width from ``_EVENT_STRING_WIDTH`` (default 255). A zarr string array keeps the width of the FIRST value
        written, and an append of a different width raises ``Mismatched dtypes`` (measured on Norfolk: ``<U37``
        stored, ``<U38`` appended, because event ids vary in length). Casting at group creation to a width no
        admissible value exceeds makes the first event stop deciding it. A value longer than its width would be cut
        by the cast, so it is refused naming the value, the column and ``group`` (the group it was bound for).
        """
        cls = TRITONSWMM_analysis_post_processing
        for name in cls._event_string_columns(ds):
            floor = cls._string_floor(name, name in ds.coords)
            values = ds[name].values
            widest = max((str(v) for v in values.ravel()), key=len, default="")
            if len(widest) > floor:
                raise ProcessingError(
                    "widen a string column along event_iloc",
                    group or name,
                    f"the value {widest!r} of column {name} in {group or 'the group'} has {len(widest)} characters "
                    f"and the fixed width is {floor}; no width fits it, so this value was not written",
                )
            ds = cls._set_string_column(ds, name, values.astype(f"<U{floor}"))
        return ds

    @staticmethod
    def _settle_interrupted_widening(store: Path, group: str) -> None:
        """Settle what a killed ``_widen_stored_strings`` left inside ``group``, before anything reads the group.

        Called at the first read of a group (``_timeseries_group_state``), because a leftover ``{name}.widening`` or
        ``{name}.widened_aside`` directory sits INSIDE the group and a reader sees it as an extra variable on
        ``event_iloc``. Per leftover: ``{name}.widened_aside`` with ``{name}`` present means the swap completed, so the
        aside is removed; with ``{name}`` absent the swap stopped between its two renames, so the aside (the old
        labels) is moved back to ``{name}``; ``{name}.widening`` is an unverified copy and is always removed (the
        widening is redone by the append that needs it). The old labels are therefore readable at every instant: they
        are under ``{name}`` or under ``{name}.widened_aside`` and, once settled, under ``{name}`` again.
        """
        import os
        import shutil

        base = Path(store) / group
        if not base.is_dir():
            return
        leftovers = [e for e in base.iterdir() if e.name.endswith((".widening", ".widened_aside"))]
        if not leftovers:
            return
        from hhemt.utils import deferred_consolidation

        with deferred_consolidation(store):
            for entry in sorted(leftovers, key=lambda e: e.name.endswith(".widening")):
                if not entry.exists():
                    continue
                if entry.name.endswith(".widened_aside"):
                    final = base / entry.name[: -len(".widened_aside")]
                    if final.exists():
                        shutil.rmtree(entry)  # EXEMPT-DU: transient-intermediate
                    else:
                        os.rename(entry, final)
                else:
                    shutil.rmtree(entry)  # EXEMPT-DU: transient-intermediate

    @staticmethod
    def _widen_stored_strings(store: Path, group: str, widths: dict[str, int]) -> None:
        """Rewrite the named string arrays of a stored group at the given widths, values unchanged and verified.

        Only the label arrays are rewritten (one string per event, or per event and entity); no data variable of the
        group is read or written, so a group whose per-scenario sources were cleared (the only copy of its data) is
        safe to widen. Each array is written beside the old one as ``{name}.widening``, read back equal to the old
        values, and then swapped in by two renames (old to ``{name}.widened_aside``), so a kill leaves either the old
        array or the new one under its name; a leftover of an interrupted swap is settled on the next call.
        """
        import os
        import shutil

        import zarr

        from hhemt.utils import deferred_consolidation

        with deferred_consolidation(store):
            root = zarr.open_group(store, mode="r+")
            base = Path(store) / group
            for name, width in widths.items():
                final, building, aside = base / name, base / f"{name}.widening", base / f"{name}.widened_aside"
                if building.exists():
                    shutil.rmtree(building)  # EXEMPT-DU: transient-intermediate
                if aside.exists():
                    if final.exists():
                        shutil.rmtree(aside)  # EXEMPT-DU: transient-intermediate
                    else:
                        os.rename(aside, final)
                old = root[f"{group}/{name}"]
                if old.dtype.kind != "U" or old.shards is not None:
                    raise ProcessingError(
                        "widen a stored string array",
                        store,
                        f"{group}/{name} is not a plain fixed-width string array, so it cannot be widened in place",
                    )
                values = np.asarray(old[...])
                wanted = values.astype(f"<U{width}")
                new = root.create_array(
                    f"{group}/{name}.widening",
                    shape=old.shape,
                    dtype=f"<U{width}",
                    chunks=old.chunks,
                    dimension_names=old.metadata.dimension_names,
                    attributes=dict(old.attrs),
                    compressors=old.compressors,
                    fill_value="",
                )
                new[...] = wanted
                if not np.array_equal(np.asarray(new[...]), wanted):
                    shutil.rmtree(building)  # EXEMPT-DU: transient-intermediate
                    raise ProcessingError(
                        "widen a stored string array",
                        store,
                        f"{group}/{name} did not read back equal at width {width}; the group was left as it was",
                    )
                os.rename(final, aside)
                os.rename(building, final)
                shutil.rmtree(aside)  # EXEMPT-DU: transient-intermediate

    @staticmethod
    def _fit_strings(store: Path, group: str, piece: xr.Dataset) -> xr.Dataset:
        """``piece`` with each string column along ``event_iloc`` cast to the stored array's width.

        Columns are the string coordinates and the string data variables. A stored array narrower than a value
        needs (a group created before widths were fixed) is first widened in place to the fixed width
        (``_widen_stored_strings``: labels only, verified, safe when the group's sources are cleared). A value that
        no fixed width holds is refused before any write, naming the value, the column and the group.
        """
        import zarr

        cls = TRITONSWMM_analysis_post_processing
        root = zarr.open_group(store, mode="r")
        widen: dict[str, int] = {}
        stored_width: dict[str, int] = {}
        for name in cls._event_string_columns(piece):
            if f"{group}/{name}" not in root:
                continue
            width = int(root[f"{group}/{name}"].dtype.itemsize // 4)
            widest = max((str(v) for v in piece[name].values.ravel()), key=len, default="")
            floor = cls._string_floor(name, name in piece.coords)
            if len(widest) > max(width, floor):
                raise ProcessingError(
                    "append a scenario to a group",
                    store,
                    f"the value {widest!r} of {name} needs {len(widest)} characters and the fixed width of {group} "
                    f"is {max(width, floor)}; no width fits it, so this value was not written",
                )
            if len(widest) > width:
                widen[name] = floor
                width = floor
            stored_width[name] = width
        if widen:
            cls._widen_stored_strings(Path(store), group, widen)
        fitted = piece
        for name, width in stored_width.items():
            fitted = cls._set_string_column(fitted, name, piece[name].values.astype(f"<U{width}"))
        return fitted

    def _refuse_unknown_variables(self, ds: xr.Dataset, group: str) -> None:
        """Raise ``ProcessingError`` when ``ds`` carries a data variable that ``group``'s vocabulary does not name.

        The vocabulary is hhemt's CF tables plus the extension of the one adapter that owns ``group``
        (``registry.owner_of_group``); a toolkit-owned group has no extension. Called once per write, before the
        write's first mutation of the store.
        """
        owner = registry.owner_of_group(group)
        known = known_variable_names(owner)
        unknown = sorted(str(name) for name in ds.data_vars if str(name) not in known)
        if not unknown:
            return
        table = (
            f"the vocabulary_extension of adapter {owner.declare().key!r}"
            if owner is not None
            else "a CF variable table in cf_conventions"
        )
        raise ProcessingError(
            "consolidate a group of the analysis store",
            self._analysis.analysis_paths.analysis_datatree_zarr,
            f"{group} carries variable(s) {unknown} outside hhemt's output vocabulary; add each to {table}. "
            "Nothing was written.",
        )

    def _common_grid_id(self) -> str:
        return SurfaceProducts.for_system(self._analysis._system.cfg_system).common_grid_id()

    @staticmethod
    def _check_surface_for_write(attrs, expected: str, group: str) -> None:
        check_common_grid_id(attrs, expected, group, operation="consolidate surface", allow_unstamped=True)

    @staticmethod
    def _stamp_surface_group(store: Path, group: str, digest: str) -> None:
        update_zarr_root_attrs(Path(store) / group, {"common_grid_id": digest})

    def _write_summary_group(
        self,
        store: Path,
        group: str,
        ds: xr.Dataset,
        *,
        compression_level: int = 5,
        whole: bool = False,
    ) -> None:
        """Write one ``summary`` group, whole while every event still has its own store and per event otherwise.

        Whole means ``to_zarr(group=..., mode="w")``, which replaces that group only and recomputes the
        variable-set record over every event. Once any event records its summary stores as cleared, the group is
        the only copy of that event and is never replaced: each event is kept, verified, rewritten in place or
        appended (``_write_summary_group_by_event``). ``whole`` forces the whole write for a caller whose source
        still holds every event, such as a sensitivity master copying a member tree that has not been removed.
        """
        self._refuse_unknown_variables(ds, group)
        if is_mesh_group(group) or is_mesh_dataset(ds):
            check_mesh_store(ds, group)
        digest = None
        if is_surface_group(group):
            digest = self._common_grid_id()
            self._check_surface_for_write(ds.attrs, digest, group)
            self._check_surface_for_write(zarr_root_attrs(store / group), digest, group)
            ds = ds.assign_attrs(common_grid_id=digest)
        mode = self._mode_of_group(group)
        cleared = {} if whole or mode is None else self._summary_records(mode)
        if not cleared:
            prepared, encoding = self._prepare_summary_group(ds, compression_level)
            with deferred_consolidation(store):
                append_zarr(prepared, store, group=group, consolidate=False, mode="w", encoding=encoding)
            return
        with deferred_consolidation(store):
            self._write_summary_group_by_event(store, group, ds, cleared, compression_level)
            if digest is not None:
                self._stamp_surface_group(store, group, digest)

    def _group_event_ids(self, store: Path, group: str) -> list[str]:
        """The ``event_id`` values of the stored group, or an empty list when it does not exist or has none."""
        if self._timeseries_group_state(store, group) is None:
            return []
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        return [str(v) for v in stored["event_id"].values] if "event_id" in stored.coords else []

    def _assert_no_cleared_event_dropped(self, store: Path, tree: "xr.DataTree") -> None:
        """Refuse, before anything is written, a stored ``summary`` event that is no longer part of the analysis.

        A scenario recorded as cleared is refused by name, because its slice is the only copy and a group rewrite
        would drop it. Any other stored event that has left the analysis is refused too when its group is
        append-only, because an append-only group has no way to drop a row.
        """
        if not Path(store).is_dir():
            return
        current = {self._event_slug(ei) for ei in self._analysis.df_sims.index}
        for path, node in tree.subtree_with_keys:
            group = path.lstrip("/")
            mode = self._mode_of_group(group)
            if not node.has_data or mode is None:
                continue
            stale = [ident for ident in self._group_event_ids(store, group) if ident not in current]
            if not stale:
                continue
            model, stem = self._mode_model(mode), self._MODE_STEM[mode]
            sim_dir = Path(self._analysis.analysis_paths.simulation_directory)
            for ident in stale:
                record = summary_clearing_record(sim_dir / ident, model)
                if record is not None and group in record["stems"].get(stem, {}):
                    raise ProcessingError(
                        "consolidate the summary branches",
                        store,
                        f"scenario {ident} is recorded as cleared in {group} but is no longer part of the analysis; "
                        "its slice there is the only copy and a cleared scenario cannot be dropped from a group. "
                        "Nothing was written.",
                    )
            if self._summary_records(mode):
                raise ProcessingError(
                    "consolidate the summary branches",
                    store,
                    f"{group} is append-only because scenarios were cleared from it, and it holds "
                    f"{', '.join(stale)}, which {'is' if len(stale) == 1 else 'are'} no longer part of the analysis; "
                    "an append-only group cannot drop an event. Nothing was written.",
                )

    def _ensure_group_variables(self, store: Path, group: str, piece: xr.Dataset, compression_level: int) -> None:
        """Create in ``group`` every variable of ``piece`` the group lacks, NaN over the events it already holds.

        Appending an event that carries a variable the group does not hold would raise on the mismatched
        ``event_iloc`` sizes (measured), so the new array is created first at the group's current length.
        """
        state = self._timeseries_group_state(store, group)
        if state is None:
            return
        missing = [v for v in piece.data_vars if v not in state[0]]
        if not missing:
            return
        n_events = len(state[1])
        arrays = {}
        for name in missing:
            da = piece[name]
            shape = tuple(n_events if d == "event_iloc" else da.sizes[d] for d in da.dims)
            if da.dtype.kind in "mM":
                fill = np.full(shape, np.datetime64("NaT"), dtype=da.dtype)
            else:
                fill = np.full(shape, np.nan, dtype=da.dtype if da.dtype.kind == "f" else "float64")
            arrays[name] = (da.dims, fill)
        grown = xr.Dataset(arrays)
        encoding = return_dic_zarr_encodings(grown, compression_level)
        for name, da in grown.data_vars.items():
            shape = tuple(1 if d == "event_iloc" else n for d, n in zip(da.dims, da.shape, strict=True))
            encoding.setdefault(name, {})["chunks"] = shape
        with deferred_consolidation(store):
            append_zarr(grown, store, group=group, consolidate=False, mode="a", encoding=encoding)

    def _summary_piece(self, ds: xr.Dataset, event_iloc: int) -> xr.Dataset:
        """One event of the combined ``summary`` Dataset, loaded and stripped of the encodings it was read with."""
        piece = ds.sel(event_iloc=[int(event_iloc)]).load()
        for variable in piece.variables.values():
            variable.encoding = {}
        return piece

    def _write_summary_group_by_event(
        self,
        store: Path,
        group: str,
        ds: xr.Dataset,
        cleared: dict[int, list[str]],
        compression_level: int,
    ) -> None:
        """Plan and perform the write of an append-only ``summary`` group, one event at a time.

        An event recorded cleared is ``kept`` as it stands (and must be there with every recorded variable, else
        the write refuses naming it). Any other event is ``verified`` when its stored slice already equals the
        combined Dataset's, ``rewrite`` in place when it differs, and ``append`` when it is new; a variable the
        event carries and the group lacks is created first, NaN over the events already stored, and a variable
        the event lacks is NaN at it, exactly as the whole-group join fills. Every written slice is read back.
        """
        slug_of = self._event_slug
        state = self._timeseries_group_state(store, group)
        for event_iloc in sorted(cleared):
            held = state is not None and event_iloc in state[1]
            missing = (
                sorted(set(cleared[event_iloc]) - set(state[0])) if state is not None else list(cleared[event_iloc])
            )
            if not held or missing:
                raise ProcessingError(
                    "keep a cleared scenario's summary slice",
                    store,
                    f"scenario {slug_of(event_iloc)} (event_iloc {event_iloc}) records its summary stores as cleared, "
                    f"but {group} does not hold its slice with every recorded variable (missing {missing}, event "
                    f"present: {held}); re-running the simulation is the only remedy. Nothing was written for it.",
                )
        for event_iloc in (int(v) for v in ds["event_iloc"].values):
            if event_iloc in cleared:
                continue
            piece = self._summary_piece(ds, event_iloc)
            state = self._timeseries_group_state(store, group)
            present = state is not None and event_iloc in state[1]
            if present and self._stored_slice_equals(store, group, piece, event_iloc):
                continue
            self._ensure_group_variables(store, group, piece, compression_level)
            prepared = self._fit_strings(store, group, piece)
            with deferred_consolidation(store):
                if present:
                    position = self._timeseries_group_state(store, group)[1].index(event_iloc)
                    append_zarr(
                        prepared.drop_vars([c for c in prepared.coords if "event_iloc" not in prepared[c].dims]),
                        store,
                        group=group,
                        consolidate=False,
                        mode="r+",
                        region={"event_iloc": slice(position, position + 1)},
                    )
                else:
                    append_zarr(prepared, store, group=group, consolidate=False, mode="a", append_dim="event_iloc")
            if not self._stored_slice_equals(store, group, piece, event_iloc):
                raise ProcessingError(
                    "read back a summary slice",
                    store,
                    f"the slice of scenario {slug_of(event_iloc)} (event_iloc {event_iloc}) in {group} does not equal "
                    "the data it was written from; its own summary stores were kept",
                )

    def _event_summary_dataset(self, mode: str, event_iloc: int, *, drop_flag: bool) -> xr.Dataset:
        """One scenario's own summary store for ``mode``, opened lazily, after its completeness checks.

        Raises ``FileNotFoundError`` when the store is absent, or present without a successful processing-log record
        (a write that did not return may have left a fill-filled partial), so every handler that already catches
        that type for a missing summary keeps catching it.
        """
        from hhemt.scenario_records import event_is_removed

        if event_is_removed(self._analysis.analysis_paths.analysis_dir, self._event_slug(event_iloc)):
            raise ProcessingError(
                "read a scenario's own summary store",
                self._analysis.analysis_paths.analysis_dir,
                f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) has its directory removed and its "
                f"log records no cleared {mode} summary, so the summary exists nowhere; it cannot be rebuilt",
            )
        scen = TRITONSWMM_scenario(event_iloc, self._analysis)
        summary_file = getattr(scen.scen_paths, self._MODE_CONFIG[mode][0])
        if summary_file is None:
            raise ValueError(
                f"Summary file path is None for mode '{mode}' and event_iloc={event_iloc}. "
                f"Check that the appropriate model types are enabled in system config."
            )
        if not summary_file.exists():
            raise FileNotFoundError(
                f"Summary file not found: {summary_file}. "
                f"Run timeseries processing with summary creation before consolidating."
            )
        # COMPLETENESS, not just existence. A kill inside write_zarr leaves a store that exists, opens and returns
        # fill for the chunks that never landed (measured: zarr writes the declared shape before the chunk bytes and
        # an absent chunk reads as fill_value). The per-model processing-log record is the only signal that attests
        # RETURN rather than PRESENCE, because add_sim_processing_entry runs after write_zarr returns. The error type
        # is FileNotFoundError on purpose: four enclosing handlers (eda.cross_sim_identity, eda.compute_sensitivity,
        # and the sensitivity consolidation) catch exactly (FileNotFoundError, ValueError) and skip with a warning,
        # and a distinct type would turn that skip into an abort.
        entry = scen.get_log(self._mode_model(mode)).processing_log.outputs.get(summary_file.name)
        if entry is None or not entry.success:
            raise FileNotFoundError(
                f"Summary store present but incomplete: {summary_file}. "
                "It carries no successful processing-log record, so its write did "
                "not return and it may be a fill-filled partial. Re-run timeseries "
                "processing for this scenario."
            )
        open_kwargs = {"chunks": "auto", "engine": self._open_engine(), "decode_timedelta": False}
        if open_kwargs["engine"] == "zarr":
            open_kwargs["consolidated"] = zarr_store_has_index(summary_file)
        ds = self._select_stem_variables(mode, xr.open_dataset(summary_file, **open_kwargs))
        if drop_flag and mode == "tritonswmm_swmm_node" and self._COUPLING_FLAG in ds.data_vars:
            ds = ds.drop_vars(self._COUPLING_FLAG)
        return ds

    def _read_cleared_summary(self, mode: str, event_iloc: int, names: list[str]) -> xr.Dataset:
        """A cleared event's slice of ``mode``'s ``summary`` group, restricted to the variables the record names.

        The slice carries the event's own coordinates (its position, its identifier and its producing stamps) and is
        loaded, so the Dataset does not stay tied to a store that a later append resizes. Its values are the ones the
        read-back proved equal to the deleted per-scenario store's. Raises ``FileNotFoundError`` naming the scenario
        and the group when the tree, the group, the event or a recorded variable is absent: the slice is then the
        only copy and the caller must not substitute anything for it.
        """
        store, prefix = self._summary_tree_location()
        group = prefix + self._MODE_TO_TREE_PATH[mode]
        slug = self._event_slug(event_iloc)
        if not Path(store).is_dir():
            raise FileNotFoundError(
                f"Scenario {slug} (event_iloc {event_iloc}) records its {mode} summary store as cleared, and the tree "
                f"that holds its only copy is absent: {store} (analysis {self._analysis.cfg_analysis.analysis_id})."
            )
        state = self._timeseries_group_state(store, group)
        missing = sorted(set(names) - set(state[0])) if state is not None else list(names)
        if state is None or event_iloc not in state[1] or missing:
            raise FileNotFoundError(
                f"Scenario {slug} (event_iloc {event_iloc}) records its {mode} summary store as cleared, but {group} "
                f"of {store} does not hold its slice (variables missing {missing}, group present: {state is not None})."
            )
        stored = xr.open_zarr(
            store, group=group, consolidated=zarr_store_has_index(store), chunks=None, decode_timedelta=False
        )
        positions = [int(v) for v in stored["event_iloc"].values]
        piece = stored.isel(event_iloc=[positions.index(event_iloc)])[list(names)].load()
        # The identifier is assigned for every event after the join, as it is for an event read from its own store.
        piece = piece.drop_vars("event_id") if "event_id" in piece.coords else piece
        return piece

    def _summary_slice_matches(self, store: Path, group: str, own: xr.Dataset, event_iloc: int) -> bool:
        """Whether the stored slice of ``event_iloc`` equals the scenario's own summary, nothing else standing in it.

        Every variable of ``own`` must read back equal to the stored one (a missing value matching a missing
        value), and every other data variable of the group must be entirely missing at the event, which is what the
        join leaves where the scenario lacks a variable another scenario has.
        """
        state = self._timeseries_group_state(store, group)
        if state is None or event_iloc not in state[1]:
            return False
        stored = xr.open_zarr(
            store, group=group, consolidated=zarr_store_has_index(store), chunks=None, decode_timedelta=False
        )
        read = stored.isel(event_iloc=[state[1].index(event_iloc)]).load()
        labels = set(own.coords) | {"event_id", VARIABLE_SET_COORD, "hhemt_producing_sha", "hhemt_producing_version"}
        for name in read.data_vars:
            if name not in own.data_vars:
                if name in labels:
                    continue
                if not bool(read[name].isnull().all()):
                    return False
                continue
            want, got = own[name].load(), read[name]
            if set(want.dims) != set(got.dims):
                return False
            want = want.transpose(*got.dims)
            if not self._arrays_equal(np.asarray(got.values), np.asarray(want.values)):
                return False
        return all(name in read.data_vars for name in own.data_vars)

    def _clear_summary_stores(self, store: Path, *, drop_flag: bool) -> None:
        """Delete each scenario's per-scenario summary stores once every slice of the scenario reads back.

        Per scenario and per model whose summary stores the analysis defines: a model whose log already records the
        clearing as ``pending`` is finished from the group and never compared against its half-deleted stores; a
        model with no record has each mode's slice read back from the store (a slice that does not match keeps the
        stores and raises naming the scenario), then the record is written as ``pending`` with each stem's groups and
        variable names, the stores are deleted through the deletion tool, and the record is set to ``done``. Peak disk
        use therefore ends near one copy of the summaries.
        """
        first = TRITONSWMM_scenario(self._analysis.df_sims.index[0], self._analysis)
        by_model: dict[str, list[str]] = {}
        for mode in self._MODE_TO_TREE_PATH:
            if getattr(first.scen_paths, self._MODE_CONFIG[mode][0]) is not None:
                by_model.setdefault(self._mode_model(mode), []).append(mode)
        for event_iloc in (int(i) for i in self._analysis.df_sims.index):
            if self._event_removed_and_in_tree(store, event_iloc, ()):
                # Removed (D24 (e)): its per-scenario summary stores were cleared under a done record before the
                # directory went; the data-loss guard for a missing slice is `_read_cleared_summary`'s.
                continue
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            for model, modes in by_model.items():
                log = scen.get_log(model)
                existing = getattr(log, SUMMARY_CLEARING_FIELD, None)
                record = parse_summary_clearing_record(None if existing is None else existing.get())
                if record is not None and record["state"] == "pending":
                    self._finish_pending_summary_clearing(scen, log, model, record, event_iloc, store)
                    record = parse_summary_clearing_record(getattr(log, SUMMARY_CLEARING_FIELD).get())
                # A partial re-process leaves a record that names only some of the model's stems; a stem it does not
                # name whose store is back is read back and cleared like any other, and joins the record.
                held = {} if record is None else record["stems"]
                modes = [m for m in modes if self._MODE_STEM[m] not in held]
                if not modes:
                    continue
                stems: dict[str, dict[str, list[str]]] = {}
                for mode in modes:
                    own = self._event_summary_dataset(mode, event_iloc, drop_flag=drop_flag)
                    group = self._MODE_TO_TREE_PATH[mode]
                    if not self._summary_slice_matches(store, group, own, event_iloc):
                        raise ProcessingError(
                            "read back the consolidated summaries",
                            store,
                            f"the slice of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) in "
                            f"{group} does not equal the data it was written from; its own summary stores were kept",
                        )
                    stems.setdefault(self._MODE_STEM[mode], {})[group] = sorted(own.data_vars)
                self._log_field(log, SUMMARY_CLEARING_FIELD).set({"state": "pending", "stems": {**held, **stems}})
                self._delete_cleared_stores(scen, [self._stem_path(scen, stem) for stem in stems])
                self._log_field(log, SUMMARY_CLEARING_FIELD).set({"state": "done", "stems": {**held, **stems}})

    def _stem_path(self, scen: TRITONSWMM_scenario, stem: str) -> Path | None:
        """The scenario's path of the per-scenario summary store named ``stem``."""
        for mode, mode_stem in self._MODE_STEM.items():
            if mode_stem == stem:
                return getattr(scen.scen_paths, self._MODE_CONFIG[mode][0])
        return None

    def _finish_pending_summary_clearing(
        self,
        scen: TRITONSWMM_scenario,
        log,
        model: str,
        record: dict,
        event_iloc: int,
        store: Path,
    ) -> None:
        """Finish a summary clearing recorded as pending, from the branch and never from the stores.

        A pending record means the slices were already read back equal, so whatever is left of the stores (a zarr
        directory with some chunk files removed still exists) is neither compared nor rewritten from: a comparison
        against a partly deleted store fails, and the failure would be answered by overwriting a verified slice with
        a truncated one. Each recorded group is confirmed to hold the event with every recorded variable, the rest of
        the stores is deleted, and the record is set to ``done``. A group missing the event or a variable refuses
        naming the scenario and the group, since the deleted store was then the only copy.
        """
        for groups in record["stems"].values():
            for group, names in groups.items():
                state = self._timeseries_group_state(store, group)
                missing = sorted(set(names) - set(state[0])) if state is not None else list(names)
                if state is None or event_iloc not in state[1] or missing:
                    raise ProcessingError(
                        "finish a recorded clearing of summary stores",
                        store,
                        f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) records its {model} "
                        f"summary stores as being cleared, but {group} does not hold its slice with every recorded "
                        f"variable (missing {missing}, event present: {state is not None and event_iloc in state[1]}); "
                        "nothing was deleted or marked done",
                    )
        self._delete_cleared_stores(scen, [self._stem_path(scen, stem) for stem in record["stems"]])
        self._log_field(log, SUMMARY_CLEARING_FIELD).set({"state": "done", "stems": record["stems"]})

    @staticmethod
    def _groups_holding_layout_30_arrays(store: Path) -> list[str]:
        """Each ``{family}/{kind}`` group of ``store`` that holds data arrays directly (the layout-30 shape), sorted."""
        import json

        found: list[str] = []
        for family in _tree_families():
            for kind in ("triton", "swmm_node", "swmm_link", "performance"):
                group = Path(store) / family / kind
                if not group.is_dir():
                    continue
                for child in group.iterdir():
                    doc = child / "zarr.json"
                    if not (child.is_dir() and doc.is_file()):
                        continue
                    try:
                        is_array = json.loads(doc.read_text()).get("node_type") == "array"
                    except (OSError, ValueError):
                        continue
                    if is_array:
                        found.append(f"{family}/{kind}")
                        break
        return sorted(found)

    @staticmethod
    def assert_summary_branch_layout(tree: "xr.DataTree", source: Path | str) -> None:
        """Raise ``ProcessingError`` when ``tree`` holds a summary at a layout-30 path, naming the layout version.

        Layout 30 stored each summary directly at ``{family}/{kind}``; layout 31 stores it at
        ``{family}/{kind}/summary``. A tree with a data-bearing ``{family}/{kind}`` node and no ``summary`` child
        was written by a toolkit older than layout 31 and must be migrated, not grafted.
        """
        from hhemt.version_migration.constants import LAYOUT_VERSION

        for family in _tree_families():
            if family not in tree.children:
                continue
            for kind, node in tree[family].children.items():
                if node.has_data and "summary" not in node.children:
                    raise ProcessingError(
                        "read a member's consolidated tree",
                        str(source),
                        f"{family}/{kind} holds a summary at its layout-30 path; layout {LAYOUT_VERSION} stores it "
                        f"at {family}/{kind}/summary. Migrate the tree (hhemt migrate) before grafting it.",
                    )

    def open_datatree(self) -> "xr.DataTree":
        """Open the consolidated hierarchical DataTree zarr lazily.

        The canonical signal that the DataTree is present and complete is
        `log.datatree_consolidation_complete`. File existence is a weaker
        signal (a corrupt-but-on-disk zarr would `.exists()` as True);
        the log marker is set only on successful write completion in
        `consolidate_to_datatree()`.
        """
        path = self._analysis.analysis_paths.analysis_datatree_zarr
        if path is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")
        # Render-phase readers may hold a long-lived in-memory log constructed
        # before a concurrent consolidate job set the flag. Reload from disk so
        # the gate reflects on-disk truth, not a possibly-stale in-memory value.
        # Mirrors the producer (consolidate_to_datatree's _refresh_log before .set) and
        # the per-member _refresh_log in sensitivity_analysis's build_sensitivity_datatree.
        # The lost-update WRITE race is already closed (compute-on-read
        # rollups landed); this closes the residual READ-staleness window.
        self._analysis._refresh_log()
        consolidated = (
            hasattr(self._analysis.log, "datatree_consolidation_complete")
            and self._analysis.log.datatree_consolidation_complete.get() is True
        )
        if not consolidated:
            raise ValueError(
                "DataTree zarr not present (log.datatree_consolidation_complete is "
                "False or unset). Run consolidate_to_datatree() first."
            )
        return _open_datatree_object_columns_unchunked(path)

    # ------------------------------------------------------------------------------------------------
    # Consolidated per-scenario time series: the `timeseries` branches of analysis_datatree.zarr
    # ------------------------------------------------------------------------------------------------

    def _event_removed_and_in_tree(self, store: Path, event_iloc: int, groups) -> bool:
        """True when the event's directory was removed (D24 (e)) and every named group already holds its slice.

        A removed event is treated exactly like an event already present in an append-only group: skipped, never
        rebuilt (D23 (b)). A removed event whose slice is NOT in a group is the data-loss state (the directory held
        the only other copy), so it refuses naming the event instead of skipping silently.
        """
        from hhemt.scenario_records import event_is_removed

        if not event_is_removed(self._analysis.analysis_paths.analysis_dir, self._event_slug(event_iloc)):
            return False
        for group in groups:
            state = self._timeseries_group_state(store, group)
            if state is None or event_iloc not in state[1]:
                raise ProcessingError(
                    "skip a removed scenario in the consolidation",
                    store,
                    f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) has its directory removed, "
                    f"but {group} does not hold its slice; the removed directory was the only other copy, so the "
                    "scenario cannot be rebuilt and nothing was written for it",
                )
        return True

    _COUPLED_SWMM_SERIES_MODES = frozenset({"tritonswmm_swmm_node_ts", "tritonswmm_swmm_link_ts"})

    def _coupled_swmm_report_step_s(self) -> float:
        """The report step of the coupled SWMM model: ``swmm_report_step_s``, else the TRITON reporting step."""
        cfg = self._analysis.cfg_analysis
        independent = getattr(cfg, "swmm_report_step_s", None)
        return float(independent if independent is not None else cfg.TRITON_reporting_timestep_s)

    def _timeseries_axis(self, step_s: float | None = None) -> tuple[dict[int, "pd.Timestamp"], float, np.ndarray]:
        """Each event's simulation start, the step, and the ``elapsed_s`` axis shared by every event.

        The axis runs from one step to the longest simulation duration among ALL events in ``df_sims``
        (each duration is the analysis's own event window, ``_resolve_event_window``, not the length of whatever
        series happens to be on disk), and it is fixed here, before the first append. An append whose
        non-append dimension differs from the store's raises, so every scenario is reindexed to this axis. The step
        is the TRITON reporting step unless ``step_s`` names another, which the coupled SWMM series take when
        ``swmm_report_step_s`` gives them their own time coordinate.
        """
        step = float(self._analysis.cfg_analysis.TRITON_reporting_timestep_s if step_s is None else step_s)
        starts: dict[int, pd.Timestamp] = {}
        longest_s = 0.0
        from hhemt.scenario_records import event_is_removed

        for event_iloc in self._analysis.df_sims.index:
            if event_is_removed(self._analysis.analysis_paths.analysis_dir, self._event_slug(int(event_iloc))):
                # A removed event has no directory to read its window from; the stored group's axis already spans it.
                longest_s = max(longest_s, self._stored_axis_extent_s())
                continue
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            start, end = scen._resolve_event_window()
            starts[int(event_iloc)] = pd.Timestamp(start)
            longest_s = max(longest_s, (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds())
        n_steps = int(round(longest_s / step))
        if n_steps < 1:
            raise ProcessingError(
                "consolidate timeseries",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"the longest event window ({longest_s} s) is shorter than one reporting step ({step} s)",
            )
        return starts, step, self._axis_values(step, n_steps)

    @staticmethod
    def _axis_values(step: float, n_steps: int) -> np.ndarray:
        """The ``elapsed_s`` values ``step`` seconds apart over ``n_steps`` steps, integer seconds for a whole step."""
        values = step * np.arange(1, n_steps + 1)
        return values.astype("int64") if float(step).is_integer() else values

    def _stored_axis_extent_s(self) -> float:
        """The longest ``elapsed_s`` stored in any ``timeseries`` group of the tree; refuses when there is none."""
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        for ts_mode, group in self._TIMESERIES_MODE_TO_TREE_PATH.items():
            # The observation groups sit on their own axis (the observation interval, with each event's end), and the
            # observation summary has none, so neither names the extent of the reporting-step axis.
            if ts_mode in self._OBSERVATION_MODES:
                continue
            if self._timeseries_group_state(store, group) is not None:
                stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
                return float(np.asarray(stored["elapsed_s"].values).max())
        raise ProcessingError(
            "fix the elapsed_s axis",
            store,
            "a scenario has its directory removed, but no timeseries group of the tree holds an axis to take its "
            "extent from",
        )

    @staticmethod
    def _timeseries_group_state(store: Path, group: str) -> tuple[list[str], list[int]] | None:
        """The group's data-variable names and its ``event_iloc`` values, or None when the group does not exist.

        Opened WITHOUT the consolidated index, because inside ``deferred_consolidation`` the store has none.
        """
        group_dir = Path(store) / group
        if not ((group_dir / "zarr.json").is_file() or (group_dir / ".zgroup").is_file()):
            return None
        TRITONSWMM_analysis_post_processing._settle_interrupted_widening(store, group)
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        return sorted(stored.data_vars), [int(v) for v in stored["event_iloc"].values]

    def _timeseries_slice(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        event_iloc: int,
        start: "pd.Timestamp",
        step: float,
        axis: np.ndarray,
    ) -> xr.Dataset:
        """One scenario's contribution to the consolidated store: time-variant variables and the flag, on ``elapsed_s``.

        The appended Dataset holds the per-scenario store's variables that carry ``date_time`` and, for the COUPLED
        node store, ``is_coupling_node``, and no other variable: the static report variables reach the analysis
        level through the summary tree, so a scenario written before a static variable existed does not differ from
        a later one. Every data variable gets ``event_iloc`` (``expand_dims``), the flag included, because a variable
        without it is silently overwritten by each append (a per-node 0 then 10 reads back as 10 for both events).
        A coupled node store lacking the flag (written by a toolkit older than the coupling outputs) gets it
        derived from the scenario's own ``coupling_nodes.txt``. The SWMM-only node store has no coupling and
        therefore no flag: nothing is kept for it beyond the time-variant variables and nothing is derived.
        """
        if ts_mode in self._OBSERVATION_SERIES_MODES:
            return self._observation_timeseries_slice(scen, ts_mode, event_iloc, start, step, axis)
        if ts_mode.endswith("_triton_ts"):
            return self._gridded_timeseries_slice(scen, ts_mode, event_iloc, start, step, axis)
        if ts_mode.endswith("_performance_ts"):
            return self._performance_timeseries_slice(scen, ts_mode, event_iloc, start, step, axis)
        path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        is_node = ts_mode.endswith("_node_ts")
        is_system = ts_mode.endswith("_system_ts")
        coupled = ts_mode.startswith("tritonswmm")
        open_kwargs = {"chunks": "auto", "engine": self._open_engine(), "decode_timedelta": False}
        if open_kwargs["engine"] == "zarr":
            open_kwargs["consolidated"] = zarr_store_has_index(path)
        full = xr.open_dataset(path, **open_kwargs)
        keep = [v for v in full.data_vars if "date_time" in full[v].dims]
        if is_node and coupled and "is_coupling_node" in full.data_vars:
            keep.append("is_coupling_node")
        ds = full[keep].load()
        slug = self._event_slug(event_iloc)
        if is_node and coupled and "is_coupling_node" not in ds.data_vars:
            from hhemt.scenario import coupling_nodes_file_for

            nodes_file = coupling_nodes_file_for(scen.scen_paths.swmm_hydraulics_inp)
            if not nodes_file.is_file():
                raise ProcessingError(
                    "derive is_coupling_node for the consolidated time series",
                    nodes_file,
                    f"scenario {slug} (event_iloc {event_iloc}) has no coupling-node list to derive the flag from",
                )
            listed = {ln.strip() for ln in nodes_file.read_text().splitlines() if ln.strip()}
            flag = np.array([str(n) in listed for n in ds["node_id"].values], dtype="int8")
            ds["is_coupling_node"] = ("node_id", flag)
        seconds = (pd.to_datetime(ds["date_time"].values) - start).total_seconds().to_numpy()
        index = np.rint(seconds / step).astype("int64")
        if not np.allclose(seconds, index * step, atol=1e-6) or index.min() < 1 or index.max() > len(axis):
            raise ProcessingError(
                "place a scenario on the shared elapsed_s axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has report times that are not whole multiples of the "
                f"{step} s reporting step after its start {start}, or that run past the longest event "
                f"({len(axis)} steps); first/last elapsed seconds {seconds.min()}/{seconds.max()}",
            )
        ds = ds.assign_coords(elapsed_s=("date_time", axis[index - 1])).swap_dims(date_time="elapsed_s")
        ds = ds.drop_vars("date_time").reindex(elapsed_s=axis)
        cf_family = "tritonswmm_swmm" if coupled else "swmm_only"
        if is_system:
            apply_cf_attributes(ds, "swmm_only_system")
        else:
            apply_cf_attributes(ds, f"{cf_family}_node" if is_node else f"{cf_family}_link")
        ds = ds.expand_dims(event_iloc=[int(event_iloc)])
        return ds.assign_coords(
            event_id=("event_iloc", [slug]),
            event_start_datetime=("event_iloc", np.array([start.to_datetime64()], dtype="datetime64[ns]")),
        )

    @staticmethod
    def _gridded_axis(axis: np.ndarray) -> np.ndarray:
        """The ``elapsed_s`` axis of the gridded group: the shared axis with the instant 0 put in front.

        Rather than ``axis`` itself, because TRITON may print its initial state at ``timestep`` 0 and may not (open
        item O14, which the first real run closes): an axis that starts at one step would refuse a store that
        starts at 0, and an axis fixed from the first store written would refuse the next one if the two differ. The
        0 row is NaN for a store that has no initial state, which is a missing value and not a made-up one.
        """
        return np.concatenate([np.zeros(1, dtype=axis.dtype), axis])

    @staticmethod
    def _is_gridded_mode(ts_mode: str) -> bool:
        """Whether ``ts_mode`` is a gridded TRITON series mode, whose slice is written by ``_write_gridded_event``."""
        return ts_mode.endswith("_triton_ts")

    def _gridded_source_steps(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        event_iloc: int,
        step: float,
        axis: np.ndarray,
    ) -> tuple[xr.Dataset, np.ndarray]:
        """The scenario's gridded source variables, unpadded, and where each source step sits on the group's axis.

        Returns ``(source, index)``: ``source`` holds every variable carrying ``timestep``, lazy and chunked as the
        scenario's own store is, on the scenario's own ``timestep`` axis, and ``index[i]`` is the position of source
        step ``i`` on the gridded ``elapsed_s`` axis (``_gridded_axis``). Refuses, naming the scenario, a store whose
        times are not whole multiples of the reporting step, that runs past the axis, or that has two steps on one
        position.
        """
        path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        open_kwargs = {"chunks": {}, "engine": self._open_engine(), "decode_timedelta": False}
        if open_kwargs["engine"] == "zarr":
            open_kwargs["consolidated"] = zarr_store_has_index(path)
        full = xr.open_dataset(path, **open_kwargs)
        ds = full[[v for v in full.data_vars if "timestep" in full[v].dims]]
        slug = self._event_slug(event_iloc)
        grid_length = len(self._gridded_axis(axis))
        seconds = np.asarray(ds["timestep"].values, dtype="float64") * 60.0
        index = np.rint(seconds / step).astype("int64")
        if not np.allclose(seconds, index * step, atol=1e-6) or index.min() < 0 or index.max() > grid_length - 1:
            raise ProcessingError(
                "place a scenario's gridded series on the shared elapsed_s axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has timestep times that are not whole multiples of the "
                f"{step} s reporting step, or that run past the longest event ({grid_length - 1} steps after "
                f"the initial instant); first/last elapsed seconds {seconds.min()}/{seconds.max()}",
            )
        if len(np.unique(index)) != len(index):
            raise ProcessingError(
                "place a scenario's gridded series on the shared elapsed_s axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has two timesteps on one {step} s reporting step",
            )
        return ds, index

    def _gridded_timeseries_slice(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        event_iloc: int,
        start: "pd.Timestamp",
        step: float,
        axis: np.ndarray,
    ) -> xr.Dataset:
        """One scenario's gridded contribution to its family's ``triton/timeseries`` group, LAZY and chunked by block.

        The coupled model writes ``tritonswmm/surface/timeseries`` and the TRITON-only model writes
        ``triton_only/surface/timeseries``; the two stores have the same shape and take the same path here.

        Every variable carrying ``timestep`` is kept (the keep-list prune has already left the store holding only
        the selected ones), ``timestep`` in minutes becomes integer ``elapsed_s`` seconds at the TRITON reporting
        step, and the event is NaN-padded to the group's axis. The Dataset is never loaded and is NEVER evaluated: it
        serves ``_write_gridded_event`` as the ``compute=False`` extension of the group (its coordinates are stored,
        its data blocks are not) and as the variable set of the slice, and the data is decoded from
        ``_gridded_source_steps``. Its chunks are ``(event_iloc 1, elapsed_s k, every spatial dim whole)`` with ``k``
        sized so one chunk is about ``_TIMESERIES_BLOCK_BYTES``, which is the chunk shape the group is created with.
        The source encodings are dropped: a source chunk shape that differs from ``k`` would make ``to_zarr`` raise
        on a chunk overlap, and an append may not restate the encoding of a variable the group already holds.
        """
        ds, index = self._gridded_source_steps(scen, ts_mode, event_iloc, step, axis)
        slug = self._event_slug(event_iloc)
        grid_axis = self._gridded_axis(axis)
        bytes_per_step = max(
            da.dtype.itemsize * int(np.prod([n for d, n in da.sizes.items() if d != "timestep"]))
            for da in ds.data_vars.values()
        )
        block = int(max(1, min(len(grid_axis), round(self._TIMESERIES_BLOCK_BYTES / bytes_per_step))))
        ds = ds.assign_coords(elapsed_s=("timestep", grid_axis[index])).swap_dims(timestep="elapsed_s")
        ds = ds.drop_vars("timestep").reindex(elapsed_s=grid_axis)
        ds = ds.chunk({d: (block if d == "elapsed_s" else -1) for d in ds.dims})
        for variable in ds.variables.values():
            variable.encoding = {}
        ds = ds.expand_dims(event_iloc=[int(event_iloc)])
        return ds.assign_coords(
            event_id=("event_iloc", [slug]),
            event_start_datetime=("event_iloc", np.array([start.to_datetime64()], dtype="datetime64[ns]")),
        )

    @staticmethod
    def _all_missing(a: np.ndarray) -> bool:
        """Whether every value of ``a`` is a missing value (NaN or NaT); False for a type that cannot be missing."""
        if a.dtype.kind in "fc":
            return bool(np.isnan(a).all())
        if a.dtype.kind in "mM":
            return bool(np.isnat(a).all())
        return False

    @staticmethod
    def _decode_gridded_span(source: xr.DataArray, steps: np.ndarray, out: np.ndarray, scheduler: str | None) -> None:
        """Decode the source steps ``steps`` (ascending positions along ``timestep``) of one variable into ``out``.

        ``out`` has shape ``(len(steps), *spatial)`` and is filled in place, so the decoded span exists once, as the
        buffer the caller writes from and compares against. Every source step the writer decodes goes through here.
        """
        import dask.array as dsa

        contiguous = steps.size == int(steps[-1]) - int(steps[0]) + 1
        picked = source.isel(timestep=slice(int(steps[0]), int(steps[-1]) + 1) if contiguous else steps).data
        if isinstance(picked, dsa.Array):
            dsa.store(picked, out, lock=False, **({} if scheduler is None else {"scheduler": scheduler}))
        else:
            out[...] = picked

    def _extend_gridded_group(self, store: Path, group: str, action: str, padded: xr.Dataset) -> None:
        """Create the group, or add one ``event_iloc`` to its arrays, without writing the event's data blocks.

        ``padded`` is appended with ``compute=False``: the arrays are created or extended and the in-memory coordinates
        are stored, and the returned delayed write of the data is discarded. A data variable that is held in memory (a
        small NaN pad for a variable the event lacks) is made lazy first, because a held array is written at once.
        """
        layout = self._series_group_layout(store, group)
        extension = padded
        if layout is not None:
            lazy = {
                name: padded[name].chunk(dict(zip(dims, chunks, strict=True)))
                for name, (dims, _dtype, chunks) in layout[0].items()
                if name in padded.data_vars and padded[name].chunks is None and chunks
            }
            extension = padded.assign(lazy)
        kwargs = {"append_dim": "event_iloc"} if action == "append" else {}
        with deferred_consolidation(store, require_outer=True):
            append_zarr(extension, store, group=group, consolidate=False, mode="a", compute=False, **kwargs)

    @staticmethod
    def _write_event_region(ds: xr.Dataset, store: Path, group: str, region: dict, write_through: bool) -> None:
        """Write ``ds`` into ``region`` of ``group``: by ``write_region`` for an event job of an allocated store.

        ``write_through`` means the store carries no index and no ``deferred_consolidation`` block is open, so the
        write touches no metadata document; otherwise it is ``append_zarr``, whose block nests in the caller's.
        """
        if write_through:
            write_region(ds, store, group=group, region=region)
        else:
            with deferred_consolidation(store, require_outer=True):
                append_zarr(ds, store, group=group, consolidate=False, mode="r+", region=region)

    def _write_gridded_event(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        group: str,
        event_iloc: int,
        start: "pd.Timestamp",
        step: float,
        axis: np.ndarray,
        action: str,
        padded: xr.Dataset,
        write_through: bool = False,
    ) -> bool:
        """Write one event's gridded slice into ``group`` from one decode of its source, and read it back; or check it.

        ``action`` is the plan's: ``"create"`` (the group does not exist) and ``"append"`` (the group gains the event)
        first extend the group with ``padded`` and then write only the DATA-BEARING blocks, those from the one
        holding the event's first step to the one holding its last, and read back those; every other block is never
        written and reads as the fill value NaN. ``"rewrite"`` (the event's index is already in the group) writes the
        data-bearing blocks from the source and every other block of every gridded variable the group holds as NaN,
        which removes a stale chunk there (empty chunks are not written), and reads back the whole ``elapsed_s`` axis.
        ``"check"`` writes nothing: it decodes, reads back the whole axis and compares, for a present event.
        Returns whether the read-back equals what the source decodes to.

        A variable is handled in spans: the largest whole number of blocks whose bytes stay at or under
        ``_TIMESERIES_VERIFY_SPAN_BYTES``. The span's source steps are decoded once into one buffer laid out on the
        group's blocks, the buffer is written into the event's region, and each block of the region is read back and
        compared with the buffer through ``_arrays_equal``. The variables of the event run in a thread pool of
        ``min(variables, len(os.sched_getaffinity(0)))`` workers, one variable per task, so the peak is about one
        span per worker plus one read-back block. The caller holds the store inside ``deferred_consolidation``, or,
        with ``write_through`` set (an event job writing into a store the allocation created), holds no block and the
        store carries no index: the region writes then go through ``write_region``, which touches no metadata document.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        source, index = self._gridded_source_steps(scen, ts_mode, event_iloc, step, axis)
        if action in ("append", "create"):
            self._extend_gridded_group(store, group, action, padded)
        layout = self._series_group_layout(store, group)[0]
        position = self._timeseries_group_state(store, group)[1].index(event_iloc)
        carried = {str(v) for v in source.data_vars}
        if action == "check":
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            if carried - set(layout) or str(stored["event_id"].values[position]) != self._event_slug(event_iloc):
                return False
        elif action == "rewrite":
            labels = xr.Dataset(
                coords={k: padded.coords[k].variable for k in padded.coords if "event_iloc" in padded.coords[k].dims}
            )
            self._write_event_region(labels, store, group, {"event_iloc": slice(position, position + 1)}, write_through)
        names = sorted(layout) if action in ("check", "rewrite") else sorted(carried & set(layout))
        axis_length = len(self._gridded_axis(axis))
        workers = max(1, min(len(names), len(os.sched_getaffinity(0))))
        scheduler = "synchronous" if workers > 1 else None

        def one_variable(name: str) -> bool:
            return self._gridded_variable_pass(
                store,
                group,
                name,
                position,
                source[name] if name in carried else None,
                index,
                axis_length,
                action,
                scheduler,
                write_through,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return all(list(pool.map(one_variable, names)))

    def _gridded_variable_pass(
        self,
        store: Path,
        group: str,
        name: str,
        position: int,
        source: xr.DataArray | None,
        index: np.ndarray,
        axis_length: int,
        action: str,
        scheduler: str | None,
        write_through: bool = False,
    ) -> bool:
        """One variable of one event, span by span: decode, write unless ``action`` is ``"check"``, read back, compare.

        ``source`` is the variable of the scenario's own store, None for a variable the event lacks (only written, as
        NaN, by ``"rewrite"``, and only compared against NaN by ``"check"``). The blocks are those of the stored
        array's own chunk shape along ``elapsed_s``, so a group written by an earlier toolkit with another chunk
        length is written and read on its own blocks.
        """
        cls = TRITONSWMM_analysis_post_processing
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)[name]
        n_axis = stored.sizes["elapsed_s"]
        if n_axis != axis_length:
            if action == "check":
                return False
            raise ProcessingError(
                "write the gridded series of an event",
                store,
                f"{group}/{name} has {n_axis} elapsed_s steps and the event's axis has {axis_length}; nothing was "
                "written for the variable",
            )
        spatial = stored.dims[2:]
        tail = tuple(stored.sizes[d] for d in spatial)
        chunks = stored.encoding.get("chunks")
        block = int(chunks[1]) if chunks else n_axis
        span = max(1, cls._TIMESERIES_VERIFY_SPAN_BYTES // max(1, stored.dtype.itemsize * block * int(np.prod(tail))))
        n_blocks = -(-n_axis // block)
        if source is None:
            runs = [(0, n_blocks, False)]
        else:
            source = source.transpose("timestep", *spatial)
            first, last = int(index.min()) // block, int(index.max()) // block
            runs = [(first, last + 1, True)]
            if action != "append":
                runs = [(0, first, False), *runs, (last + 1, n_blocks, False)]
        for run_start, run_stop, carries_data in runs:
            for span_start in range(run_start, run_stop, span):
                a, b = span_start * block, min(min(span_start + span, run_stop) * block, n_axis)
                shape = (1, b - a, *tail)
                if carries_data:
                    buffer = np.full(shape, np.nan, dtype=stored.dtype)
                    steps = np.flatnonzero((index >= a) & (index < b))
                    if steps.size:
                        positions = index[steps] - a
                        if bool((np.diff(positions) == 1).all()):
                            view = buffer[0, int(positions[0]) : int(positions[0]) + steps.size]
                            cls._decode_gridded_span(source, steps, view, scheduler)
                        else:
                            scratch = np.empty((steps.size, *tail), dtype=stored.dtype)
                            cls._decode_gridded_span(source, steps, scratch, scheduler)
                            buffer[0, positions] = scratch
                    written = buffer
                else:
                    import dask.array as dsa

                    buffer = None
                    written = dsa.full(shape, np.nan, dtype=stored.dtype, chunks=(1, block, *tail))
                if action != "check":
                    self._write_event_region(
                        xr.Dataset({name: (stored.dims, written)}),
                        store,
                        group,
                        {"event_iloc": slice(position, position + 1), "elapsed_s": slice(a, b)},
                        write_through,
                    )
                for x in range(a, b, block):
                    y = min(x + block, b)
                    got = np.asarray(
                        stored.isel(event_iloc=slice(position, position + 1), elapsed_s=slice(x, y)).values
                    )
                    equal = cls._arrays_equal(got, buffer[:, x - a : y - a]) if carries_data else cls._all_missing(got)
                    if not equal:
                        return False
        return True

    def _observation_crate_datasets(self) -> list[xr.Dataset]:
        """A stamped stand-in carrying the observation variable names, for the RO-Crate's emitted-variable set.

        The observation groups are appended to the store after the in-memory tree is assembled, so the crate, which
        advertises only the variables of that tree, would otherwise never name them. Empty unless the system config
        sets ``observation_points``, which is when the groups are written.
        """
        if not self._observation_points_set():
            return []
        names = (
            "point_flood_depth",
            "point_unit_discharge_x",
            "point_unit_discharge_y",
            "max_point_flood_depth",
            "time_of_max_point_flood_depth",
        )
        ds = xr.Dataset({name: ("obs_point", np.zeros(1)) for name in names})
        return [apply_cf_attributes(ds, "observation_timeseries")]

    def _observation_interval_s(self) -> float:
        """Seconds between TRITON's observation writes: the configured interval, else the reporting step."""
        cfg = self._analysis.cfg_analysis
        return float(cfg.TRITON_observation_interval_s or cfg.TRITON_reporting_timestep_s)

    def _observation_axis(self, store: Path, group: str) -> np.ndarray:
        """The ``elapsed_s`` axis of the observation series group, fixed before its first append.

        The union of the instant 0, every multiple of the observation interval up to the longest event window, each
        event's own end (TRITON's last write is at the simulation's end, not at a period) and every label a scenario's
        own series store carries (``observation_axis_values``). A scenario that was never interrupted carries only the
        first three kinds, so its labels are the shared grid exactly; a resumed scenario adds its restart time and the
        times that follow it. An append whose non-append dimension differs from the store's raises, so a group that
        already exists keeps the axis it was created with, and an event that does not fit it is refused by name where
        its slice is placed.
        """
        if self._timeseries_group_state(store, group) is not None:
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            return np.asarray(stored["elapsed_s"].values)
        from hhemt.process_simulation import OBSERVATION_TIME_DIM
        from hhemt.scenario_records import event_is_removed

        interval = self._observation_interval_s()
        durations, label_sets = [], []
        for event_iloc in self._analysis.df_sims.index:
            if event_is_removed(self._analysis.analysis_paths.analysis_dir, self._event_slug(int(event_iloc))):
                continue
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            start, end = scen._resolve_event_window()
            durations.append((pd.Timestamp(end) - pd.Timestamp(start)).total_seconds())
            path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[self._observation_mode_of_group(group)])
            if path is not None and Path(path).exists():
                open_kwargs = {"engine": self._open_engine(), "decode_timedelta": False}
                if open_kwargs["engine"] == "zarr":
                    open_kwargs["consolidated"] = zarr_store_has_index(path)
                with xr.open_dataset(path, **open_kwargs) as full:
                    if OBSERVATION_TIME_DIM in full.coords:
                        label_sets.append(np.asarray(full[OBSERVATION_TIME_DIM].values, dtype="float64"))
        if not durations:
            raise ProcessingError(
                "fix the observation elapsed_s axis",
                store,
                "no scenario of the analysis has a directory to read its window from",
            )
        return observation_axis_values(interval, durations, label_sets)

    def _observation_mode_of_group(self, group: str) -> str:
        """The observation series mode whose tree path is ``group``."""
        return next(m for m in self._OBSERVATION_SERIES_MODES if self._TIMESERIES_MODE_TO_TREE_PATH[m] == group)

    def _observation_timeseries_slice(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        event_iloc: int,
        start: "pd.Timestamp",
        interval: float,
        axis: np.ndarray,
    ) -> xr.Dataset:
        """One scenario's observation series on the group's ``elapsed_s`` axis, NaN where the event wrote no row.

        Reads the three ``point_*`` variables the processing step wrote into the scenario's gridded store. Each
        row's nominal time (``point_elapsed_s``) must be on the axis; one that is not (an event longer than the
        axis the group was created with) is refused naming the event, before anything is written.
        """
        from hhemt.process_simulation import OBSERVATION_SERIES_FILES, OBSERVATION_TIME_DIM

        path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        open_kwargs = {"chunks": {}, "engine": self._open_engine(), "decode_timedelta": False}
        if open_kwargs["engine"] == "zarr":
            open_kwargs["consolidated"] = zarr_store_has_index(path)
        full = xr.open_dataset(path, **open_kwargs)
        slug = self._event_slug(event_iloc)
        names = list(OBSERVATION_SERIES_FILES)
        missing = [n for n in names if n not in full.data_vars]
        if missing:
            raise ProcessingError(
                "consolidate the observation series",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has no {missing} in its gridded store; the observation "
                "series are written when the scenario is processed with observation_points set in the system config",
            )
        ds = full[names].load()
        seconds = np.asarray(ds[OBSERVATION_TIME_DIM].values, dtype="float64")
        position = np.searchsorted(axis, seconds)
        fits = position < len(axis)
        fits[fits] = np.isclose(np.asarray(axis, dtype="float64")[position[fits]], seconds[fits], rtol=0, atol=1e-6)
        if not fits.all():
            raise ProcessingError(
                "place a scenario's observation series on the shared elapsed_s axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has observation row time(s) {seconds[~fits].tolist()} s "
                f"that are not on the group's axis (interval {interval} s, last instant {axis[-1]} s); the group was "
                "created with a shorter event window or without this scenario's resume labels",
            )
        ds = ds.assign_coords(elapsed_s=(OBSERVATION_TIME_DIM, axis[position]))
        ds = ds.swap_dims({OBSERVATION_TIME_DIM: "elapsed_s"})
        ds = ds.drop_vars(OBSERVATION_TIME_DIM).reindex(elapsed_s=axis)
        for variable in ds.variables.values():
            variable.encoding = {}
        apply_cf_attributes(ds, "observation_timeseries")
        ds = ds.expand_dims(event_iloc=[int(event_iloc)])
        return ds.assign_coords(
            event_id=("event_iloc", [slug]),
            event_start_datetime=("event_iloc", np.array([start.to_datetime64()], dtype="datetime64[ns]")),
        )

    @staticmethod
    def _observation_summary_group(group: str) -> str:
        """The ``summary`` group cut beside an observation ``timeseries`` group."""
        return group.rsplit("/", 1)[0] + "/summary"

    def _observation_summary_from_slice(self, series: xr.Dataset) -> xr.Dataset:
        """The per-point summary of one event's series slice: the maximum depth and the time at which it occurred.

        Computed from the slice already in memory, so the summary is written in the same pass as its series. A point
        whose depth is NaN at every row has NaN for both; a tie in depth takes the earliest row; the time is the row's
        nominal time in seconds since the simulation start.
        """
        depth = series["point_flood_depth"].isel(event_iloc=0)
        values = np.asarray(depth.values, dtype="float64")
        times = np.asarray(depth["elapsed_s"].values, dtype="float64")
        observed = ~np.isnan(values).all(axis=0)
        row = np.where(np.isnan(values), -np.inf, values).argmax(axis=0)
        point = np.arange(values.shape[1])
        peak = np.where(observed, values[row, point], np.nan)
        when = np.where(observed, times[row], np.nan)
        keep = {"event_iloc", "obs_point"}
        coords = {c: series.coords[c] for c in series.coords if set(series.coords[c].dims) <= keep}
        ds = xr.Dataset(
            {
                "max_point_flood_depth": (("event_iloc", "obs_point"), peak[None, :]),
                "time_of_max_point_flood_depth": (("event_iloc", "obs_point"), when[None, :]),
            },
            coords=coords,
        )
        return apply_cf_attributes(ds, "observation_summary")

    def _write_observation_summary(self, store: Path, group: str, series: xr.Dataset, event_iloc: int) -> list[str]:
        """Write the event's summary beside its series group, read it back, and return the variables it holds.

        Follows the series path: a new group is created, an event not yet in it is appended along ``event_iloc``,
        and an event already in it is rewritten in place unless the stored slice already equals the computed one.
        """
        summary_group = self._observation_summary_group(group)
        summary = self._observation_summary_from_slice(series)
        self._refuse_unknown_variables(summary, summary_group)
        state = self._timeseries_group_state(store, summary_group)
        ds = self._widen_event_strings(self._join_series_outer(store, summary_group, summary), summary_group)
        if state is not None:
            ds = self._fit_strings(store, summary_group, ds)
        present = state is not None and event_iloc in state[1]
        if not (present and self._stored_slice_equals(store, summary_group, ds, event_iloc)):
            if state is not None:
                self._ensure_series_variables(store, summary_group, ds)
            # The caller's block already holds this store open, and a block opened on a held store leaves the one
            # index rebuild to the outer block; stating the block here keeps each `consolidate=False` write
            # inside its own, which is what the write discipline checks.
            with deferred_consolidation(store):
                if present:
                    at = state[1].index(event_iloc)
                    append_zarr(
                        ds.drop_vars([c for c in ds.coords if "event_iloc" not in ds[c].dims]),
                        store,
                        group=summary_group,
                        consolidate=False,
                        mode="r+",
                        region={"event_iloc": slice(at, at + 1)},
                    )
                elif state is not None:
                    append_zarr(ds, store, group=summary_group, consolidate=False, mode="a", append_dim="event_iloc")
                else:
                    append_zarr(ds, store, group=summary_group, consolidate=False, mode="a")
            if not self._stored_slice_equals(store, summary_group, ds, event_iloc):
                raise ProcessingError(
                    "read back the consolidated observation summary",
                    store,
                    f"the summary of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) in "
                    f"{summary_group} does not equal the data it was written from; its own store was kept",
                )
        return sorted(ds.data_vars)

    def _rank_axis(self) -> np.ndarray:
        """The ``Rank`` axis of the performance groups: ``0`` up to the largest rank count the compute config admits.

        Fixed before the first append, because an append whose non-append dimension differs from the store's raises.
        A GPU run starts one rank per GPU (the launcher passes ``--ntasks={n_gpus}``) and every other run mode starts
        ``n_mpi_procs`` ranks, so those are the two counts the configuration can admit.
        """
        cfg = self._analysis.cfg_analysis
        count = cfg.n_gpus if cfg.run_mode == "gpu" else cfg.n_mpi_procs
        return np.arange(max(1, int(count or 1)), dtype="int64")

    def _performance_timeseries_slice(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        event_iloc: int,
        start: "pd.Timestamp",
        step: float,
        axis: np.ndarray,
    ) -> xr.Dataset:
        """One scenario's per-rank performance series on the shared ``elapsed_s`` axis and the fixed ``Rank`` axis.

        Lazy, like the gridded slice, and for the same reason: the Dataset is not loaded here, so a long run on many
        ranks is read when it is written and when it is read back, a block at a time.

        The per-scenario store holds one ``(timestep, Rank)`` variable per timer column, ``timestep`` in minutes at
        the TRITON reporting step. ``timestep`` times 60 becomes integer ``elapsed_s`` seconds on the axis every
        other series group shares, and ``Rank`` is padded with NaN up to the group's fixed axis, so events of
        different length and rank count stack. An event that wrote more ranks than the axis holds is refused naming
        it, before anything is written: its slice would otherwise be cut off silently or make the append raise.
        Only the variables carrying both dimensions are kept, and the per-event stamps and the column-set record
        stay on the per-scenario store and the ``summary`` group, which is where the readers of them look.
        """
        path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        open_kwargs = {"chunks": "auto", "engine": self._open_engine(), "decode_timedelta": False}
        if open_kwargs["engine"] == "zarr":
            open_kwargs["consolidated"] = zarr_store_has_index(path)
        full = xr.open_dataset(path, **open_kwargs)
        slug = self._event_slug(event_iloc)
        keep = [v for v in full.data_vars if {"timestep", "Rank"} <= set(full[v].dims)]
        if not keep:
            raise ProcessingError(
                "consolidate the performance series",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has no variable carrying both timestep and Rank",
            )
        ds = full[keep]
        if "event_iloc" in ds.dims:
            ds = ds.isel(event_iloc=0, drop=True)
        ds = ds.reset_coords(drop=True)
        seconds = np.asarray(ds["timestep"].values, dtype="float64") * 60.0
        index = np.rint(seconds / step).astype("int64")
        if not np.allclose(seconds, index * step, atol=1e-6) or index.min() < 1 or index.max() > len(axis):
            raise ProcessingError(
                "place a scenario's performance series on the shared elapsed_s axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) has checkpoint times that are not whole multiples of the "
                f"{step} s reporting step, or that run past the longest event ({len(axis)} steps); first/last "
                f"elapsed seconds {seconds.min()}/{seconds.max()}",
            )
        ranks = self._rank_axis()
        written = np.asarray(ds["Rank"].values)
        if written.min() < 0 or written.max() >= len(ranks):
            cfg = self._analysis.cfg_analysis
            raise ProcessingError(
                "place a scenario's performance series on the fixed Rank axis",
                path,
                f"scenario {slug} (event_iloc {event_iloc}) wrote {written.size} rank(s), highest Rank "
                f"{int(written.max())}, and the group's Rank axis holds {len(ranks)}: the largest rank count the "
                f"compute configuration admits (run_mode {cfg.run_mode}, n_mpi_procs {cfg.n_mpi_procs}, n_gpus "
                f"{cfg.n_gpus}). Nothing was written for it.",
            )
        ds = ds.assign_coords(elapsed_s=("timestep", axis[index - 1])).swap_dims(timestep="elapsed_s")
        ds = ds.drop_vars("timestep").reindex(elapsed_s=axis, Rank=ranks).chunk({"elapsed_s": -1, "Rank": -1})
        ds.attrs = {}
        stamp_mode = (
            "tritonswmm"
            if ts_mode.startswith("tritonswmm")
            else _triton_family.family_for(self._mode_model(ts_mode)).mode
        )
        apply_cf_attributes(ds, f"{stamp_mode}_performance_tseries")
        ds = ds.expand_dims(event_iloc=[int(event_iloc)]).chunk({"event_iloc": 1})
        return ds.assign_coords(
            event_id=("event_iloc", [slug]),
            event_start_datetime=("event_iloc", np.array([start.to_datetime64()], dtype="datetime64[ns]")),
        )

    def _event_slug(self, event_iloc: int) -> str:
        from hhemt.scenario import compute_event_id_slug

        return compute_event_id_slug(self._analysis._retrieve_weather_indexer_using_integer_index(event_iloc))

    @staticmethod
    def _stored_slice_equals(store: Path, group: str, expected: xr.Dataset, event_iloc: int) -> bool:
        """Read the event's slice back from the store and compare it NaN-aware with ``expected``, every data variable.

        Used by the SWMM, performance and observation modes, whose slice is already in memory; a gridded mode is
        written and read back by ``_write_gridded_event``. The comparison is of VALUES read from disk, BLOCK BY BLOCK
        along ``elapsed_s`` (blocks of about ``_TIMESERIES_BLOCK_BYTES``), so no array larger than one block is ever
        realized with ``.values``. A LAZY expected side is evaluated once per SPAN of blocks
        (``_TIMESERIES_VERIFY_SPAN_BYTES``) and held persisted while its blocks are compared, rather than recomputed
        for each block. Shape metadata and chunk presence do not qualify: an append persists the new shape before its
        chunks, and chunk presence is inexact where empty chunks are not written.
        """
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        positions = [int(v) for v in stored["event_iloc"].values]
        if event_iloc not in positions:
            return False
        read = stored.isel(event_iloc=[positions.index(event_iloc)])
        # A coordinate that a gridded group stores without the coordinates attribute reads back as a data variable.
        if (set(expected.data_vars) - set(read.data_vars)) or (
            set(read.data_vars) - set(expected.data_vars) - set(expected.coords)
        ):
            return False
        # The event's identifier is part of the slice: the same event_iloc stored under another id is not this slice,
        # and equal data under a stale id would otherwise be read as verified and never corrected.
        if "event_id" in expected.coords and "event_id" in read.coords:
            if [str(v) for v in read["event_id"].values] != [str(v) for v in expected["event_id"].values]:
                return False
        cls = TRITONSWMM_analysis_post_processing
        for name in expected.data_vars:
            want = expected[name]
            got = read[name]
            if got.dims != want.dims:
                want = want.transpose(*got.dims)
            if got.shape != want.shape:
                return False
            if "elapsed_s" in got.dims:
                n = got.sizes["elapsed_s"]
                per_step = got.dtype.itemsize * max(1, got.size // max(1, n))
                width = max(1, cls._TIMESERIES_BLOCK_BYTES // per_step)
                span = max(width, cls._TIMESERIES_VERIFY_SPAN_BYTES // per_step)
                spans = [slice(i, min(i + span, n)) for i in range(0, n, span)]
            else:
                width, spans = 0, [None]
            for piece in spans:
                if piece is None:
                    got_piece, want_piece, length = got, want, 0
                else:
                    got_piece, want_piece = got.isel(elapsed_s=piece), want.isel(elapsed_s=piece)
                    length = want_piece.sizes["elapsed_s"]
                    if want_piece.chunks is not None:
                        # Evaluated once for the whole span: each block's slice of it is then a lookup, where the
                        # lazy graph would re-read the scenario's own store for every block.
                        want_piece = want_piece.copy(data=want_piece.data.persist())
                    # The stored side is read once per span too, as dask chunks of its own stored shape: a master
                    # written by an earlier toolkit stores a gridded group as (1, 61, 107, 219), so reading it two
                    # steps at a time decompresses a whole 61-step chunk per block.
                    stored_chunks = got.encoding.get("chunks")
                    if stored_chunks and len(stored_chunks) == got.ndim:
                        got_piece = got_piece.chunk(dict(zip(got.dims, stored_chunks, strict=True)))
                        got_piece = got_piece.copy(data=got_piece.data.persist())
                blocks = (
                    [{}]
                    if piece is None
                    else [{"elapsed_s": slice(i, min(i + width, length))} for i in range(0, length, width)]
                )
                for block in blocks:
                    a, b = np.asarray(got_piece.isel(block).values), np.asarray(want_piece.isel(block).values)
                    if not cls._arrays_equal(a, b):
                        return False
        return True

    #: Coordinates a series group stores beside its data variables, which are labels of a slice and never a variable
    #: the keep-list selects. Read from the stored group by name, because a coordinate stored without the
    #: ``coordinates`` attribute reads back as a data variable.
    _SERIES_LABELS = frozenset(
        {"event_iloc", "event_id", "event_start_datetime", "elapsed_s", "Rank", VARIABLE_SET_COORD}
    )

    def _series_group_layout(self, store: Path, group: str):
        """The data variables of a stored ``timeseries`` group and whether it carries the variable-set record.

        Returns ``(variables, has_record)``, ``variables`` mapping each name to ``(dims, dtype, zarr chunk shape)``,
        or None when the group does not exist. Opened without the consolidated index, because inside
        ``deferred_consolidation`` the store has none.
        """
        if self._timeseries_group_state(store, group) is None:
            return None
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        labels = self._SERIES_LABELS | set(stored.coords)
        variables = {
            str(name): (da.dims, da.dtype, da.encoding.get("chunks"))
            for name, da in stored.data_vars.items()
            if name not in labels
        }
        return variables, VARIABLE_SET_COORD in stored.variables

    def _nan_array(self, shape: tuple[int, ...], dtype, chunks=None):
        """An array of ``shape`` holding only missing values: NaN, or NaT for a time type.

        A numeric type other than float is held as float64, since only a float can be missing. An array over
        ``_TIMESERIES_BLOCK_BYTES`` is a lazy dask array chunked as ``chunks`` (a chunk length per dimension, or
        dask's own choice when None), so a gridded series that is NaN over every earlier event is written without
        being held in memory.
        """
        kind = np.dtype(dtype).kind
        if kind in "mM":
            dt, fill = np.dtype(dtype), np.array("NaT", dtype=dtype)
        elif kind == "f":
            dt, fill = np.dtype(dtype), np.nan
        else:
            dt, fill = np.dtype("float64"), np.nan
        if int(np.prod(shape, dtype="float64")) * dt.itemsize <= self._TIMESERIES_BLOCK_BYTES:
            return np.full(shape, fill, dtype=dt)
        import dask.array as dsa

        return dsa.full(
            shape,
            fill,
            dtype=dt,
            chunks="auto" if chunks is None else tuple(min(int(c), n) for c, n in zip(chunks, shape, strict=True)),
        )

    @staticmethod
    def _series_variable_set_record(group: str, event_iloc: int, own: set[str], held: set[str] | None) -> str:
        """The per-event sentence saying how this event's variables stand against the ones its group holds.

        ``held`` is None when the event creates the group. A NaN in a variable the group holds and the event lacks is
        a variable that was not kept for the event, and a NaN over earlier events in a variable the event carries is
        one the group did not hold when they were appended; neither is a value the solver produced.
        """
        from hhemt.process_simulation import format_missing_names  # function-local: keeps the import graph acyclic

        if held is None or own == held:
            return f"uniform: this event (event_iloc {event_iloc}) carries all {len(own)} variable(s) of {group}"
        parts = []
        if held - own:
            parts.append(
                f"LACKS variable(s) {format_missing_names(sorted(held - own))} that {group} holds, "
                "which are NaN at this event because the keep-list did not select them for it"
            )
        if own - held:
            parts.append(
                f"CARRIES variable(s) {format_missing_names(sorted(own - held))} that {group} did not hold, "
                "created NaN over the events stored before it"
            )
        return f"HETEROGENEOUS: this event (event_iloc {event_iloc}) " + " and ".join(parts)

    def _join_series_outer(self, store: Path, group: str, ds: xr.Dataset) -> xr.Dataset:
        """``ds`` with the group's variables it lacks set to NaN and the per-event variable-set record assigned.

        The join of a ``summary`` group, for a ``timeseries`` group: the event appended next may carry more or fewer
        variables than the group, because a keep-list was widened or narrowed after the analysis was consolidated.
        A group variable the event lacks is added as a NaN array of the group's own dimensions and chunking, so
        the append extends every array of the group by one event. A variable the event carries and the group lacks
        is left in place: the group has no array to extend, and ``_ensure_series_variables`` creates it first. A group
        stored before the record existed gets the record on its first HETEROGENEOUS append:
        the event is given it here and ``_ensure_series_variables`` creates the array first, blank over the events
        already stored, so the group stays readable. A uniform append to such a group assigns no record and so
        creates none: its events carry no finding to state.
        """
        event_iloc = int(ds["event_iloc"].values[0])
        layout = self._series_group_layout(store, group)
        own = {str(v) for v in ds.data_vars}
        if layout is None:
            record = self._series_variable_set_record(group, event_iloc, own, None)
            return ds.assign_coords({VARIABLE_SET_COORD: ("event_iloc", np.array([record], dtype="<U2048"))})
        variables, has_record = layout
        pads = {}
        for name in sorted(set(variables) - own):
            dims, dtype, chunks = variables[name]
            absent = [d for d in dims if d not in ds.sizes]
            if absent:
                raise ProcessingError(
                    "join a scenario to the consolidated time series",
                    store,
                    f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) has no variable carrying "
                    f"dimension(s) {absent} of {group}/{name}, so that variable cannot be padded with NaN; "
                    "no series of it was written",
                )
            pads[name] = (dims, self._nan_array(tuple(ds.sizes[d] for d in dims), dtype, chunks))
        if pads:
            ds = ds.assign(pads)
        if has_record or own != set(variables):
            record = self._series_variable_set_record(group, event_iloc, own, set(variables))
            ds = ds.assign_coords({VARIABLE_SET_COORD: ("event_iloc", np.array([record], dtype="<U2048"))})
        return ds

    def _ensure_series_variables(self, store: Path, group: str, ds: xr.Dataset) -> None:
        """Create in ``group`` every variable of ``ds`` it lacks, NaN over the events it already holds.

        Appending an event that carries a variable the group does not hold makes the arrays of the group differ in
        their ``event_iloc`` length (measured for the ``summary`` branches, ``_ensure_group_variables``), so the new
        array is created first at the group's current length. One chunk per event along ``event_iloc``, and the
        chunking of ``ds`` along every other dimension, so the append that follows matches it.
        """
        layout = self._series_group_layout(store, group)
        if layout is None:
            return
        missing = [v for v in ds.data_vars if str(v) not in layout[0]]
        need_record = VARIABLE_SET_COORD in ds.coords and not layout[1]
        if not missing and not need_record:
            return
        n_events = len(self._timeseries_group_state(store, group)[1])
        arrays, encoding = {}, {}
        coords = {}
        if need_record:
            coords[VARIABLE_SET_COORD] = ("event_iloc", np.full(n_events, "", dtype="<U2048"))
            encoding[VARIABLE_SET_COORD] = {"dtype": "<U2048", "chunks": (1,)}
        for name in missing:
            da = ds[name]
            chunk_shape = tuple(
                1 if d == "event_iloc" else (da.chunks[i][0] if da.chunks else da.shape[i])
                for i, d in enumerate(da.dims)
            )
            shape = tuple(n_events if d == "event_iloc" else n for d, n in zip(da.dims, da.shape, strict=True))
            arrays[name] = (da.dims, self._nan_array(shape, da.dtype, chunk_shape))
            encoding[name] = {"chunks": chunk_shape}
        with deferred_consolidation(store):
            append_zarr(
                xr.Dataset(arrays, coords=coords), store, group=group, consolidate=False, mode="a", encoding=encoding
            )

    def _plan_timeseries_write(
        self,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        group: str,
        event_iloc: int,
        start: "pd.Timestamp",
        step: float,
        axis: np.ndarray,
        cleared_already: bool,
        common_grid_id: str | None = None,
        write_through: bool = False,
        own_out: dict | None = None,
    ) -> tuple[str, xr.Dataset | None, int | None]:
        """Decide how this scenario's slice gets into ``group``; the caller performs the write.

        The slice joins the group OUTER, as a ``summary`` group does (``_join_series_outer``): a variable the group
        holds and the scenario lacks is NaN in the returned Dataset, and a variable the scenario carries and the
        group lacks stays in it for the caller to create first (``_ensure_series_variables``).

        Returns ``(action, dataset, position)``. ``"verified"``: the slice is already in the store and passed its
        read-back, nothing to write; the dataset is returned (None only when the scenario's own store is gone and
        its clearing is recorded) because the clearing record names its variables.
        ``"rewrite"``: the event is in the store without a passing read-back, so it is
        rewritten in place at ``position`` from the scenario's own store (refused when that store was already
        cleared). ``"append"``: the group exists and gains the event along ``event_iloc``. ``"create"``: the group
        does not exist yet. An unconditional re-append would duplicate the event (measured ``[0, 1, 1]``). The writes
        themselves stay in the caller, inside its ``deferred_consolidation`` block.

        A gridded mode's slice is not evaluated here: its lazy padded slice is returned for the group's variable set,
        and a present event is checked by the read-only pass of ``_write_gridded_event`` (whole ``elapsed_s`` axis).

        With ``write_through`` (an event job of an allocated store) every slot already exists, so an event whose source
        is still there is always rewritten (action ``"rewrite"``) at its slot with no check: an event counts as new
        until its own done record exists, not until its slot does. A slot that is absent is refused.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        state = self._timeseries_group_state(store, group)
        present = state is not None and event_iloc in state[1]
        if write_through and not present:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"{group} holds no slot for scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}); the "
                "allocation does not match the analysis, so no series of it was written",
            )
        slug = self._event_slug(event_iloc)
        if not path.exists():
            if write_through:
                # A slot is not a verification, and an event is never re-recorded from a missing source: an event
                # whose done record counts never reaches here, and one whose record does not count has no source left
                # to write or read back from.
                raise ProcessingError(
                    "write an event's time series into an allocated store",
                    path,
                    f"scenario {slug} (event_iloc {event_iloc}) has no source store and no done record that counts "
                    f"under this layout, and {group} cannot be shown to hold its {ts_mode} slice; "
                    "no series of it was written",
                )
            if present and cleared_already:
                return "verified", None, None
            if present:
                raise ProcessingError(
                    "consolidate timeseries",
                    path,
                    f"scenario {slug} (event_iloc {event_iloc}) is in {store.name} but its own store is gone and the "
                    "log records no verified clearing, so the stored slice cannot be checked or rewritten",
                )
            raise FileNotFoundError(
                f"Timeseries file not found: {path}. Run timeseries processing before consolidating."
            )
        raw = self._timeseries_slice(scen, ts_mode, event_iloc, start, step, axis)
        self._refuse_unknown_variables(raw, group)
        if own_out is not None:
            own_out["variables"] = sorted(str(v) for v in raw.data_vars)
            own_out["var_attrs"] = {str(v): self._json_safe(raw[v].attrs) for v in raw.data_vars}
        if common_grid_id is not None:
            self._check_surface_for_write(raw.attrs, common_grid_id, group)
            raw = raw.assign_attrs(common_grid_id=common_grid_id)
        ds = self._widen_event_strings(self._join_series_outer(store, group, raw), group)
        if state is not None:
            ds = self._fit_strings(store, group, ds)
        if present:
            if write_through:
                return "rewrite", ds, state[1].index(event_iloc)
            if self._is_gridded_mode(ts_mode):
                equal = self._write_gridded_event(scen, ts_mode, group, event_iloc, start, step, axis, "check", ds)
            else:
                equal = self._stored_slice_equals(store, group, ds, event_iloc)
            if equal:
                return "verified", ds, None
            return "rewrite", ds, state[1].index(event_iloc)
        return ("append" if state is not None else "create"), ds, None

    def consolidate_timeseries(self, verbose: bool = False, *, observation_only: bool = False) -> Path:
        """Append each scenario's SWMM node, SWMM link and gridded TRITON series to the ``timeseries`` branches.

        Every model family that writes series is consolidated the same way: the coupled model's three stores,
        the SWMM-only model's node and link stores and the TRITON-only model's gridded store, each into its own
        ``{family}/{kind}/timeseries`` group, the family decided by which per-scenario paths the analysis defines.
        Written through ``append_zarr(..., append_dim="event_iloc")`` inside ``deferred_consolidation(store)``, so
        the store's index is rebuilt once, at the end. With ``toggle_clear_scenario_timeseries_after_consolidation``
        on, a scenario's own series stores of one MODEL are deleted as soon as every one of that model's slices has
        been read back from the store and found equal, so peak disk use stays near one copy of the series and a
        failing read-back keeps the stores of its own model (and every model processed after it) while the stores
        already verified stay cleared. A clearing is recorded in the model's own log as pending BEFORE the delete
        and as done after it, and a scenario found with a pending record is finished from the store's slice
        rather than re-verified against its half-deleted source. The ``timeseries`` branches are APPEND-ONLY: no
        consolidation rebuild (``_write_summary_branches`` rewrites ``summary`` groups only) and no reprocess
        delete (``delete_reprocess_zarr_runner`` keeps every ``timeseries`` branch) removes or rewrites one,
        because with clearing on it holds the only copy.

        The gridded modes (``_triton_ts``) are written by ``_write_gridded_event``: the event's source is decoded once,
        in spans of whole blocks, and each span is written and read back from the one decoded buffer; the lazy padded
        slice of ``_gridded_timeseries_slice`` is only the ``compute=False`` extension and is never evaluated.

        A store the allocation step created (``allocate_timeseries_store``) is not written here at all: each event's job
        wrote its own region (``write_event_series``) and the serial step only checks the done records. For a
        write-through-configured analysis this method runs only with ``toggle_timeseries_two_pass_fallback`` on and a
        store holding no allocation record (``_consolidate_series_groups``); with the setting off every other path
        fails naming it. An analysis not configured for the write-through uses it by its configuration.

        The observation-point groups (``{family}/triton_observation/timeseries`` and ``/summary``) are appended when
        the system config sets ``observation_points``, on their own ``elapsed_s`` axis, and they are read from the
        gridded store of the same model, so they are appended BEFORE that store's clearing deletes it. With
        ``observation_only`` set (the ``toggle_consolidate_timeseries`` toggle is off) nothing but the observation
        groups is appended and no store is cleared: the gridded series is then the processed output and exists
        nowhere else.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if store is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")
        clear = (
            bool(getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False))
            and not observation_only
        )
        first = TRITONSWMM_scenario(self._analysis.df_sims.index[0], self._analysis)
        modes = self._timeseries_modes(first, observation_only=observation_only)
        if not modes:
            return store
        by_model = self._modes_by_model(modes)
        surface_groups = [group for _, group in modes if is_surface_group(group)]
        digest = self._common_grid_id() if surface_groups else None
        if digest is not None:
            for group in surface_groups:
                self._check_surface_for_write(zarr_root_attrs(store / group), digest, group)
        for event_iloc in self._analysis.df_sims.index:
            # Data-loss guard first, so a removed scenario absent from the tree is named before any axis is derived.
            self._event_removed_and_in_tree(store, int(event_iloc), [g for _m, g in modes])
        starts, axes = self._mode_axes(modes, store)
        with deferred_consolidation(store):
            for event_iloc in self._analysis.df_sims.index:
                event_iloc = int(event_iloc)
                if self._event_removed_and_in_tree(store, event_iloc, [g for _m, g in modes]):
                    continue
                scen = TRITONSWMM_scenario(event_iloc, self._analysis)
                self._consolidate_event_series(
                    scen, event_iloc, by_model, axes, starts[event_iloc], clear=clear, surface_digest=digest
                )
            if digest is not None:
                for group in surface_groups:
                    if (store / group).is_dir():
                        self._stamp_surface_group(store, group, digest)
        return store

    def _timeseries_modes(self, first: TRITONSWMM_scenario, *, observation_only: bool) -> list[tuple[str, str]]:
        """The ``(mode, group)`` pairs the analysis consolidates, in ``_TIMESERIES_MODE_CONFIG`` order.

        A mode is kept when the scenario paths define its store (``first`` is any scenario of the analysis) and its
        model runs; an observation mode only when the system config sets ``observation_points``, and with
        ``observation_only`` nothing else.
        """
        from hhemt.run_plan import run_plan

        observations = self._observation_points_set()
        return [
            (ts_mode, self._TIMESERIES_MODE_TO_TREE_PATH[ts_mode])
            for ts_mode, attr in self._TIMESERIES_MODE_CONFIG.items()
            if getattr(first.scen_paths, attr) is not None
            and self._TIMESERIES_MODE_MODEL[ts_mode] in run_plan(self._analysis).adapter_keys
            and (observations if ts_mode in self._OBSERVATION_MODES else not observation_only)
        ]

    def _modes_by_model(self, modes: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
        """``modes`` grouped by the model whose log records each mode's clearing."""
        by_model: dict[str, list[tuple[str, str]]] = {}
        for ts_mode, group in modes:
            by_model.setdefault(self._TIMESERIES_MODE_MODEL[ts_mode], []).append((ts_mode, group))
        return by_model

    def _mode_axes(
        self, modes: list[tuple[str, str]], store: Path
    ) -> tuple[dict[int, "pd.Timestamp"], dict[str, tuple[float, np.ndarray]]]:
        """Each event's start, and the ``(step, elapsed_s axis)`` each mode of ``modes`` is written on."""
        starts, step, axis = self._timeseries_axis()
        swmm_step = self._coupled_swmm_report_step_s()
        swmm_axis = axis if swmm_step == step else self._timeseries_axis(step_s=swmm_step)[2]
        observation_step = self._observation_interval_s()
        axes: dict[str, tuple[float, np.ndarray]] = {}
        for ts_mode, group in modes:
            if ts_mode in self._OBSERVATION_SERIES_MODES:
                axes[ts_mode] = (observation_step, self._observation_axis(store, group))
            elif ts_mode in self._COUPLED_SWMM_SERIES_MODES:
                axes[ts_mode] = (swmm_step, swmm_axis)
            else:
                axes[ts_mode] = (step, axis)
        return starts, axes

    def _consolidate_event_series(
        self,
        scen: TRITONSWMM_scenario,
        event_iloc: int,
        by_model: dict[str, list[tuple[str, str]]],
        axes: dict[str, tuple[float, np.ndarray]],
        start: "pd.Timestamp",
        *,
        clear: bool,
        write_through: bool = False,
        create_missing: bool = False,
        details: dict | None = None,
        surface_digest: str | None = None,
    ) -> dict[str, dict[str, list[str]]]:
        r"""One event's slice of every mode into its group, read back, and then the event's own series stores cleared.

        The body of ``consolidate_timeseries``'s per-event loop and of ``write_event_series``. In the loop the caller
        holds the store inside ``deferred_consolidation`` and an event is appended, verified or rewritten as it stands
        in the group. With ``write_through`` the group was allocated, every event has a slot, an event with no done
        record is rewritten in place by region writes that touch no metadata document, and a variable the group does
        not hold is refused where the loop would create it.

        Returns, per model, the data-variable names each mode's slice was verified with: ``write_event_series``
        records them in the event's done record so a later run can finish the clearing from the record alone. With
        ``clear=False`` the caller does the clearing itself, after writing that record.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        verified_by_model: dict[str, dict[str, list[str]]] = {}
        for model_type, model_modes in by_model.items():
            log = scen.get_log(model_type)
            verified: dict[str, list[str]] = {}
            for ts_mode, group in model_modes:
                cleared_name, pending_name = self._TIMESERIES_CLEARED_FIELDS[ts_mode]
                cleared_field = getattr(log, cleared_name, None)
                cleared_already = bool(cleared_field is not None and cleared_field.get())
                pending_field = getattr(log, pending_name, None)
                pending = list(pending_field.get() or []) if pending_field is not None else []
                if pending and not cleared_already:
                    self._finish_pending_clearing(scen, log, ts_mode, group, event_iloc, pending)
                    continue
                if pending:
                    pending_field.clear()
                mode_step, mode_axis = axes[ts_mode]
                own: dict = {}
                action, ds, position = self._plan_timeseries_write(
                    scen,
                    ts_mode,
                    group,
                    event_iloc,
                    start,
                    mode_step,
                    mode_axis,
                    cleared_already,
                    common_grid_id=surface_digest if is_surface_group(group) else None,
                    write_through=write_through,
                    own_out=own if write_through else None,
                )
                if action in ("rewrite", "append"):
                    if write_through and create_missing:
                        # A mixed store's step (DR-19): a variable, or a coordinate of it, the group lacks is created
                        # instead of failing the event; a fixed axis or label that differs still fails, checked first
                        # over the variables the group holds, so nothing is created for an event that is refused.
                        known = {str(n) for n in self._series_group_layout(store, group)[0]}
                        self._refuse_changed_labels(
                            store, group, ds[[v for v in ds.data_vars if str(v) in known]], event_iloc
                        )
                        self._ensure_series_coords(store, group, ds)
                        self._ensure_series_variables(store, group, ds)
                    elif write_through:
                        self._refuse_unallocated_variables(store, group, ds, event_iloc)
                        self._refuse_changed_labels(store, group, ds, event_iloc)
                    else:
                        self._ensure_series_variables(store, group, ds)
                if action != "verified" and self._is_gridded_mode(ts_mode):
                    ok = self._write_gridded_event(
                        scen,
                        ts_mode,
                        group,
                        event_iloc,
                        start,
                        mode_step,
                        mode_axis,
                        action,
                        ds,
                        write_through,
                    )
                else:
                    if action == "rewrite":
                        self._write_event_region(
                            ds.drop_vars([c for c in ds.coords if "event_iloc" not in ds[c].dims]),
                            store,
                            group,
                            {"event_iloc": slice(position, position + 1)},
                            write_through,
                        )
                    elif action == "append":
                        with deferred_consolidation(store, require_outer=True):
                            append_zarr(ds, store, group=group, consolidate=False, mode="a", append_dim="event_iloc")
                    elif action == "create":
                        with deferred_consolidation(store, require_outer=True):
                            append_zarr(ds, store, group=group, consolidate=False, mode="a")
                    ok = action == "verified" or self._stored_slice_equals(store, group, ds, event_iloc)
                if ok and write_through and action != "verified" and ds is not None:
                    ok = self._event_labels_match(store, group, ds, event_iloc)
                if not ok:
                    raise ProcessingError(
                        "read back the consolidated time series",
                        store,
                        f"the slice of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) in "
                        f"{group} does not equal the data it was written from; its own store was kept",
                    )
                if ds is not None:
                    verified[ts_mode] = own["variables"] if write_through else sorted(ds.data_vars)
                    if write_through and details is not None:
                        details[ts_mode] = {
                            "own": own["variables"],
                            "attrs": self._json_safe(ds.attrs),
                            "var_attrs": own["var_attrs"],
                        }
                    if ts_mode in self._OBSERVATION_SERIES_MODES:
                        verified[ts_mode] += self._write_observation_summary(store, group, ds, event_iloc)
            verified_by_model[model_type] = dict(verified)
            if clear and verified:
                self._clear_scenario_timeseries(scen, log, verified)
        return verified_by_model

    @staticmethod
    def _log_field(log, name: str):
        """The model log's LogField ``name``, created empty (and bound to the log) when the log lacks it."""
        from hhemt.log import LogField

        if getattr(log, name) is None:
            setattr(log, name, LogField())
            log.model_post_init(None)
        return getattr(log, name)

    @staticmethod
    def _delete_cleared_stores(scen: TRITONSWMM_scenario, stores) -> None:
        """Delete each store whose slice was read back, and every leftover that only existed to publish it.

        A store the gridded writer or the crash-safe publish wrote has siblings that are not data the tree lacks:
        the completion flag ``{store}.done`` and the parts ``{store}.chapters``, an interrupted publish's
        ``{store}.tmp`` and ``{store}.aside``, and the NetCDF conversion's ``.nc.zarr`` intermediate. With the store
        gone none of them can be read again, and a flag left beside a deleted store would assert a completion the
        directory no longer shows. ``_recover_and_clear_publish_temps`` settles ``.tmp`` and ``.aside`` first (it
        may promote one of them to the store path when the store is absent), and the store is deleted with every
        other sibling afterwards, whatever state that left it in. Every deletion goes through the deletion tool, so
        the scenario's disk-use sentinel moves once.
        """
        from hhemt.du_sentinels import delete_and_account
        from hhemt.utils import _recover_and_clear_publish_temps, chapters_dir_for, unified_flag_for

        doomed: list[Path] = []
        # The observation groups and the gridded group are cut from ONE store, so the same path arrives once per mode.
        for store in dict.fromkeys(Path(st) for st in stores if st is not None):
            _recover_and_clear_publish_temps(
                store, store.with_name(store.name + ".aside"), store.with_name(store.name + ".tmp")
            )
            nc_intermediate = (
                store.with_name(store.stem + ".nc.zarr")
                if store.suffix == ".zarr"
                else store.with_name(store.name + ".zarr")
            )
            doomed += [chapters_dir_for(store), unified_flag_for(store), nc_intermediate, store]
        delete_and_account([p for p in doomed if p.exists()], scope_dir=scen.scen_paths.sim_folder, scope="scenario")

    def _clear_scenario_timeseries(self, scen: TRITONSWMM_scenario, log, verified: dict[str, list[str]]) -> None:
        """Delete the scenario's series stores, recording the clearing as pending first and done last.

        Only called once every slice of the scenario has passed its read-back. ``verified`` maps each mode to the
        data-variable names its slice was verified with. The pending record carries those names, because after a
        kill part-way through the delete the source can no longer say which variables its slice held. The deletion
        (``_delete_cleared_stores``) also removes each store's publish leftovers and adjusts the scenario's disk-use
        sentinel once.
        """
        for ts_mode, names in verified.items():
            self._log_field(log, self._TIMESERIES_CLEARED_FIELDS[ts_mode][1]).set(list(names))
        self._delete_cleared_stores(scen, [getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[m]) for m in verified])
        for ts_mode in verified:
            cleared_name, pending_name = self._TIMESERIES_CLEARED_FIELDS[ts_mode]
            self._log_field(log, cleared_name).set(True)
            getattr(log, pending_name).clear()

    def _finish_pending_clearing(
        self,
        scen: TRITONSWMM_scenario,
        log,
        ts_mode: str,
        group: str,
        event_iloc: int,
        names: list[str],
    ) -> None:
        """Finish a clearing the log records as pending, from the store's slice and never from the source.

        The pending record means this slice was already read back equal, so the source (whatever is left of it, and
        a zarr directory with some chunk files removed still exists) is neither compared nor rewritten from: a
        comparison against a partly deleted source fails, and the failure would be answered by overwriting a
        verified slice with a truncated one. The slice is confirmed present in its group with every recorded
        variable, the rest of the source is deleted (an absent path is not an error), and the clearing is recorded
        done. A group missing the event or a recorded variable refuses naming the scenario, since then the deleted
        source was the only copy.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        state = self._timeseries_group_state(store, group)
        held = set(state[0]) if state is not None else set()
        events_held = state is not None and event_iloc in state[1]
        if ts_mode in self._OBSERVATION_SERIES_MODES:
            # The pending list names the variables of the series group AND of the summary group cut beside it.
            summary_state = self._timeseries_group_state(store, self._observation_summary_group(group))
            held |= set(summary_state[0]) if summary_state is not None else set()
            events_held = events_held and summary_state is not None and event_iloc in summary_state[1]
        missing = sorted(set(names) - held)
        if not events_held or missing:
            raise ProcessingError(
                "finish a recorded clearing of a time-series store",
                store,
                f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) records its {ts_mode} store as "
                f"being cleared, but {group} does not hold its slice with every recorded variable "
                f"(missing {missing}, event present: {events_held}); nothing was "
                "deleted or marked done",
            )
        self._delete_cleared_stores(scen, [getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])])
        cleared_name, pending_name = self._TIMESERIES_CLEARED_FIELDS[ts_mode]
        self._log_field(log, cleared_name).set(True)
        getattr(log, pending_name).clear()

    # ------------------------------------------------------------------------------------------------
    # Write-through: the allocation, the per-event job and the serial check of its done records
    # ------------------------------------------------------------------------------------------------

    #: The allocation record and the per-event done record, both under ``{analysis_dir}/_status``. A done record is the
    #: proof that an event's job wrote and read back its region of every series group (and cleared the scenario's
    #: series stores, when it clears); the slot an allocation gives an event proves nothing.
    _ALLOCATION_RECORD = "timeseries_allocation.json"
    _WRITTEN_RECORD = "g_timeseries_written_evt-{event_id}.json"

    def _status_dir(self) -> Path:
        return Path(self._analysis.analysis_paths.analysis_dir) / "_status"

    def _written_record_path(self, event_id: str) -> Path:
        return self._status_dir() / self._WRITTEN_RECORD.format(event_id=event_id)

    @staticmethod
    def _write_json_atomically(path: Path, payload: dict) -> None:
        """Write ``payload`` to ``path`` through a temporary sibling and ``os.replace``: a kill leaves a whole file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(partial, path)

    def _write_through_modes(self, scen: TRITONSWMM_scenario) -> list[tuple[str, str]]:
        """The ``(mode, group)`` pairs the write-through path writes: every series mode but the observation ones.

        None when ``toggle_consolidate_timeseries`` is off, and none when the system config sets
        ``observation_points``: an observation group is cut from the gridded store of the same model and is appended
        before that store is cleared, which an event job that clears its own scenario's stores cannot leave to the
        serial step. Such an analysis keeps the two passes of ``consolidate_timeseries`` for every group.
        """
        if not getattr(self._analysis.cfg_analysis, "toggle_consolidate_timeseries", False):
            return []
        if self._observation_points_set():
            return []
        return self._timeseries_modes(scen, observation_only=False)

    #: What a refusal of the serial step's series part states it left behind: it runs inside the summary write block.
    _SUMMARIES_WRITTEN_NOTE = (
        "; the summary groups were already rewritten and the root stamp removed by this step, so the next "
        "consolidation rewrites them; no series was written"
    )

    #: The analysis setting that routes the series to the two passes (DR-19); named by every failure that setting cures.
    _TWO_PASS_SETTING = "toggle_timeseries_two_pass_fallback"

    def write_through_configured(self) -> bool:
        """Whether the analysis is configured for the write-through: the series toggle on and no observation points.

        An analysis that is not is routed to the two passes by its configuration, and the fallback setting does not
        touch it.
        """
        return bool(getattr(self._analysis.cfg_analysis, "toggle_consolidate_timeseries", False)) and not (
            self._observation_points_set()
        )

    def two_pass_fallback_active(self) -> bool:
        """Whether a write-through-configured analysis has the transient two-pass setting on (DR-19).

        With it on, the allocation writes no layout, no event job writes a series, and the serial step consolidates
        the series by the two passes (on a store holding an allocation record, by ``_consolidate_mixed_store``).
        """
        return self.write_through_configured() and bool(
            getattr(self._analysis.cfg_analysis, self._TWO_PASS_SETTING, False)
        )

    def _consolidate_series_groups(self, verbose: bool = False) -> None:
        """The series part of the serial step: finish an allocated store, or consolidate by the two passes (DR-19).

        An allocated store (every event's job wrote its region) is finished by ``_finalize_allocated_series``. A
        store of an analysis not configured for the write-through goes to the two passes by its configuration. For a
        write-through-configured analysis with no allocation matching it, the two passes are a fallback and fail
        naming the setting unless it is on; with it on a store with no allocation record is consolidated by
        ``consolidate_timeseries`` and one holding a record by ``_consolidate_mixed_store``.
        """
        allocation = self._write_through_allocation()
        if allocation is not None and not (self.two_pass_fallback_active() and self._unfinished_events(allocation)):
            self._finalize_allocated_series(allocation)
            return
        if not self.write_through_configured():
            self.consolidate_timeseries(verbose=verbose)
            return
        first = TRITONSWMM_scenario(self._analysis.df_sims.index[0], self._analysis)
        if not self._write_through_modes(first):
            self.consolidate_timeseries(verbose=verbose)
            return
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if not self.two_pass_fallback_active():
            on_disk = self._allocation_record_on_disk()
            held = (
                "no allocation record" if on_disk is None else f"an allocation record in state {on_disk.get('state')!r}"
            )
            raise ProcessingError(
                "consolidate the time series of the analysis store",
                store,
                f"the analysis is configured for the write-through, but the store holds {held} that matches the "
                f"{len(self._analysis.df_sims)} events of the analysis, so the series cannot be taken from the event "
                "jobs; the two-pass consolidation is not run silently. Set "
                f"{self._TWO_PASS_SETTING}: true in the analysis config to consolidate the series by the two "
                "passes (a transient setting, to be switched off once the write-through is fixed). This step already "
                "rewrote the summary groups and removed the root stamp, so the next consolidation rewrites them; it "
                "wrote no series",
            )
        record = self._allocation_record_on_disk()
        if record is None:
            self.consolidate_timeseries(verbose=verbose)
        else:
            self._consolidate_mixed_store(record)

    @staticmethod
    def _first_event_mismatch(record: dict, events: list[int], slugs: list[str]) -> str | None:
        """The first event the record lays out differently from ``events`` (``slugs``), or None when they agree."""
        have_ilocs, have_ids = record.get("event_ilocs") or [], record.get("event_ids") or []
        for k, (event_iloc, slug) in enumerate(zip(events, slugs, strict=True)):
            if k >= len(have_ilocs) or k >= len(have_ids) or int(have_ilocs[k]) != event_iloc or have_ids[k] != slug:
                return slug
        if len(have_ilocs) > len(events):
            return f"event_iloc {have_ilocs[len(events)]}"
        return None

    def _consolidate_mixed_store(self, record: dict) -> None:
        """Consolidate the series of a MIXED store (one holding an allocation record) with the fallback setting on.
        (DR-19).

        Three steps in order, refusing by name anything outside them. (1) A provisional record whose plan lays out
        exactly the events of ``df_sims`` in order is completed by ``_resume_allocation`` before any event is visited;
        a record whose events differ from ``df_sims``, whatever its state, refuses naming the first mismatched event,
        because no slot is added or relabelled over a store that may hold the only copy of a cleared event. A record
        a refused re-allocation withdrew changed no group and counts as complete. (2) Each event is visited in order:
        one whose done record is final is taken as present and verified (its source is not read), every other one
        is written by the region write of ``write_event_series``, its done record and its clearing included, and a
        variable the group lacks is created first instead of failing the event. (3) ``_finalize_allocated_series`` runs
        over the retained and the new done records, after which the store is a completed allocated store.
        """
        from hhemt.scenario_records import event_is_removed

        store = self._analysis.analysis_paths.analysis_datatree_zarr
        events = [int(i) for i in self._analysis.df_sims.index]
        slugs = [self._event_slug(i) for i in events]
        operation = "consolidate the time series of a store holding an allocation record"
        mismatch = self._first_event_mismatch(record, events, slugs)
        if mismatch is not None:
            raise ProcessingError(
                operation,
                store,
                f"the allocation record ({record.get('state')}) lays out other events than the analysis has now; the "
                f"first mismatched event is {mismatch}. No slot is added or relabelled over a store that may hold "
                f"the only copy of a cleared event{self._SUMMARIES_WRITTEN_NOTE}",
            )
        modes = self._write_through_modes(TRITONSWMM_scenario(events[0], self._analysis))
        if dict(modes) != record.get("groups"):
            raise ProcessingError(
                operation,
                store,
                f"the modes the analysis consolidates now ({sorted(dict(modes))}) differ from the ones the store was "
                f"allocated for ({sorted(record.get('groups') or {})}){self._SUMMARIES_WRITTEN_NOTE}",
            )
        record_path = self._status_dir() / self._ALLOCATION_RECORD
        if record.get("state") == "provisional":
            template = TRITONSWMM_scenario(int(record["template_event_iloc"]), self._analysis)
            record = self._resume_allocation(record, template, modes, events, slugs)
        else:
            if not record.get("layout_versions"):
                raise ProcessingError(
                    operation,
                    store,
                    f"the allocation record names no layout version{self._SUMMARIES_WRITTEN_NOTE}",
                )
            for group in record["groups"].values():
                state = self._timeseries_group_state(store, group)
                if state is None or state[1] != events:
                    raise ProcessingError(
                        operation,
                        store,
                        f"{group} does not hold the events of the analysis in order (store: "
                        f"{None if state is None else state[1]}, analysis: {events}){self._SUMMARIES_WRITTEN_NOTE}",
                    )
                self._refuse_unfit_layout(store, group)
            record = {k: v for k, v in record.items() if k != "plan"}
            record["state"] = "complete"
            self._write_json_atomically(record_path, record)

        analysis_dir = self._analysis.analysis_paths.analysis_dir
        todo: list[tuple[int, str]] = []
        for event_iloc, event_id in zip(events, slugs, strict=True):
            if event_is_removed(analysis_dir, event_id):
                continue
            labels = self._stored_labels(record, [event_iloc]).get(event_iloc, {})
            if not self._event_written(
                event_id,
                record,
                final=True,
                stored=labels,
                wording=lambda: self._derived_wording(record, self._done_records(record)),
            ):
                todo.append((event_iloc, event_id))
        sourceless: list[str] = []
        for event_iloc, event_id in todo:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            if any(not Path(getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[m])).exists() for m, _g in modes):
                sourceless.append(event_id)
        if sourceless:
            raise ProcessingError(
                operation,
                store,
                f"{len(sourceless)} event(s) have no final done record and no source series store left, so neither "
                f"consolidation path can write them: {', '.join(sourceless)}{self._SUMMARIES_WRITTEN_NOTE}",
            )
        for event_iloc, _event_id in todo:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            self._write_event_into_allocation(record, scen, modes, event_iloc, create_missing=True)
        self._refuse_unverified_allocation(record)
        self._finalize_allocated_series(record)

    def _allocation_record_on_disk(self) -> dict | None:
        """The allocation record as written, complete or provisional, whatever events the analysis holds now."""
        path = self._status_dir() / self._ALLOCATION_RECORD
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) else None

    def _write_through_allocation(self) -> dict | None:
        """The allocation record when the analysis's store was allocated for exactly this scenario set, else None.

        Only a COMPLETE record counts: a provisional one (allocate_timeseries_store writes it before it touches the
        store) says a layout was being laid down, and an event job may not write a region of a layout that was never
        finalized.
        """
        if not getattr(self._analysis.cfg_analysis, "toggle_consolidate_timeseries", False):
            return None
        record = self._allocation_record_on_disk()
        if record is None or record.get("state") != "complete" or not record.get("layout_versions"):
            return None
        events = [int(i) for i in self._analysis.df_sims.index]
        if record.get("event_ilocs") != events or record.get("event_ids") != [self._event_slug(i) for i in events]:
            return None
        return record

    def _source_signature(self, scen: TRITONSWMM_scenario, modes: list[tuple[str, str]]) -> dict[str, str | None]:
        """Identity of each mode's source store now, None for one that is not there.

        A digest over every file's name, size and modification time, because a Zarr hierarchy is updated IN PLACE: a
        chunk rewritten by a reprocess leaves the store directory's own inode and mtime untouched, so a directory stat
        would report a rewritten source as the one the done record was written from.
        """
        signature: dict[str, str | None] = {}
        for ts_mode, _group in modes:
            path = Path(getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode]))
            if not path.exists():
                signature[ts_mode] = None
                continue
            digest = hashlib.sha256()
            # The store itself too: a regular file (a NetCDF output) has no members, and its own size and
            # modification time are then all there is to say it was produced again.
            for member in [path, *sorted(path.rglob("*"))]:
                stat = member.stat()
                digest.update(f"{member.relative_to(path)}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
            signature[ts_mode] = digest.hexdigest()
        return signature

    def _event_written(
        self,
        event_id: str,
        record: dict,
        signature: dict[str, str | None] | None = None,
        *,
        final: bool = False,
        stored: dict[str, dict[str, str | None]] | None = None,
        wording=None,
    ) -> bool:
        """Whether the event's done record exists and is bound to ``record``'s layout, its labels and its sources.

        The done record is bound per group (DR-16): the layout version and the ``elapsed_s`` axis (step and length) it
        was written under must equal the allocation record's, and given ``stored`` (the event's labels as they stand in
        the store, from ``_stored_labels``) its read-back ``event_id``, start and variable-set record must equal the
        stored ones. The variable-set record is a per-event label the serial step rewrites from the done records after
        every job; from then on it is read against the variables the record names: ``wording`` is a callable returning
        what ``_derived_wording`` computes, called only when the stored record differs from the one read back.
        Relabelling one event therefore voids that event's record alone.

        Given ``signature``, a record whose source stores differ from the ones now there was written from an older
        production of them (a reprocess); a source that is gone was cleared by the job that wrote the record. With
        ``final`` the record must also say the event is finished: when the analysis clears the scenario's series
        stores, the record of the read-back (written BEFORE any deletion, as the proof a restart acts on) is not the
        event's completion until the clearing is recorded done in it.
        """
        try:
            body = json.loads(self._written_record_path(event_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(body, dict) or body.get("event_id") != event_id or body.get("groups") != record["groups"]:
            return False
        groups = list(record["groups"].values())
        for group in groups:
            if body.get("layout", {}).get(group) != record["layout_versions"].get(group):
                return False
            if body.get("axes", {}).get(group) != record["axis"].get(group):
                return False
        if stored is not None:
            for group in groups:
                have, want = stored.get(group), body.get("labels", {}).get(group)
                if have is None or want is None:
                    return False
                if have["event_id"] != want["event_id"] or have["event_start_datetime"] != want["event_start_datetime"]:
                    return False
                if have["variable_set"] != want["variable_set"]:
                    derived = {} if wording is None else wording()
                    if have["variable_set"] != derived.get((group, int(body["event_iloc"]))):
                        return False
        if (
            final
            and getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False)
            and not body.get("cleared")
        ):
            return False
        return all(
            now is None or body.get("sources", {}).get(ts_mode) == now for ts_mode, now in (signature or {}).items()
        )

    def _done_records(self, record: dict) -> dict[str, dict | None]:
        """Every event's done record as written, None for an event that has none."""
        out: dict[str, dict | None] = {}
        for event_id in record["event_ids"]:
            try:
                body = json.loads(self._written_record_path(event_id).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                body = None
            out[event_id] = body if isinstance(body, dict) else None
        return out

    def _stored_labels(
        self, record: dict, event_ilocs: list[int] | None = None
    ) -> dict[int, dict[str, dict[str, str | None]]]:
        """The labels each event holds in each series group now: ``{event_iloc: {group: {label: text}}}``.

        The labels are ``event_id``, ``event_start_datetime`` (ISO text) and the variable-set record, None for a label
        the group does not carry. Read from the coordinate arrays alone, and only for ``event_ilocs`` when given.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        out: dict[int, dict[str, dict[str, str | None]]] = {}
        for group in record["groups"].values():
            if self._timeseries_group_state(store, group) is None:
                continue
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            positions = [int(v) for v in stored["event_iloc"].values]
            columns = {
                name: np.asarray(stored[name].values) if name in stored.variables else None
                for name in ("event_id", "event_start_datetime", VARIABLE_SET_COORD)
            }
            for k, event_iloc in enumerate(positions):
                if event_ilocs is not None and event_iloc not in event_ilocs:
                    continue
                ids, starts, words = columns["event_id"], columns["event_start_datetime"], columns[VARIABLE_SET_COORD]
                out.setdefault(event_iloc, {})[group] = {
                    "event_id": None if ids is None else str(ids[k]),
                    "event_start_datetime": None if starts is None else pd.Timestamp(starts[k]).isoformat(),
                    "variable_set": None if words is None else str(words[k]),
                }
        return out

    def _derived_wording(self, record: dict, done: dict[str, dict | None]) -> dict[tuple[str, int], str]:
        """Each event's variable-set record as the two passes word it, from the variables the done records name.

        ``{(group, event_iloc): sentence}``. An event is worded against the variables of the events before it in
        ``df_sims`` order (the variables its group held when the two passes appended it), an event that creates the
        group as one carrying all of the group's variables. An event with no done record (a removed scenario) adds
        nothing and is not worded.
        """
        out: dict[tuple[str, int], str] = {}
        for ts_mode, group in record["groups"].items():
            held: set[str] = set()
            for event_iloc, event_id in zip(record["event_ilocs"], record["event_ids"], strict=True):
                body = done.get(event_id)
                names = None if body is None else (body.get("own") or {}).get(ts_mode)
                if names is None:
                    continue
                own = {str(n) for n in names}
                out[(group, int(event_iloc))] = self._series_variable_set_record(
                    group, int(event_iloc), own, held or None
                )
                held |= own
        return out

    def _unfinished_events(self, record: dict) -> list[str]:
        """The events of the analysis, in order, that hold no final done record and whose directory was not removed.

        A removed scenario (D24 (e)) has no job and no directory: the tree already holds its slice, which the
        allocation required of it.
        """
        from hhemt.scenario_records import event_is_removed

        analysis_dir = self._analysis.analysis_paths.analysis_dir
        done = self._done_records(record)
        stored = self._stored_labels(record)
        derived: dict[tuple[str, int], str] | None = None

        def wording() -> dict[tuple[str, int], str]:
            nonlocal derived
            if derived is None:
                derived = self._derived_wording(record, done)
            return derived

        return [
            event_id
            for event_iloc, event_id in zip(record["event_ilocs"], record["event_ids"], strict=True)
            if not event_is_removed(analysis_dir, event_id)
            and not self._event_written(
                event_id, record, final=True, stored=stored.get(int(event_iloc), {}), wording=wording
            )
        ]

    def _refuse_events_without_done_record(self, record: dict) -> None:
        """Refuse, naming every event of the analysis whose job left no final done record, unless it was removed."""
        missing = self._unfinished_events(record)
        if missing:
            raise ProcessingError(
                "consolidate the time series of an allocated store",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"{len(missing)} of {len(record['event_ids'])} event(s) have no done record, so their series were not "
                f"written into the allocated store: {', '.join(missing)}. Run the consolidate_scenario job of each; "
                "no series was written by this check",
            )

    def _refuse_unverified_allocation(self, record: dict) -> None:
        """Refuse an allocated store whose done records are not final or whose group layout no longer fits the record.

        Read from the store's metadata and the records only, so it costs the same on the indexed reuse path: every
        series group holds every event of the allocation in order, each event axis is one chunk per event and
        unsharded.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        self._refuse_events_without_done_record(record)
        for group in record["groups"].values():
            state = self._timeseries_group_state(store, group)
            if state is None or state[1] != record["event_ilocs"]:
                raise ProcessingError(
                    "consolidate the time series of an allocated store",
                    store,
                    f"{group} does not hold the events the allocation laid out (record: {record['event_ilocs']}, "
                    f"store: {None if state is None else state[1]}); no series was written by this check",
                )
            self._refuse_unfit_layout(store, group)

    @staticmethod
    def _json_safe(value):
        """``value`` as plain JSON data: numpy scalars and arrays become Python ones, anything else its text."""
        return json.loads(json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))

    def _finalize_allocated_series(self, record: dict) -> None:
        """The metadata of an allocated store that only the end of the run knows (DR-12, DR-13, DR-18); no series data.

        Called by the serial step, inside its ``deferred_consolidation`` block, after ``_refuse_unverified_allocation``
        found every event final. Per group: (1) each array no event emitted, which holds no chunk, is removed, so the
        group holds exactly the variables the two passes would have created; (2) the variable attributes of an array
        laid out blank come from the first event whose done record carries that variable; (3) every event's
        variable-set record is rewritten, worded as the two passes word it, from the variables the done records name;
        (4) the group attributes are those of the event the two passes append last. Each step is idempotent, so a kill
        in this step is repaired by running it again. The consolidated index is rebuilt once by the caller's block.
        """
        import zarr

        store = self._analysis.analysis_paths.analysis_datatree_zarr
        done = self._done_records(record)
        for ts_mode, group in record["groups"].items():
            held: set[str] = set()
            wording: dict[int, str] = {}
            attrs: dict | None = None
            var_attrs: dict[str, dict] = {}
            for event_iloc, event_id in zip(record["event_ilocs"], record["event_ids"], strict=True):
                body = done.get(event_id)
                names = None if body is None else (body.get("own") or {}).get(ts_mode)
                if names is None:
                    continue
                own = {str(n) for n in names}
                wording[int(event_iloc)] = self._series_variable_set_record(group, int(event_iloc), own, held or None)
                held |= own
                attrs = (body.get("attrs") or {}).get(group, attrs)
                for name, value in ((body.get("var_attrs") or {}).get(group) or {}).items():
                    var_attrs.setdefault(name, value)
            with deferred_consolidation(store, require_outer=True):
                root = zarr.open_group(str(store), mode="r+", path=group)
                layout = self._series_group_layout(store, group)
                for name in sorted(layout[0]) if layout is not None else []:
                    if name not in held and root[name].nchunks_initialized == 0:
                        del root[name]
                for name in record.get("created_variables", {}).get(group, []):
                    if name in held and name in root and name in var_attrs:
                        root[name].attrs.update(var_attrs[name])
                if attrs is not None:
                    # Replaced whole, as the append replaces them, but for the xarray-owned list of coordinates that
                    # belong to no variable, which the group keeps.
                    kept = {k: v for k, v in dict(root.attrs).items() if k == "coordinates"}
                    root.attrs.put({**attrs, **kept})
                if VARIABLE_SET_COORD in root:
                    stored = open_store(store, group=group, kind="zarr", prefer_index=False, chunks=None)
                    positions = [int(v) for v in stored["event_iloc"].values]
                    current = np.asarray(stored[VARIABLE_SET_COORD].values)
                    words = current.copy()
                    for k, event_iloc in enumerate(positions):
                        if event_iloc in wording:
                            words[k] = wording[event_iloc]
                    if not np.array_equal(words, current):
                        labels = xr.Dataset(
                            coords={VARIABLE_SET_COORD: ("event_iloc", words, stored[VARIABLE_SET_COORD].attrs)}
                        )
                        self._write_event_region(labels, store, group, {"event_iloc": slice(0, len(positions))}, False)

    def _refuse_unallocated_variables(self, store: Path, group: str, ds: xr.Dataset, event_iloc: int) -> None:
        """Refuse a slice needing an array the allocation did not create (an unindexed store takes no new array)."""
        variables, has_record = self._series_group_layout(store, group)
        extra = sorted(str(v) for v in set(ds.data_vars) - set(variables))
        if extra or (VARIABLE_SET_COORD in ds.coords and not has_record):
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) carries "
                f"{extra or [VARIABLE_SET_COORD]} that {group} was not allocated with; nothing was written and the "
                f"source was kept. The configured set the allocation lays out does not predict it: fix the set, or "
                f"set {self._TWO_PASS_SETTING}: true to consolidate the series by the two passes",
            )

    def _ensure_series_coords(self, store: Path, group: str, ds: xr.Dataset) -> None:
        """Create in ``group`` every coordinate of ``ds`` that carries no ``event_iloc`` and that the group lacks.

        The fixed axis of a variable the group did not hold (a pollutant axis): ``_ensure_series_variables`` creates
        the arrays only, and a region write carries no such coordinate.
        """
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        missing = {
            str(name): ds.coords[name].variable
            for name in ds.coords
            if "event_iloc" not in ds.coords[name].dims and str(name) not in stored.variables
        }
        if not missing:
            return
        with deferred_consolidation(store):
            append_zarr(xr.Dataset(coords=missing), store, group=group, consolidate=False, mode="a")

    def write_event_series(self, event_iloc: int) -> bool:
        """One event's job of the write-through path: its own region of every series group, then its done record.

        Returns False, doing nothing, for an analysis not configured for the write-through (it consolidates the
        series by its configuration) and, with ``toggle_timeseries_two_pass_fallback`` on, for every event: no job
        writes a series then and the serial step consolidates them by the two passes. A configured analysis whose
        store holds no complete allocation record matching it raises, naming that setting (DR-19). Otherwise the
        event's slice of each mode is checked against the
        stored layout of its group (a variable the group lacks, or a fixed axis or label that differs, fails the job
        naming it and the setting before anything is written or cleared, DR-13), written into its region with no
        metadata document touched, and read back against its source; the event's done record is written, bound to
        each group's layout version, axis and read-back labels (DR-16); and only then are the scenario's series
        stores cleared under the existing pending and done records when the clearing toggle is on. That order is what
        makes a kill safe: the record proves the read-back before a byte of the source is deleted, and the next run
        of this event finds a current record and resumes the clearing instead of reading a partly deleted source. An
        event whose done record counts, under this layout and these sources, is skipped. The axes and the start come
        from the allocation record, so the job builds no other scenario.
        """
        event_iloc = int(event_iloc)
        if not self.write_through_configured() or self.two_pass_fallback_active():
            return False
        scen = TRITONSWMM_scenario(event_iloc, self._analysis)
        modes = self._write_through_modes(scen)
        if not modes:
            return False
        record = self._write_through_allocation()
        if record is None:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"the analysis is configured for the write-through, but the store holds no complete allocation "
                f"record matching its {len(self._analysis.df_sims)} events, so scenario {self._event_slug(event_iloc)} "
                f"(event_iloc {event_iloc}) has no region to write; nothing was written. Set "
                f"{self._TWO_PASS_SETTING}: true in the analysis config to consolidate the series by the two passes "
                "(a transient setting, to be switched off once the write-through is fixed)",
            )
        return self._write_event_into_allocation(record, scen, modes, event_iloc)

    def _write_event_into_allocation(
        self,
        record: dict,
        scen: TRITONSWMM_scenario,
        modes: list[tuple[str, str]],
        event_iloc: int,
        *,
        create_missing: bool = False,
    ) -> bool:
        """The region write of ``write_event_series`` over a complete ``record``; True once the event is final.

        With ``create_missing`` (the serial step of a mixed store, DR-19) a variable the group lacks is created first,
        by ``_ensure_series_variables``, instead of failing the event; the array is bare, as the two passes leave it.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if event_iloc not in record["event_ilocs"]:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"event_iloc {event_iloc} is not an event of the allocation",
            )
        event_id = record["event_ids"][record["event_ilocs"].index(event_iloc)]
        if dict(modes) != record["groups"]:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"the modes the analysis consolidates now ({sorted(dict(modes))}) differ from the ones the store was "
                f"allocated for ({sorted(record['groups'])}); nothing was written",
            )
        signature = self._source_signature(scen, modes)
        # A store whose clearing the log records as pending is half deleted by this event's own earlier run, so it
        # cannot be compared with the source the record was written from; that record is the proof of its slice.
        for model_type, model_modes in self._modes_by_model(modes).items():
            log = scen.get_log(model_type)
            for ts_mode, _group in model_modes:
                pending_field = getattr(log, self._TIMESERIES_CLEARED_FIELDS[ts_mode][1], None)
                if pending_field is not None and pending_field.get():
                    signature.pop(ts_mode, None)
        derived: dict[tuple[str, int], str] | None = None

        def wording() -> dict[tuple[str, int], str]:
            nonlocal derived
            if derived is None:
                derived = self._derived_wording(record, self._done_records(record))
            return derived

        labels = self._stored_labels(record, [event_iloc]).get(event_iloc, {})
        if self._event_written(event_id, record, signature, stored=labels, wording=wording):
            self._finish_event_clearing(scen, event_id, event_iloc, modes)
            return True
        # A record from an older source, or an older layout, stops being true the moment this event's region is
        # rewritten: remove it first, so a kill part-way leaves no success marker over a half-written region.
        self._written_record_path(event_id).unlink(missing_ok=True)  # EXEMPT-DU: status-flag
        axes = {
            ts_mode: (float(mode_axis["step"]), self._axis_values(float(mode_axis["step"]), int(mode_axis["n_steps"])))
            for ts_mode, mode_axis in record["axes"].items()
        }
        details: dict[str, dict] = {}
        verified = self._consolidate_event_series(
            scen,
            event_iloc,
            self._modes_by_model(modes),
            axes,
            pd.Timestamp(record["starts"][str(event_iloc)]),
            clear=False,
            write_through=True,
            details=details,
            create_missing=create_missing,
            surface_digest=self._common_grid_id() if any(is_surface_group(g) for _m, g in modes) else None,
        )
        absent = sorted(set(dict(modes)) - set(details))
        if absent:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) wrote no slice of {absent}: its "
                "clearing is recorded as pending or done without a done record, so the slice cannot be shown to be "
                "the one the store holds; no record was written",
            )
        groups = dict(modes)
        labels = self._stored_labels(record, [event_iloc]).get(event_iloc, {})
        self._write_json_atomically(
            self._written_record_path(event_id),
            {
                "event_id": event_id,
                "event_iloc": event_iloc,
                "groups": groups,
                "sources": signature,
                "layout": {group: record["layout_versions"][group] for group in groups.values()},
                "axes": {group: record["axis"][group] for group in groups.values()},
                "labels": labels,
                "own": {ts_mode: details[ts_mode]["own"] for ts_mode in groups},
                "attrs": {group: details[ts_mode]["attrs"] for ts_mode, group in groups.items()},
                "var_attrs": {group: details[ts_mode]["var_attrs"] for ts_mode, group in groups.items()},
                "variables": {
                    ts_mode: sorted(names) for model in verified.values() for ts_mode, names in model.items()
                },
                "cleared": False,
            },
        )
        self._finish_event_clearing(scen, event_id, event_iloc, modes)
        return True

    def _finish_event_clearing(self, scen: TRITONSWMM_scenario, event_id: str, event_iloc: int, modes) -> None:
        """Delete the scenario's series stores of the modes its done record verified, and record the clearing done.

        Called AFTER the event's done record is written, so the record proves the read-back before any byte of the
        source is deleted. A store whose clearing the log records as pending is finished from the record and the store,
        never from the partly deleted source, and a store already recorded as cleared is left alone. The variable names
        come from the record, because after a kill the source can no longer say which variables its slice held.
        """
        if not getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False):
            return
        path = self._written_record_path(event_id)
        body = json.loads(path.read_text(encoding="utf-8"))
        if body.get("cleared"):
            return
        names = body.get("variables", {})
        for model_type, model_modes in self._modes_by_model(modes).items():
            log = scen.get_log(model_type)
            to_clear: dict[str, list[str]] = {}
            for ts_mode, group in model_modes:
                cleared_name, pending_name = self._TIMESERIES_CLEARED_FIELDS[ts_mode]
                cleared_field = getattr(log, cleared_name, None)
                if cleared_field is not None and cleared_field.get():
                    continue
                pending_field = getattr(log, pending_name, None)
                pending = list(pending_field.get() or []) if pending_field is not None else []
                if pending:
                    self._finish_pending_clearing(scen, log, ts_mode, group, event_iloc, pending)
                    continue
                if not names.get(ts_mode):
                    raise ProcessingError(
                        "clear a scenario's consolidated time-series stores",
                        path,
                        f"the done record of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) names "
                        f"no verified variable of its {ts_mode} store, so the store cannot be cleared",
                    )
                to_clear[ts_mode] = list(names[ts_mode])
            if to_clear:
                self._clear_scenario_timeseries(scen, log, to_clear)
        body["cleared"] = True
        self._write_json_atomically(path, body)

    def _label_mismatch(self, store: Path, group: str, ds: xr.Dataset) -> str | None:
        """What of ``ds``'s fixed axes and labels the stored group does not share, or None when they agree.

        A region write carries no coordinate that is not along ``event_iloc`` and the read-back compares data by
        position, so a reordered or re-stepped axis of the same length would be stamped with the labels of the
        event that allocated the group. Every non-event coordinate and every non-event dimension size is compared.
        """
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        for name, coord in ds.coords.items():
            if "event_iloc" in coord.dims:
                continue
            if name not in stored.variables:
                return f"{name} is not stored in the group"
            have = stored[name]
            if have.dims != coord.dims or have.shape != coord.shape:
                return f"{name} is {have.dims} {have.shape} in the group and {coord.dims} {coord.shape} here"
            if not self._arrays_equal(np.asarray(have.values), np.asarray(coord.values)):
                return f"{name} holds other labels or values in the group than here"
        for dim, size in ds.sizes.items():
            if dim != "event_iloc" and int(stored.sizes.get(dim, -1)) != int(size):
                return f"dimension {dim} has length {stored.sizes.get(dim)} in the group and {size} here"
        return None

    def _refuse_changed_labels(self, store: Path, group: str, ds: xr.Dataset, event_iloc: int) -> None:
        """Refuse, before any byte is written or cleared, a slice whose fixed axes or labels differ from the group's."""
        why = self._label_mismatch(store, group, ds)
        if why is not None:
            raise ProcessingError(
                "write an event's time series into an allocated store",
                store,
                f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) does not share the axes "
                f"of {group}: {why}; nothing was written and the source was kept. A store that cannot take this "
                f"event is consolidated by the two passes only with {self._TWO_PASS_SETTING}: true",
            )

    def _event_labels_match(self, store: Path, group: str, ds: xr.Dataset, event_iloc: int) -> bool:
        """Whether the event's id, start and variable-set record read back from the group equal the ones written."""
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        positions = [int(v) for v in stored["event_iloc"].values]
        if event_iloc not in positions:
            return False
        read = stored.isel(event_iloc=positions.index(event_iloc))
        for name in ("event_id", "event_start_datetime", VARIABLE_SET_COORD):
            if name not in ds.coords:
                continue
            if name not in stored.variables:
                return False
            want, got = np.asarray(ds[name].values).reshape(-1)[0], np.asarray(read[name].values).reshape(-1)[0]
            if name == "event_start_datetime":
                if pd.Timestamp(want) != pd.Timestamp(got):
                    return False
            elif str(want) != str(got):
                return False
        return True

    #: Variables whose dimensions (a pollutant axis) cannot be read from a template that lacks them.
    _DIMS_UNKNOWN_VARIABLES = frozenset({"pollutant_conc", "link_pollutant_conc"})

    #: The kind of ``timeseries_selection`` each series mode's stored variables belong to, by the mode's name ending.
    _SELECTION_KIND_BY_MODE_SUFFIX = (
        ("_swmm_node_ts", "swmm_node"),
        ("_swmm_link_ts", "swmm_link"),
        ("_system_ts", "swmm_system"),
        ("_triton_ts", "triton_gridded"),
    )

    def _configured_series_variables(self, scen: TRITONSWMM_scenario, ts_mode: str) -> tuple[str, ...] | None:
        """The variables the configuration lets ``ts_mode``'s store hold, or None for a mode no setting selects.

        The CONFIGURED SET (DR-13), computed from the analysis configuration alone: ``resolve_keep`` of the mode's kind
        and model family over its keep-field, narrowed to ``coupling_exchange_flow`` only with
        ``toggle_coupling_exchange_flow`` on, to the three path-3 variables only with the coupling diagnostics on, to
        the two open-water outfall variables only when the analysis lists a driven-stage outfall, and to
        ``pollutant_conc`` and ``link_pollutant_conc`` only when the SWMM model declares a pollutant (kept when its
        file cannot be read, the larger set). The coupled node store also carries ``is_coupling_node``, which no
        setting drops. The performance and observation modes have no selection and take the template's variables.
        """
        kind = next((k for suffix, k in self._SELECTION_KIND_BY_MODE_SUFFIX if ts_mode.endswith(suffix)), None)
        if kind is None or ts_mode in self._OBSERVATION_SERIES_MODES:
            return None
        from hhemt.process_simulation import expected_coupling_captures
        from hhemt.scenario import ordered_inp_pollutants
        from hhemt.swmm_utils import driven_stage_outfalls
        from hhemt.timeseries_selection import (
            _COUPLING_DIAGNOSTIC_NODE,
            _OPEN_WATER_OUTFALL_NODE,
            keep_setting,
            resolve_keep,
        )

        cfg = self._analysis.cfg_analysis
        family = registry.family_for(self._TIMESERIES_MODE_MODEL[ts_mode])
        names = list(resolve_keep(kind, family, keep_setting(cfg, kind)))
        dropped: set[str] = set()
        if not getattr(cfg, "toggle_coupling_exchange_flow", False):
            dropped.add("coupling_exchange_flow")
        if not any(c.name == "swmm_node_path3" for c in expected_coupling_captures(cfg)):
            dropped.update(_COUPLING_DIAGNOSTIC_NODE)
        if not driven_stage_outfalls(cfg):
            dropped.update(_OPEN_WATER_OUTFALL_NODE)
        if kind in ("swmm_node", "swmm_link"):
            inp = (
                scen.scen_paths.swmm_hydraulics_inp
                if ts_mode.startswith("tritonswmm")
                else scen.scen_paths.swmm_full_inp
            )
            try:
                declares = bool(ordered_inp_pollutants(inp))
            except OSError:
                declares = True
            if not declares:
                dropped.update(self._DIMS_UNKNOWN_VARIABLES)
        names = [n for n in names if n not in dropped]
        if kind == "swmm_node" and ts_mode.startswith("tritonswmm"):
            names.append("is_coupling_node")
        return tuple(dict.fromkeys(names))

    def _base_variable(self, like: xr.Dataset) -> xr.DataArray | None:
        """The time-carrying variable of ``like`` with the fewest dimensions: what a blank variable is laid out on."""
        candidates = [da for da in like.data_vars.values() if "elapsed_s" in da.dims]
        return min(candidates, key=lambda da: da.ndim) if candidates else None

    def _blank_array_spec(self, ts_mode: str, base: xr.DataArray, dtype) -> dict:
        """How to lay out a variable no source has yet: dims, shape (None along ``event_iloc``), chunks and dtype.

        The chunks are the ones ``_ensure_series_variables`` gives an array the two passes create for a later event:
        one event per chunk, and along every other dimension the dask chunk of a gridded (lazy) slice or the whole
        dimension of a loaded one. A type that cannot be missing is held as float64, as ``_nan_array`` holds it.
        """
        np_dtype = np.dtype(dtype)
        if np_dtype.kind not in "mMf":
            np_dtype = np.dtype("float64")
        encoded = base.encoding.get("chunks")
        chunks: list[int] = []
        for i, dim in enumerate(base.dims):
            if dim == "event_iloc":
                chunks.append(1)
            elif self._is_gridded_mode(ts_mode) and base.chunks is not None:
                chunks.append(int(base.chunks[i][0]))
            elif self._is_gridded_mode(ts_mode) and encoded and len(encoded) == base.ndim:
                chunks.append(int(encoded[i]))
            else:
                chunks.append(int(base.shape[i]))
        return {
            "dims": [str(d) for d in base.dims],
            "shape": [None if d == "event_iloc" else int(n) for d, n in zip(base.dims, base.shape, strict=True)],
            "chunks": chunks,
            "dtype": np_dtype.name,
        }

    def _created_specs(
        self,
        store: Path,
        ts_mode: str,
        group: str,
        like: xr.Dataset,
        names: set[str],
        own: set[str],
        model: xr.Dataset | None,
    ) -> dict[str, dict]:
        """The layout of each variable of ``names`` the group is given: a template variable by its own, else blank.

        A variable the template carries is laid out as the template has it (its dims and type); one it lacks (DR-13) is
        float64 on the dims of the group's base time variable. A SOURCE-SHAPED variable (``_DIMS_UNKNOWN_VARIABLES``,
        whose pollutant axis only a source can name) is laid out only from a template that carries it; otherwise it is
        left out of the layout with no refusal, and an event that later carries it fails naming it and the fallback
        setting (``_refuse_unallocated_variables``).
        """
        specs: dict[str, dict] = {}
        base = self._base_variable(like)
        for name in sorted(names):
            if model is not None and name in own and name in model.data_vars:
                specs[name] = self._blank_array_spec(ts_mode, model[name], model[name].dtype)
                continue
            if name in self._DIMS_UNKNOWN_VARIABLES:
                continue
            if base is None:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"{group} is configured to hold {name}, which the template event lacks, and the group has no time "
                    "variable to lay it out on",
                )
            specs[name] = self._blank_array_spec(ts_mode, base, "float64")
        return specs

    def _template_model(
        self,
        store: Path,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        group: str,
        template: int,
        starts: dict[int, "pd.Timestamp"],
        step: float,
        axis: np.ndarray,
        configured: tuple[str, ...] | None,
    ) -> tuple[xr.Dataset, set[str]]:
        """The template event's slice as the two passes would append it first, and the variables its source carries.

        Refuses, naming them, a source variable the configured set does not hold (DR-13): a writer produced a
        variable the set's computation did not predict, and no layout is laid out from such a source.
        """
        raw = self._timeseries_slice(scen, ts_mode, template, starts[template], step, axis)
        own = {str(v) for v in raw.data_vars}
        outside = sorted(own - set(configured)) if configured is not None else []
        if outside:
            raise WriteThroughRefused(
                "allocate the time-series store",
                store,
                f"the template event (event_iloc {template}) carries {outside} in its {ts_mode} store, which the "
                f"analysis configuration does not predict for {group} ({sorted(configured)}); nothing was laid out",
            )
        return self._widen_event_strings(self._join_series_outer(store, group, raw), group), own

    def _refuse_slot_over_cleared_event(
        self,
        store: Path,
        ts_mode: str,
        group: str,
        events: list[int],
        slugs: list[str],
        removed: set[int],
        positions: list[int],
        reason: str,
    ) -> None:
        """Refuse when an event at one of ``positions`` has its ``ts_mode`` source cleared or its clearing pending.

        A cleared slice is the only copy and carries the labels it was written with, so a blank slot, or a relabelled
        one, would be taken for it. Reads the scenario logs only.
        """
        cleared_name, pending_name = self._TIMESERIES_CLEARED_FIELDS[ts_mode]
        for k in positions:
            if events[k] in removed:
                continue
            log = TRITONSWMM_scenario(events[k], self._analysis).get_log(self._TIMESERIES_MODE_MODEL[ts_mode])
            cleared_field, pending_field = getattr(log, cleared_name, None), getattr(log, pending_name, None)
            if (cleared_field is not None and cleared_field.get()) or (
                pending_field is not None and pending_field.get()
            ):
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"{group}: {reason} for scenario {slugs[k]} (event_iloc {events[k]}), whose {ts_mode} store is "
                    "cleared or being cleared, so the slice it holds is the only copy and the new slot or label "
                    "would be taken for it; nothing was written",
                )

    def _first_outside_event_not_final(
        self, prior: dict | None, groups: dict[str, str], events: list[int], outside: list[int], removed: set[int]
    ) -> str | None:
        """The first event of ``outside`` with no final done record under ``prior`` and not removed, or None (DR-17).

        A reprocess DAG covers the events whose outputs are available while the allocation covers every event of
        ``df_sims``: an event outside the DAG will not be written again, so its slice must already be final. Reads
        records and stored labels only. A prior record that is not a finished allocation for these events and groups
        (complete, or withdrawn by a refused re-allocation that changed no group) leaves every outside event
        unproven.
        """
        usable = (
            prior is not None
            and prior.get("state") in ("complete", "withdrawn")
            and prior.get("event_ilocs") == events
            and prior.get("groups") == groups
            and bool(prior.get("layout_versions"))
        )
        if not usable:
            return next((self._event_slug(i) for i in outside if i not in removed), None)
        done = self._done_records(prior)
        stored = self._stored_labels(prior)
        derived: dict[tuple[str, int], str] | None = None

        def wording() -> dict[tuple[str, int], str]:
            nonlocal derived
            if derived is None:
                derived = self._derived_wording(prior, done)
            return derived

        for event_iloc in outside:
            if event_iloc in removed:
                continue
            if not self._event_written(
                prior["event_ids"][events.index(event_iloc)],
                prior,
                final=True,
                stored=stored.get(event_iloc, {}),
                wording=wording,
            ):
                return self._event_slug(event_iloc)
        return None

    def allocate_timeseries_store(
        self, template_event_iloc: int | None = None, scheduled_event_ilocs: list[int] | None = None
    ) -> dict | None:
        """Lay out every series group of the analysis store once, at its final shape over every event of ``df_sims``.

        Each array is allocated with ``compute=False``, so no data block is written: chunk length 1 along
        ``event_iloc`` for every array that carries it, no sharding, the event labels written for every event, and
        string columns at their fixed widths, so no event job ever has to extend an array or widen a column. The
        arrays are the template event's variables plus every other variable of the analysis configuration's CONFIGURED
        SET (DR-13), so a variable a later event carries is already there. Chunk shapes and codecs are the ones the
        two passes give the group when their first event creates it (DR-18). The store is then left without a
        consolidated index and the allocation record written, with one layout version per group
        (``layout_versions``) that changes only when this step creates the group. Everything that can refuse is
        checked for every group before the first write.

        ``template_event_iloc`` names the event whose source stores give a new group its dimensions, coordinates and
        dtypes (default the first of ``df_sims``; the Snakefile passes the event whose process flag the rule waits
        for). ``scheduled_event_ilocs`` names the events the workflow runs (a reprocess runs a subset): every other
        event must already hold a final done record or have been removed, else no layout is written and
        ``WriteThroughRefused`` names the first such event (DR-17). A group the store already holds, whose events are
        the first ones of ``df_sims`` in order, is
        extended in place for the remaining events and for the configured variables it lacks. Raises
        ``WriteThroughRefused``, naming the first mismatched event, for a group holding events in another order, a
        sharded event axis or one chunked longer than 1, a string column narrower than its fixed width, a template
        variable outside the configured set, a removed event with no slice in the group, or a slot added or relabelled
        over an event whose source is cleared (DR-14); the caller then fails the rule, naming
        ``toggle_timeseries_two_pass_fallback``. A record left provisional by an interrupted allocation is
        completed array by array (DR-15), or refused when it names other events than the analysis has. Returns the
        record, or None when the analysis has no mode to write through, and, with that setting on, writes no layout
        and returns None (DR-19).
        """
        from hhemt.scenario_records import event_is_removed

        if self.two_pass_fallback_active():
            return None

        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if store is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")
        prior = self._allocation_record_on_disk()
        record_path = self._status_dir() / self._ALLOCATION_RECORD
        if prior is not None and prior.get("state") == "complete":
            # A complete record is withdrawn while the layout is re-planned, so no event job writes into a layout that
            # is being changed and a refused allocation fails the rule (or, with the fallback setting on, the serial
            # step finishes the store as a mixed one); its layout versions
            # stay on disk, because a refusal changes no group and every done record is bound to them. A provisional
            # record is the durable plan of a layout part-way laid down and stays until the complete record replaces it.
            self._write_json_atomically(record_path, {**prior, "state": "withdrawn"})
        events = [int(i) for i in self._analysis.df_sims.index]
        slugs = [self._event_slug(i) for i in events]
        template = events[0] if template_event_iloc is None else int(template_event_iloc)
        scen = TRITONSWMM_scenario(template, self._analysis)
        modes = self._write_through_modes(scen)
        if not modes:
            return None
        if prior is not None and prior.get("state") == "provisional":
            return self._resume_allocation(prior, scen, modes, events, slugs)
        analysis_dir = self._analysis.analysis_paths.analysis_dir
        removed = {i for i, slug in zip(events, slugs, strict=True) if event_is_removed(analysis_dir, slug)}
        if template in removed:
            raise WriteThroughRefused(
                "allocate the time-series store", store, f"the template event_iloc {template} was removed"
            )
        if scheduled_event_ilocs is not None:
            scheduled = {int(i) for i in scheduled_event_ilocs}
            outside = [i for i in events if i not in scheduled]
            first = (
                self._first_outside_event_not_final(prior, dict(modes), events, outside, removed) if outside else None
            )
            if first is not None:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"scenario {first} is outside the events this workflow runs and holds no final done record, and "
                    "its "
                    "directory was not removed, so its slice is not in the store and nothing it needs can be written "
                    "through; no layout was written",
                )
        starts, axes = self._mode_axes(modes, store)
        versions = (prior or {}).get("layout_versions", {})
        created_before = (prior or {}).get("created_variables", {})
        built = {
            ts_mode: self._plan_allocation(
                store,
                scen,
                ts_mode,
                group,
                events,
                slugs,
                removed,
                starts,
                template,
                *axes[ts_mode],
                versions.get(group),
            )
            for ts_mode, group in modes
        }
        plans = {group: built[ts_mode][0] for ts_mode, group in modes}
        record = {
            "event_ilocs": events,
            "event_ids": slugs,
            "starts": {str(i): starts[i].isoformat() for i in events if i not in removed},
            "groups": dict(modes),
            "axes": {mode: {"step": float(step), "n_steps": int(len(axis))} for mode, (step, axis) in axes.items()},
            "template_event_iloc": template,
            "layout_versions": {group: plan["version"] for group, plan in plans.items()},
            "axis": {
                group: {"step": float(axes[ts_mode][0]), "length": plans[group]["axis_length"]}
                for ts_mode, group in modes
            },
            "created_variables": {
                group: sorted(
                    set([] if plan["action"] == "create" else created_before.get(group, [])) | set(plan["created"])
                )
                for group, plan in plans.items()
            },
        }
        provisional = {**record, "state": "provisional", "plan": plans}
        self._write_json_atomically(record_path, provisional)
        self._apply_allocation(store, provisional, {ts_mode: (ds, enc) for ts_mode, (_p, ds, enc) in built.items()})
        return self._complete_allocation(store, record)

    def _resume_allocation(
        self, prior: dict, scen: TRITONSWMM_scenario, modes: list[tuple[str, str]], events: list[int], slugs: list[str]
    ) -> dict:
        """Complete the layout a provisional record plans, array by array, or refuse (DR-15).

        The record's plan, not the store, says what was being laid down: a half-extended group does not open as one
        group, so nothing is read from it. Each array is resized to the planned length when it is still at the old one
        and refused at any other length; every planned label is written again and read back; the record is marked
        complete only when every label equals the plan. A group the plan creates holds no event data (no job may write
        before the record is complete), so it is laid out afresh.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if prior.get("event_ilocs") != events or prior.get("event_ids") != slugs or prior.get("groups") != dict(modes):
            raise WriteThroughRefused(
                "allocate the time-series store",
                store,
                "a provisional allocation record plans a layout for other events or groups than the analysis has now "
                f"(record: {len(prior.get('event_ilocs', []))} events, {sorted(prior.get('groups', {}))}; analysis: "
                f"{len(events)} events, {sorted(dict(modes))}); the layout it began is neither completed nor replaced",
            )
        starts, axes = self._mode_axes(modes, store)
        template = int(prior["template_event_iloc"])
        built: dict[str, tuple[xr.Dataset | None, dict | None]] = {}
        for ts_mode, group in modes:
            plan = prior["plan"][group]
            if plan["action"] != "create":
                continue
            model, _own = self._template_model(
                store,
                scen,
                ts_mode,
                group,
                template,
                starts,
                *axes[ts_mode],
                self._configured_series_variables(scen, ts_mode),
            )
            built[ts_mode] = self._allocation_dataset(
                model, events, slugs, [starts[e] for e in events], plan["created"]
            )
        self._apply_allocation(store, prior, built)
        return self._complete_allocation(store, {k: v for k, v in prior.items() if k not in ("state", "plan")})

    def _apply_allocation(self, store: Path, record: dict, built: dict[str, tuple]) -> None:
        """Lay out every group of the provisional ``record``'s plan, verify its labels, and leave the store unindexed.

        Idempotent: a group the plan creates is removed and laid out again, a group it extends is completed array by
        array (``_extend_group``), and every planned label is written whatever the array's length was.
        """
        from hhemt.du_sentinels import delete_and_account

        with deferred_consolidation(store, rebuild_index=False):
            for ts_mode, group in record["groups"].items():
                plan = record["plan"][group]
                if plan["action"] == "create":
                    ds, encoding = built[ts_mode]
                    if (Path(store) / group).exists():
                        delete_and_account(
                            [Path(store) / group],
                            scope_dir=self._analysis.analysis_paths.analysis_dir,
                            scope="analysis",
                        )
                    append_zarr(ds, store, group=group, consolidate=False, mode="a", compute=False, encoding=encoding)
                elif plan["action"] == "extend":
                    self._extend_group(store, group, plan)
                self._verify_group_labels(store, group, plan)
                if is_surface_group(group):
                    self._stamp_surface_group(store, group, self._common_grid_id())

    def _complete_allocation(self, store: Path, record: dict) -> dict:
        """Check the laid-out groups, remove the done records the layout voids, and write the record complete."""
        record_path = self._status_dir() / self._ALLOCATION_RECORD
        for group in record["groups"].values():
            self._refuse_unfit_layout(store, group)
        stored = self._stored_labels(record)
        derived: dict[tuple[str, int], str] | None = None

        def wording() -> dict[tuple[str, int], str]:
            nonlocal derived
            if derived is None:
                derived = self._derived_wording(record, self._done_records(record))
            return derived

        for stale in self._status_dir().glob(self._WRITTEN_RECORD.format(event_id="*")):
            try:
                body = json.loads(stale.read_text(encoding="utf-8"))
                kept = self._event_written(
                    body["event_id"],
                    record,
                    stored=stored.get(int(body["event_iloc"]), {}),
                    wording=wording,
                )
            except (OSError, ValueError, KeyError, TypeError):
                kept = False
            if not kept:
                stale.unlink(missing_ok=True)  # EXEMPT-DU: status-flag
        complete = {**record, "state": "complete"}
        self._write_json_atomically(record_path, complete)
        return complete

    def _extend_group(self, store: Path, group: str, plan: dict) -> None:
        """Give an existing group its planned extension: missing arrays, the new length of every array, the labels.

        Array by array and in this order, so a kill between two steps leaves a state ``_resume_allocation`` can finish:
        (1) each planned array the group lacks is created at the length the group has now; (2) each array that carries
        ``event_iloc`` is resized to the planned length (a metadata write, no data); (3) the planned labels are written
        into the new region and any relabelled start into its slot.
        """
        import zarr

        with deferred_consolidation(store, require_outer=True):
            root = zarr.open_group(str(store), mode="r+", path=group)
            missing = {name: spec for name, spec in plan["created"].items() if name not in root}
            if missing:
                self._create_blank_arrays(store, group, missing, int(plan["old_events"]))
            for name in [*plan["arrays"], *plan["created"]]:
                self._resize_event_array(store, group, name, int(plan["old_events"]), int(plan["target_events"]))
            self._write_planned_labels(store, group, plan)

    def _create_blank_arrays(self, store: Path, group: str, specs: dict[str, dict], events: int) -> None:
        """Create each array of ``specs`` in ``group`` at ``events`` events, holding no data block."""
        arrays: dict = {}
        encoding: dict = {}
        for name, spec in specs.items():
            shape = tuple(events if n is None else int(n) for n in spec["shape"])
            chunks = tuple(int(c) for c in spec["chunks"])
            arrays[name] = (spec["dims"], self._nan_array(shape, np.dtype(spec["dtype"]), chunks))
            encoding[name] = {"chunks": chunks}
        with deferred_consolidation(store, require_outer=True):
            append_zarr(
                xr.Dataset(arrays), store, group=group, consolidate=False, mode="a", encoding=encoding, compute=False
            )

    @staticmethod
    def _resize_event_array(store: Path, group: str, name: str, old: int, target: int) -> None:
        """Resize ``group/name`` along ``event_iloc`` from ``old`` to ``target`` events; refuse any other length."""
        import zarr

        with deferred_consolidation(store, require_outer=True):
            array = zarr.open_group(str(store), mode="r+", path=group)[name]
            axis = list(array.metadata.dimension_names).index("event_iloc")
            length = int(array.shape[axis])
            if length == target:
                return
            if length != old:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"{group}/{name} holds {length} event(s), which is neither the {old} the allocation began from nor "
                    f"the {target} it plans; the interrupted layout cannot be completed",
                )
            shape = list(array.shape)
            shape[axis] = target
            array.resize(tuple(shape))

    def _write_planned_labels(self, store: Path, group: str, plan: dict) -> None:
        """Write every planned label of the new events, and every relabelled start, into ``group`` by region.

        ``event_id`` and ``event_start_datetime`` go through a region write of xarray, which encodes the time as the
        store holds it; the ``event_iloc`` index coordinate is not a region write's to make (xarray drops an index
        coordinate of the region's own dimension), so it is written to its array directly.
        """
        import zarr

        with deferred_consolidation(store, require_outer=True):
            root = zarr.open_group(str(store), mode="r+", path=group)
            old, target = int(plan["old_events"]), int(plan["target_events"])
            if target > old:
                labels = plan["labels"]
                root["event_iloc"][old:target] = np.asarray(labels["event_iloc"], dtype=root["event_iloc"].dtype)
                ds = xr.Dataset(
                    coords={
                        "event_id": ("event_iloc", np.asarray(labels["event_id"], dtype=root["event_id"].dtype)),
                        "event_start_datetime": (
                            "event_iloc",
                            np.array(
                                [pd.Timestamp(s).to_datetime64() for s in labels["event_start_datetime"]],
                                dtype="datetime64[ns]",
                            ),
                        ),
                    }
                )
                self._write_event_region(ds, store, group, {"event_iloc": slice(old, target)}, False)
            for position, new in plan["relabel"].items():
                ds = xr.Dataset(
                    coords={
                        "event_start_datetime": (
                            "event_iloc",
                            np.array([pd.Timestamp(new["start"]).to_datetime64()], dtype="datetime64[ns]"),
                        ),
                    }
                )
                self._write_event_region(
                    ds, store, group, {"event_iloc": slice(int(position), int(position) + 1)}, False
                )

    def _verify_group_labels(self, store: Path, group: str, plan: dict) -> None:
        """Read the planned labels back from ``group`` and refuse unless every one equals the plan."""
        if plan["action"] == "none":
            return
        stored = open_store(store, group=group, kind="zarr", prefer_index=False, chunks=None)
        first = 0 if plan["action"] == "create" else int(plan["old_events"])
        want = plan["labels"]
        n = len(want["event_iloc"])
        got = {
            "event_iloc": [int(v) for v in np.asarray(stored["event_iloc"].values)[first : first + n]],
            "event_id": [str(v) for v in np.asarray(stored["event_id"].values)[first : first + n]],
            "event_start_datetime": [
                pd.Timestamp(v).isoformat()
                for v in np.asarray(stored["event_start_datetime"].values)[first : first + n]
            ],
        }
        wrong = [name for name in got if got[name] != list(want[name])]
        for position, new in plan["relabel"].items():
            if (
                pd.Timestamp(np.asarray(stored["event_start_datetime"].values)[int(position)]).isoformat()
                != pd.Timestamp(new["start"]).isoformat()
            ):
                wrong.append(f"event_start_datetime of position {position}")
        if wrong:
            raise ProcessingError(
                "complete the allocation of the time-series store",
                store,
                f"{group} holds other {', '.join(wrong)} than the plan; the allocation record stays provisional",
            )

    def _refuse_unfit_layout(self, store: Path, group: str) -> None:
        """Refuse a group whose event axis is sharded or chunked longer than 1.

        One chunk file per event along ``event_iloc`` for every array that carries it is what lets writers of
        different events share no file; a group that packs several events into one file would have two jobs rewrite
        the same one.
        """
        import zarr

        for name, array in zarr.open_group(str(store), mode="r", path=group).arrays():
            dims = getattr(array.metadata, "dimension_names", None) or array.attrs.get("_ARRAY_DIMENSIONS") or ()
            if "event_iloc" not in dims:
                continue
            sharded = getattr(array, "shards", None) is not None
            length = int(array.chunks[list(dims).index("event_iloc")])
            if sharded or length != 1:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"{group}/{name} packs more than one event into one file ({'sharded' if sharded else ''} "
                    f"event_iloc chunk length {length}); a chunk length of 1 and no sharding are required",
                )

    def _plan_allocation(
        self,
        store: Path,
        scen: TRITONSWMM_scenario,
        ts_mode: str,
        group: str,
        events: list[int],
        slugs: list[str],
        removed: set[int],
        starts: dict[int, "pd.Timestamp"],
        template: int,
        step: float,
        axis: np.ndarray,
        version: str | None,
    ) -> tuple[dict, xr.Dataset | None, dict | None]:
        """What to write to allocate ``group``: ``(plan, dataset, encoding)``, refusing before anything is written.

        ``plan`` is JSON: ``action`` is ``"create"`` (the group does not exist), ``"extend"`` (it holds the first
        events of ``events`` and gains the rest, and any configured variable it lacks) or ``"none"``; ``version`` the
        group's layout version (kept when the group exists, new when it is created); ``labels`` the labels of the events
        the plan adds; ``relabel`` the held events whose start changed, whose source is not cleared; ``created`` the
        layout of every array added; ``arrays`` the arrays of an extended group that carry ``event_iloc``;
        ``axis_length`` the group's ``elapsed_s`` length. ``dataset`` and ``encoding`` are only for a created group.
        Refuses, for a slot added or relabelled over an event whose source is cleared or being cleared (DR-14), for a
        group in another event order, an unfit layout, a narrow string column, a removed event with no slice, a
        template variable outside the configured set, and a template whose fixed axes differ from the group's.
        """
        state = self._timeseries_group_state(store, group)
        held = [] if state is None else state[1]
        stored = None
        relabel: dict[str, dict] = {}
        if state is not None:
            stored = open_store(store, group=group, kind="zarr", prefer_index=False, chunks=None)
            stored_ids = [str(v) for v in stored["event_id"].values] if "event_id" in stored.coords else []
            for k, event_iloc in enumerate(held):
                if k >= len(events) or event_iloc != events[k] or (stored_ids and stored_ids[k] != slugs[k]):
                    named = slugs[k] if k < len(events) else f"event_iloc {event_iloc}"
                    raise WriteThroughRefused(
                        "allocate the time-series store",
                        store,
                        f"{group} holds event_iloc {event_iloc} (event_id {stored_ids[k] if stored_ids else '?'}) at "
                        f"position {k}, where the analysis has {named}; the first mismatched event is {named}, and a "
                        "store in another event order cannot be extended in place",
                    )
            self._refuse_unfit_layout(store, group)
            for name in self._event_string_columns(stored):
                floor = self._string_floor(name, name in stored.coords)
                if int(stored[name].dtype.itemsize // 4) < floor:
                    raise WriteThroughRefused(
                        "allocate the time-series store",
                        store,
                        f"{group}/{name} is narrower than its fixed width {floor}, and widening it in place is a "
                        "metadata write no concurrent job may make",
                    )
            if "event_start_datetime" in stored.variables:
                held_starts = np.asarray(stored["event_start_datetime"].values)
                for k, event_iloc in enumerate(held):
                    if event_iloc not in removed and pd.Timestamp(held_starts[k]) != starts[event_iloc]:
                        relabel[str(k)] = {"event_iloc": int(event_iloc), "start": starts[event_iloc].isoformat()}
        new = list(range(len(held), len(events)))
        for k in new:
            if events[k] in removed:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"scenario {slugs[k]} (event_iloc {events[k]}) was removed and {group} holds no slice for it",
                )
        self._refuse_slot_over_cleared_event(
            store, ts_mode, group, events, slugs, removed, new, "a new slot would be laid out"
        )
        self._refuse_slot_over_cleared_event(
            store, ts_mode, group, events, slugs, removed, [int(k) for k in relabel], "its start changed"
        )
        configured = self._configured_series_variables(scen, ts_mode)
        template_path = getattr(scen.scen_paths, self._TIMESERIES_MODE_CONFIG[ts_mode])
        model, own = None, set()
        if template_path is None or not Path(template_path).exists():
            # The template's source was cleared by its own job. A group the store already holds is laid out from its
            # stored metadata then; one it does not hold has no schema left to be laid out from.
            if stored is None:
                raise WriteThroughRefused(
                    "allocate the time-series store",
                    store,
                    f"{group} is not laid out and the template event's source is gone, so there is no schema left",
                )
        else:
            model, own = self._template_model(store, scen, ts_mode, group, template, starts, step, axis, configured)
            if stored is not None:
                why = self._label_mismatch(store, group, model)
                if why is not None:
                    if why.startswith("elapsed_s"):
                        self._refuse_slot_over_cleared_event(
                            store,
                            ts_mode,
                            group,
                            events,
                            slugs,
                            removed,
                            list(range(len(held))),
                            f"its stored elapsed_s axis differs from the one computed now ({why})",
                        )
                    raise WriteThroughRefused(
                        "allocate the time-series store",
                        store,
                        f"the template event's fixed axes do not match the ones {group} was laid out with: {why}",
                    )
                if VARIABLE_SET_COORD in model.coords and VARIABLE_SET_COORD not in stored.variables:
                    raise WriteThroughRefused(
                        "allocate the time-series store",
                        store,
                        f"the events carry a {VARIABLE_SET_COORD} record that {group} lacks, and an array cannot be "
                        "added to an unindexed store by a concurrent job",
                    )
        like = model if stored is None else stored.isel(event_iloc=slice(0, 1))
        have = set() if stored is None else {str(v) for v in stored.data_vars}
        wanted = own | (set(configured) if configured is not None else set())
        # The layout creates an array for every wanted name, so the vocabulary gate (DR-8) runs on those names here,
        # in the planning step that refuses before the first write of any group.
        self._refuse_unknown_variables(xr.Dataset({name: 0 for name in sorted(wanted)}), group)
        if stored is not None and is_surface_group(group):
            self._check_surface_for_write(zarr_root_attrs(Path(store) / group), self._common_grid_id(), group)
        missing = {n for n in wanted - have if not (stored is None and n in own)}
        created = self._created_specs(store, ts_mode, group, like, missing, own, model)
        arrays: list[str] = []
        if stored is not None:
            import zarr

            arrays = [
                name
                for name, array in zarr.open_group(str(store), mode="r", path=group).arrays()
                if "event_iloc" in (getattr(array.metadata, "dimension_names", None) or ())
            ]
        if stored is not None:
            self._refuse_unrepresentable_starts(
                store,
                group,
                [starts[events[k]] for k in new] + [pd.Timestamp(r["start"]) for r in relabel.values()],
            )
        action = "create" if stored is None else ("extend" if (new or created or relabel) else "none")
        plan = {
            "action": action,
            "old_events": len(held),
            "target_events": len(events),
            "version": uuid.uuid4().hex if stored is None else (version or uuid.uuid4().hex),
            "created": created,
            "relabel": relabel,
            "arrays": arrays,
            "axis_length": int(like.sizes["elapsed_s"]) if "elapsed_s" in like.sizes else None,
            "labels": {
                "event_iloc": [int(events[k]) for k in new],
                "event_id": [slugs[k] for k in new],
                "event_start_datetime": [starts[events[k]].isoformat() for k in new],
            },
        }
        if stored is not None:
            return plan, None, None
        ds, encoding = self._allocation_dataset(
            model, [events[k] for k in new], [slugs[k] for k in new], [starts[events[k]] for k in new], created
        )
        return plan, ds, encoding

    @staticmethod
    def _refuse_unrepresentable_starts(store: Path, group: str, new_starts: list["pd.Timestamp"]) -> None:
        """Refuse starts the stored ``event_start_datetime`` array cannot hold in its own time unit.

        A time stored as integer days since a date keeps no hour: a start written into it would read back as another
        one. The label is then neither written nor accepted as written: the allocation refuses, naming the setting.
        """
        import zarr

        if not new_starts:
            return
        array = zarr.open_group(str(store), mode="r", path=group)["event_start_datetime"]
        units = array.attrs.get("units")
        if units is None:
            return
        values = np.array([s.to_datetime64() for s in new_starts], dtype="datetime64[ns]")
        calendar = array.attrs.get("calendar", "proleptic_gregorian")
        encoded, _units, _calendar = xr.coding.times.encode_cf_datetime(values, units, calendar, dtype=array.dtype)
        if not np.array_equal(xr.coding.times.decode_cf_datetime(encoded, units, calendar), values):
            raise WriteThroughRefused(
                "allocate the time-series store",
                store,
                f"{group}/event_start_datetime is stored as {array.dtype} {units!r}, which cannot hold the start(s) "
                f"{[s.isoformat() for s in new_starts]} exactly; the labels would read back as other starts",
            )

    @staticmethod
    def _first_append_chunks(model: xr.Dataset) -> dict[str, tuple[int, ...]]:
        """The chunk shape of every array the first append of ``model`` creates, by the function the two passes use.

        ``model`` is written, without computing any data, to an in-memory zarr store through ``to_zarr`` exactly as
        ``consolidate_timeseries`` writes the slice that creates a group; the chunks read back are the ones that
        append gets (a lazy variable by its dask chunks, a loaded one by xarray and zarr's own choice), so the
        allocation takes no rule of its own (DR-18).
        """
        import zarr
        from zarr.storage import MemoryStore

        memory = MemoryStore()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            append_zarr(model, memory, group=None, mode="w", compute=False)
        return {name: tuple(int(c) for c in array.chunks) for name, array in zarr.open_group(memory, mode="r").arrays()}

    @staticmethod
    def _allocation_dataset(
        model: xr.Dataset,
        events: list[int],
        slugs: list[str],
        starts: list["pd.Timestamp"],
        created: dict[str, dict] | None = None,
    ) -> tuple[xr.Dataset, dict]:
        """A Dataset of the shape ``model`` (one event) has over ``events``, every array lazily empty, and its encoding.

        Chunk length 1 along ``event_iloc`` for every array that carries it; every other chunk is the one the first
        append of ``model`` gets (``_first_append_chunks``, DR-18), so an event's region is exactly the chunks the
        two-pass append writes. ``created`` adds the arrays of those specs (the configured variables the template
        lacks) as float64 NaN on their own dims and chunks. Arrays are lazy NaN (a zero or empty string for a type that
        cannot be missing) so ``compute=False`` writes no data block. The event labels are real: ``event_iloc``,
        ``event_id`` and ``event_start_datetime`` for every event, and an empty record for any other label.
        """
        import dask.array as dsa

        cls = TRITONSWMM_analysis_post_processing
        n = len(events)
        trial = cls._first_append_chunks(model)
        chunks_of: dict[str, tuple[int, ...]] = {}

        def empty(dims, sizes, dtype, chunks):
            shape = tuple(n if d == "event_iloc" else sizes[d] for d in dims)
            kind = np.dtype(dtype).kind
            if kind in "fc":
                fill = np.nan
            elif kind in "mM":
                fill = np.array("NaT", dtype=dtype)
            else:
                fill = np.zeros((), dtype=dtype)[()]
            return dsa.full(
                shape,
                fill,
                dtype=dtype,
                chunks=tuple(min(int(c), s) if s else 1 for c, s in zip(chunks, shape, strict=True)),
            )

        data = {}
        for name, da in model.data_vars.items():
            if "event_iloc" not in da.dims:
                raise ProcessingError(
                    "allocate the time-series store", None, f"variable {name} has no event_iloc dimension"
                )
            chunks_of[str(name)] = trial[str(name)]
            data[name] = (da.dims, empty(da.dims, da.sizes, da.dtype, chunks_of[str(name)]), da.attrs)
        for name, spec in (created or {}).items():
            sizes = dict(zip(spec["dims"], [1 if s is None else s for s in spec["shape"]], strict=True))
            chunks_of[str(name)] = tuple(int(c) for c in spec["chunks"])
            data[name] = (
                tuple(spec["dims"]),
                empty(spec["dims"], sizes, np.dtype(spec["dtype"]), chunks_of[str(name)]),
            )
        coords: dict = {}
        for name, coord in model.coords.items():
            if "event_iloc" not in coord.dims:
                coords[name] = (coord.dims, np.asarray(coord.values), coord.attrs)
        labels = {
            "event_iloc": np.asarray(events, dtype=model["event_iloc"].dtype),
            "event_id": np.asarray(slugs, dtype=model["event_id"].dtype),
            "event_start_datetime": np.array([s.to_datetime64() for s in starts], dtype="datetime64[ns]"),
        }
        for name, coord in model.coords.items():
            if "event_iloc" not in coord.dims:
                continue
            if name in labels:
                values = labels[name]
            elif coord.dtype.kind in "mM":
                values = np.full(n, np.array("NaT", dtype=coord.dtype))
            elif coord.dtype.kind in "fc":
                values = np.full(n, np.nan, dtype=coord.dtype)
            else:
                values = np.zeros(n, dtype=coord.dtype)
            coords[name] = (coord.dims, values, coord.attrs)
            chunks_of[str(name)] = trial[str(name)]
        ds = xr.Dataset(data, coords=coords, attrs=model.attrs)
        encoding: dict[str, dict] = {}
        for name, da in model.variables.items():
            if str(name) not in chunks_of:
                continue
            # Every encoding key the model variable carries (its codec, fill value, dtype), so the group metadata
            # matches what an append of the same slice writes; the chunking is the one computed above. The
            # coordinate list stays on the variable, where the zarr backend reads it, so the group attributes and
            # the per-variable attributes come out as the append would write them.
            entry = {key: value for key, value in da.encoding.items() if key != "coordinates"}
            entry["chunks"] = chunks_of[str(name)]
            encoding[str(name)] = entry
            if "coordinates" in da.encoding:
                ds[str(name)].encoding["coordinates"] = da.encoding["coordinates"]
        for name in created or {}:
            encoding[str(name)] = {"chunks": chunks_of[str(name)]}
        return ds, encoding

    # ------------------------------------------------------------------------------------------------
    # The SWMM hydrology groups: `swmm_node_hydro` (series and summary) and `swmm_subcatchment_hydro` (summary)
    # ------------------------------------------------------------------------------------------------

    def _hydrology_family(self) -> str | None:
        """The ONE family that holds the hydrology groups, or None when the hydrology model does not run.

        The hydrology model is family-independent (it feeds TRITON's inflow in both the coupled and the TRITON-only
        family), so its results live under one home: the enabled COUPLED family when one runs, else an enabled
        surface-reading family, else the remaining one. Stored twice would be a duplicate of one result. The
        preference is read from the descriptors, so no family is spelled here.
        """
        if not bool(getattr(self._analysis._system.cfg_system, "toggle_use_swmm_for_hydrology", False)):
            return None
        enabled = set(self._analysis._get_enabled_model_types())
        # The hydrology model is written and run only when the runoff stage names it; the same predicate the stage
        # reads, not a second copy of it (``runoff.runoff_sources_for`` reads only ``_system``). With no hydrology run
        # there is no capture to consolidate, so there is no hydrology group and no family to hold one.
        from types import SimpleNamespace

        from hhemt import runoff

        stage = SimpleNamespace(
            _system=SimpleNamespace(
                cfg_system=self._analysis._system.cfg_system, enabled_adapter_keys=tuple(sorted(enabled))
            )
        )
        if not any(isinstance(source, runoff.SWMMHydrologyRunoff) for source in runoff.runoff_sources_for(stage)):
            return None
        candidates = [key for key in registry.keys() if key in enabled]
        if not candidates:
            return None

        def _rank(key: str) -> tuple[int, int]:
            descriptor = registry.descriptor(key)
            if descriptor.is_coupled:
                return (0, registry.keys().index(key))
            if descriptor.accepts_input(base.ScenarioInput.SURFACE_PRODUCTS):
                return (1, registry.keys().index(key))
            return (2, registry.keys().index(key))

        return registry.family_for(min(candidates, key=_rank))

    @staticmethod
    def _hydrology_groups(family: str) -> tuple[str, str, str]:
        """The three group paths: the inflow series, the node summary and the subcatchment summary."""
        return (
            f"{family}/swmm_node_hydro/timeseries",
            f"{family}/swmm_node_hydro/summary",
            f"{family}/swmm_subcatchment_hydro/summary",
        )

    def hydrology_slice_available(self, event_iloc: int, scen: TRITONSWMM_scenario) -> bool:
        """Whether the scenario's log records its inflow capture as consolidated AND the tree holds its slice.

        The third rebuild source of the TRITON inflow hydrographs: a recorded consolidation means every
        slice was read back equal before the capture was cleared, and the tree check confirms the slice is still
        there, so a rebuild never reads a group that lost the event.
        """
        field = getattr(scen.log, HYDROLOGY_CLEARING_FIELD, None)
        record = parse_summary_clearing_record(None if field is None else field.get())
        family = self._hydrology_family()
        if record is None or family is None or self._HYDROLOGY_INFLOW_STEM not in record["stems"]:
            return False
        store, prefix = self._summary_tree_location()
        if not Path(store).is_dir():
            return False
        state = self._timeseries_group_state(store, prefix + self._hydrology_groups(family)[0])
        return state is not None and int(event_iloc) in state[1]

    def hydrology_event_inflow_from_tree(self, event_iloc: int) -> tuple[list[str], np.ndarray, np.ndarray]:
        """One event's per-node inflow from ``swmm_node_hydro/timeseries``: ``(node_ids, inflow, times_hr)``.

        ``inflow`` is ``(node, step)`` in m3 s-1 over the event's OWN steps: the group pads every event with NaN to
        its longest, and ``inflow`` is never NaN inside an event (the capture covers every node, zeros included),
        so the first NaN along the axis ends the event. ``times_hr`` is the group's ``elapsed_s`` over those
        steps, shifted to start at 0 and divided by 3600, which is the time column the capture and
        ``tseries.hyg`` carry (hour 0 at the event's first output period). Raises ``FileNotFoundError`` naming the
        scenario when the tree, the group or the event is absent, since the slice is then the only copy.
        """
        family = self._hydrology_family()
        slug = self._event_slug(event_iloc)
        if family is None:
            raise FileNotFoundError(f"Scenario {slug}: the analysis has no hydrology groups")
        store, prefix = self._summary_tree_location()
        group = prefix + self._hydrology_groups(family)[0]
        state = self._timeseries_group_state(store, group) if Path(store).is_dir() else None
        if state is None or int(event_iloc) not in state[1]:
            raise FileNotFoundError(
                f"Scenario {slug} (event_iloc {event_iloc}): {group} of {store} does not hold its inflow slice"
            )
        stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
        positions = [int(v) for v in stored["event_iloc"].values]
        piece = stored.isel(event_iloc=positions.index(int(event_iloc)))
        inflow = np.asarray(piece["inflow"].transpose("node_id", "elapsed_s").values, dtype="float64")
        padding = np.isnan(inflow).any(axis=0)
        n = int(np.argmax(padding)) if bool(padding.any()) else inflow.shape[1]
        elapsed = np.asarray(piece["elapsed_s"].values, dtype="float64")[:n]
        return [str(v) for v in piece["node_id"].values], inflow[:, :n], (elapsed - elapsed[0]) / 3600.0

    def _hydrology_capture(self, scen: TRITONSWMM_scenario, event_iloc: int) -> xr.Dataset:
        """The scenario's per-node inflow capture, loaded, on ``node_id`` and ``timestep``, without ``event_iloc``.

        Read from ``processed/hydrology_inflow_summary.zarr`` while it exists; otherwise rebuilt IN MEMORY from
        ``hydro.out`` (an older scenario that never wrote one), and otherwise refused naming the scenario. The
        rebuilt Dataset is not written anywhere: a store written here would be one more copy of the data being
        consolidated.
        """
        from hhemt.swmm_runoff_modeling import (
            _capture_openable,
            hydrology_capture_path,
            rebuild_node_inflow_capture_from_hydro_out,
        )

        path = hydrology_capture_path(scen)
        if _capture_openable(path):
            ds = xr.open_zarr(path, consolidated=zarr_store_has_index(path), chunks=None, decode_timedelta=False).load()
        else:
            ds = rebuild_node_inflow_capture_from_hydro_out(scen)
        return ds.isel(event_iloc=0, drop=True) if "event_iloc" in ds.dims else ds

    def _hydrology_population(
        self, store: Path, group: str, events: list[int], first_capture
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """The fixed ``node_id`` axis of the inflow group and the DEM coordinates of each node.

        Three sources, in order. The stored group's own axis when the group exists (the axis never changes after
        the first append). Otherwise the hydrology model's non-outfall nodes, read from the first event whose
        ``hydro.inp`` is still on disk through the same node-to-DEM-gridcell table the hydrograph builder
        uses. Otherwise the nodes of the captures of every event, which is the whole population for a capture
        written by this version (it covers every node) and the union of the positive-inflow nodes for one
        written before, which is why it is the last resort.
        """
        state = self._timeseries_group_state(store, group)
        if state is not None:
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            return (
                [str(v) for v in stored["node_id"].values],
                np.asarray(stored["dem_x_coord"].values),
                np.asarray(stored["dem_y_coord"].values),
            )
        from hhemt.scenario import return_df_of_nodes_grouped_by_DEM_gridcell

        for event_iloc in events:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            inp = Path(scen.scen_paths.swmm_hydro_inp)
            if inp.exists():
                df, outfalls = return_df_of_nodes_grouped_by_DEM_gridcell(
                    inp, self._analysis._system.sys_paths.dem_processed
                )
                df = df[~df["node_key"].isin(outfalls)].sort_values("node_key")
                return (
                    [str(v) for v in df["node_key"]],
                    df["dem_x_coord"].to_numpy(),
                    df["dem_y_coord"].to_numpy(),
                )
        coords: dict[str, tuple[float, float]] = {}
        for event_iloc in events:
            cap = first_capture(event_iloc)
            for i, node in enumerate(cap["node_id"].values):
                coords.setdefault(str(node), (float(cap["dem_x_coord"].values[i]), float(cap["dem_y_coord"].values[i])))
        ids = sorted(coords)
        return ids, np.asarray([coords[n][0] for n in ids]), np.asarray([coords[n][1] for n in ids])

    def _hydrology_subcatchment_axis(self, store: Path, group: str, events: list[int], capture_of) -> list[str]:
        """The fixed ``subcatchment_id`` axis: the group's own, else the subcatchments ``hydro.inp`` declares.

        The declared set is every ``[SUBCATCHMENTS]`` row of the first ``hydro.inp`` still on disk with a nonzero
        area (SWMM prints no row for a zero-area subcatchment, so a zero-area one could only ever be NaN). When no
        ``hydro.inp`` remains, the ids of the first capture in event order, then those later captures add.
        """
        state = self._timeseries_group_state(store, group)
        if state is not None:
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            return [str(v) for v in stored["subcatchment_id"].values]
        for event_iloc in events:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            names = self._declared_subcatchments(Path(scen.scen_paths.swmm_hydro_inp))
            if names:
                return names
        ids: list[str] = []
        for event_iloc in events:
            cap = capture_of(event_iloc)
            if cap is not None and "subcatchment_id" in cap.coords:
                ids.extend(str(v) for v in cap["subcatchment_id"].values if str(v) not in ids)
        return ids

    @staticmethod
    def _declared_subcatchments(inp_path: Path) -> list[str]:
        """The names of the ``[SUBCATCHMENTS]`` rows of ``inp_path`` with a nonzero area, in file order; [] if none."""
        if not inp_path.exists():
            return []
        names: list[str] = []
        in_section = False
        for line in inp_path.read_text(encoding="latin-1").splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                in_section = stripped.upper().startswith("[SUBCATCHMENT")
                continue
            if not in_section or not stripped or stripped.startswith(";"):
                continue
            tokens = stripped.split()
            try:
                if len(tokens) >= 4 and float(tokens[3]) != 0.0:
                    names.append(tokens[0])
            except ValueError:
                continue
        return names

    def _hydrology_event_start(self, scen: TRITONSWMM_scenario) -> tuple["pd.Timestamp", float]:
        """The event's simulation start and its window length in seconds."""
        start, end = scen._resolve_event_window()
        return pd.Timestamp(start), (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()

    def _hydrology_axis(
        self, store: Path, group: str, events: list[int], periods_of, capture_of
    ) -> tuple[float, np.ndarray]:
        """The shared ``elapsed_s`` axis of the inflow group and the report step it is built from.

        The group's own axis when it exists. Otherwise ``k x step`` for ``k = 1 .. N``, with ``step`` the integer
        ``REPORT_STEP`` of ``hydro.inp`` (the capture's float32 hours are never the source: hours times 3600 is not
        integer seconds, measured 373 of 400 values off the nearest integer) and ``N`` the longest event's
        output-period count. The axis starts at one step because SWMM stamps its first output period one report
        step after the simulation start (measured: the first output of the synthetic hydrology
        output is at start + REPORT_STEP), so ``elapsed_s`` is seconds since the event start.
        """
        from hhemt.swmm_runoff_modeling import inp_report_step_s

        state = self._timeseries_group_state(store, group)
        if state is not None:
            stored = xr.open_zarr(store, group=group, consolidated=zarr_store_has_index(store), chunks=None)
            axis = np.asarray(stored["elapsed_s"].values)
            return float(axis[1] - axis[0]) if len(axis) > 1 else float(axis[0]), axis
        step: float | None = None
        for event_iloc in events:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            inp = Path(scen.scen_paths.swmm_hydro_inp)
            if inp.exists():
                step = inp_report_step_s(inp)
                if step is not None:
                    break
        longest = max((periods_of(e) for e in events), default=0)
        if step is None:
            for event_iloc in events:
                cap = capture_of(event_iloc)
                if cap.sizes["timestep"] > 1:
                    hours = np.asarray(cap["timestep"].values, dtype="float64")
                    step = float(np.rint((hours[1] - hours[0]) * 3600.0))
                    break
        if step is None or step <= 0 or longest < 1:
            raise ProcessingError(
                "consolidate the hydrology inflow",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                "the report step of the hydrology model could not be read from any hydro.inp or inferred from a "
                f"capture of two or more steps (step {step}, longest event {longest} steps)",
            )
        values = step * np.arange(1, longest + 1)
        return float(step), (values.astype("int64") if float(step).is_integer() else values)

    def _hydrology_event_slices(
        self,
        scen: TRITONSWMM_scenario,
        event_iloc: int,
        cap: xr.Dataset,
        population: tuple[list[str], np.ndarray, np.ndarray],
        step: float,
        axis: np.ndarray,
    ) -> tuple[xr.Dataset, xr.Dataset]:
        """One event's contribution to the inflow series group and to the node summary group.

        The event's values are placed on the group's fixed axes BY POSITION: the i-th output period goes to the
        i-th place of ``axis`` and the rest of the axis is NaN. They are never re-labelled by their time, because
        the capture's hours are float32 and hours times 3600 is not integer seconds. The event's recorded times
        are checked to be whole multiples of the report step (``hours x 3600 / step`` within 0.01 of 0, 1, 2,
        ...), its period count to fit the axis and to be within one period of its own event window over the step;
        any of them failing refuses naming the scenario, with nothing written. A node of the population that the
        capture lacks (a capture written before the population was complete) is 0 at every step, which is exact
        because ``TOTAL_INFLOW`` is non-negative; a node the capture holds and the population lacks refuses.
        """
        ids, x, y = population
        slug = self._event_slug(event_iloc)
        n = int(cap.sizes["timestep"])
        hours = np.asarray(cap["timestep"].values, dtype="float64")
        position = hours * 3600.0 / step
        _, window_s = self._hydrology_event_start(scen)
        if n > len(axis) or not np.allclose(position, np.arange(n), atol=0.01) or abs(n - window_s / step) > 1.0:
            raise ProcessingError(
                "place a scenario's hydrology inflow on the shared elapsed_s axis",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"scenario {slug} (event_iloc {event_iloc}) has {n} output periods whose times are "
                f"{hours[:3].tolist()}... hours; the group's axis holds {len(axis)} steps of {step} s, and the "
                f"event window is {window_s} s. The times must be whole multiples of the step starting at the "
                "first period, the count must fit the axis and lie within one period of the window; nothing was "
                "written",
            )
        node_ids = [str(v) for v in cap["node_id"].values]
        extra = sorted(set(node_ids) - set(ids))
        if extra:
            raise ProcessingError(
                "place a scenario's hydrology inflow on the fixed node axis",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"scenario {slug} (event_iloc {event_iloc}) captured node(s) {extra[:5]} that are not in the "
                "group's fixed node axis; nothing was written",
            )
        flow = cap["inflow"].assign_coords(node_id=node_ids).reindex(node_id=ids, fill_value=0.0)
        flow = flow.transpose("node_id", "timestep").values.astype("float32")
        volume = (
            cap["total_inflow_volume"].assign_coords(node_id=node_ids).reindex(node_id=ids, fill_value=0.0).values
        ).astype("float64")
        start, _ = self._hydrology_event_start(scen)
        labels = dict(
            event_id=("event_iloc", [slug]),
            event_start_datetime=("event_iloc", np.array([start.to_datetime64()], dtype="datetime64[ns]")),
        )
        padded = np.full((len(ids), len(axis)), np.nan, dtype="float32")
        padded[:, :n] = flow
        series = xr.Dataset(
            {"inflow": (("event_iloc", "node_id", "elapsed_s"), padded[None])},
            coords={
                "event_iloc": [int(event_iloc)],
                "node_id": np.asarray(ids, dtype=str),
                "elapsed_s": axis,
                "dem_x_coord": ("node_id", x),
                "dem_y_coord": ("node_id", y),
                **labels,
            },
        )
        apply_cf_attributes(series, "hydrology_inflow_summary")
        peak = flow.max(axis=1) if n else np.zeros(len(ids), dtype="float32")
        when = np.where(peak > 0, (flow.argmax(axis=1) + 1) * step / 60.0, np.nan)
        summary = xr.Dataset(
            {
                "total_inflow_volume": (("event_iloc", "node_id"), volume[None]),
                "inflow_max": (("event_iloc", "node_id"), peak.astype("float32")[None]),
                "time_of_inflow_max": (("event_iloc", "node_id"), when[None]),
                # A DATA VARIABLE, never an attribute: the combine-attributes rule of the cross-event joins
                # drops an attribute whose value differs between events, and the totals differ.
                "system_total_inflow_volume": (("event_iloc",), np.array([float(volume.sum())])),
            },
            coords={
                "event_iloc": [int(event_iloc)],
                "node_id": np.asarray(ids, dtype=str),
                "dem_x_coord": ("node_id", x),
                "dem_y_coord": ("node_id", y),
                **labels,
            },
        )
        apply_cf_attributes(summary, "hydrology_inflow_summary")
        return series, summary

    def _hydrology_subcatchment_slice(
        self, scen: TRITONSWMM_scenario, event_iloc: int, rpt: xr.Dataset, ids: list[str]
    ) -> xr.Dataset:
        """One event's contribution to ``swmm_subcatchment_hydro/summary`` on the fixed ``subcatchment_id`` axis.

        Every variable of the report capture is reindexed to the declared subcatchments (a subcatchment the
        capture lacks is NaN, never a dropped row), and the run-level figures the capture keeps as attributes
        (the runoff and flow continuity errors and the flooding loss) become data variables on ``event_iloc``. A
        capture naming a subcatchment the axis lacks refuses.
        """
        slug = self._event_slug(event_iloc)
        have = [str(v) for v in rpt["subcatchment_id"].values] if "subcatchment_id" in rpt.coords else []
        extra = sorted(set(have) - set(ids))
        if extra:
            raise ProcessingError(
                "place a scenario's subcatchment summary on the fixed subcatchment axis",
                self._analysis.analysis_paths.analysis_datatree_zarr,
                f"scenario {slug} (event_iloc {event_iloc}) captured subcatchment(s) {extra[:5]} that are not in "
                "the group's fixed axis; nothing was written",
            )
        if have:
            body = rpt.assign_coords(subcatchment_id=have).reindex(subcatchment_id=ids)
        else:
            body = xr.Dataset(coords={"subcatchment_id": np.asarray(ids, dtype=str)})
        body = body.drop_vars([c for c in body.coords if c not in ("subcatchment_id",) and c not in body.dims])
        body = body.assign_coords(subcatchment_id=np.asarray(ids, dtype=str))
        body = body.expand_dims(event_iloc=[int(event_iloc)])
        for name in self._HYDROLOGY_RUN_LEVEL_ATTRS:
            value = rpt.attrs.get(name)
            if isinstance(value, (int, float, np.floating)):
                body[name] = (("event_iloc",), np.array([float(value)]))
        body.attrs = {}
        body = body.assign_coords(event_id=("event_iloc", [slug]))
        apply_cf_attributes(body, "hydrology_rpt_summary")
        return body

    def _hydrology_write_series(self, store: Path, group: str, piece: xr.Dataset, event_iloc: int) -> None:
        """Place the event's inflow slice in ``group``: verified, rewritten in place, appended, or the group created.

        Never an unconditional append (it would duplicate the event). The append is refused when the event's
        variable set differs from the group's, as the landed series rule has it. The
        slice is read back and compared; a failing read-back raises before anything is cleared.
        """
        self._refuse_unknown_variables(piece, group)
        state = self._timeseries_group_state(store, group)
        present = state is not None and event_iloc in state[1]
        if present and self._stored_slice_equals(store, group, piece, event_iloc):
            return
        piece = self._widen_event_strings(piece, group)
        if state is not None:
            piece = self._fit_strings(store, group, piece)
        # One block per placement: it removes the store's index first and rebuilds it once, and inside an outer
        # block on the same store it is a no-op, so the caller's block still owns the single rebuild.
        with deferred_consolidation(store):
            if present:
                position = state[1].index(event_iloc)
                append_zarr(
                    piece.drop_vars([c for c in piece.coords if "event_iloc" not in piece[c].dims]),
                    store,
                    group=group,
                    consolidate=False,
                    mode="r+",
                    region={"event_iloc": slice(position, position + 1)},
                )
            elif state is not None:
                missing, extra = (
                    sorted(set(state[0]) - set(piece.data_vars)),
                    sorted(set(piece.data_vars) - set(state[0])),
                )
                if missing or extra:
                    raise ProcessingError(
                        "append a scenario to the consolidated hydrology inflow",
                        store,
                        f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) differs from {group} in "
                        f"its variables: missing {missing}, not in the store {extra}; nothing was written",
                    )
                append_zarr(
                    piece,
                    store,
                    group=group,
                    consolidate=False,
                    mode="a",
                    append_dim="event_iloc",
                )
            else:
                append_zarr(piece, store, group=group, consolidate=False, mode="a")
        if not self._stored_slice_equals(store, group, piece, event_iloc):
            raise ProcessingError(
                "read back the consolidated hydrology inflow",
                store,
                f"the slice of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) in {group} does "
                "not equal the data it was written from; its own capture was kept",
            )

    def _hydrology_write_summary(
        self, store: Path, group: str, piece: xr.Dataset, event_iloc: int, compression_level: int
    ) -> None:
        """Place the event's summary slice in ``group`` by the summary rule: the group is append-only per event.

        The first event creates the group one event per chunk; later events go through
        ``_write_summary_group_by_event`` (verified, rewritten in place or appended, each read back). The group is
        never rewritten whole, because once an event's capture is cleared its slice is the only copy.
        """
        self._refuse_unknown_variables(piece, group)
        if self._timeseries_group_state(store, group) is None:
            prepared, encoding = self._prepare_summary_group(piece, compression_level)
            with deferred_consolidation(store):
                append_zarr(prepared, store, group=group, consolidate=False, mode="w", encoding=encoding)
            if not self._stored_slice_equals(store, group, piece, event_iloc):
                raise ProcessingError(
                    "read back a hydrology summary slice",
                    store,
                    f"the slice of scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) in {group} "
                    "does not equal the data it was written from; its own capture was kept",
                )
            return
        self._write_summary_group_by_event(store, group, piece, {}, compression_level)

    def consolidate_hydrology(self, verbose: bool = False, *, compression_level: int = 5) -> Path:
        """Consolidate each scenario's SWMM hydrology results into ``swmm_node_hydro`` and ``swmm_subcatchment_hydro``.

        Three groups of ``analysis_datatree.zarr``, under the ONE family that owns the hydrology model
        (``_hydrology_family``): ``{family}/swmm_node_hydro/timeseries`` (``inflow`` on ``node_id`` and
        ``elapsed_s``, append-only), ``{family}/swmm_node_hydro/summary`` (``total_inflow_volume``,
        ``inflow_max``, ``time_of_inflow_max`` and the run-level ``system_total_inflow_volume``) and
        ``{family}/swmm_subcatchment_hydro/summary`` (the Subcatchment Runoff Summary columns and the run-level
        continuity figures). Both summary groups are written one event at a time and never rewritten whole.
        The per-scenario stores are ``processed/hydrology_inflow_summary.zarr`` (rebuilt in memory from ``hydro.out``
        for a scenario that has none) and ``processed/hydrology_rpt_summary.zarr``.

        With ``toggle_clear_scenario_timeseries_after_consolidation`` on, a scenario's stores are deleted once
        every slice of them has been read back equal, by the same order the series and summary clearings use: the
        record ``consolidated_hydrology_cleared`` is set to ``pending`` BEFORE the delete and ``done`` after, in the
        SCENARIO log (the hydrology model is no model's output), and a scenario found ``pending`` is finished from
        the groups, never compared against its half-deleted stores. A stem the record does not name whose store is
        back is read back and cleared like any other and joins the record.
        """
        store = self._analysis.analysis_paths.analysis_datatree_zarr
        if store is None:
            raise ValueError("analysis_datatree_zarr path is not configured on AnalysisPaths.")
        family = self._hydrology_family()
        if family is None:
            return store
        ts_group, node_group, sub_group = self._hydrology_groups(family)
        clear = bool(
            getattr(self._analysis.cfg_analysis, "toggle_clear_scenario_timeseries_after_consolidation", False)
        )
        events = [int(i) for i in self._analysis.df_sims.index]
        # A removed scenario is skipped like one already in the append-only groups, and refuses if its slice is absent.
        events = [e for e in events if not self._event_removed_and_in_tree(store, e, [ts_group, node_group])]
        reports: dict[int, xr.Dataset | None] = {}

        def capture_of(event_iloc: int) -> xr.Dataset:
            """The scenario's per-node capture, read fresh on every call.

            Deliberately NOT cached: a cache would hold every scenario's capture at once, and reading one twice
            (once to size the axes, once to place it) costs less than that peak.
            """
            return self._hydrology_capture(TRITONSWMM_scenario(event_iloc, self._analysis), event_iloc)

        def periods_of(event_iloc: int) -> int:
            """The output-period count of the scenario's capture: its store's metadata, else the rebuilt capture's."""
            from hhemt.swmm_runoff_modeling import _capture_openable, hydrology_capture_path

            path = hydrology_capture_path(TRITONSWMM_scenario(event_iloc, self._analysis))
            if _capture_openable(path):
                return int(xr.open_zarr(path, consolidated=zarr_store_has_index(path), chunks=None).sizes["timestep"])
            return int(capture_of(event_iloc).sizes["timestep"])

        def report_of(event_iloc: int) -> xr.Dataset | None:
            """The scenario's Subcatchment Runoff Summary capture, loaded, or None when it has none."""
            if event_iloc not in reports:
                path = (
                    Path(TRITONSWMM_scenario(event_iloc, self._analysis).scen_paths.sim_folder)
                    / "processed"
                    / f"{self._HYDROLOGY_RPT_STEM}.zarr"
                )
                reports[event_iloc] = (
                    xr.open_zarr(
                        path, consolidated=zarr_store_has_index(path), chunks=None, decode_timedelta=False
                    ).load()
                    if path.is_dir()
                    else None
                )
            return reports[event_iloc]

        def records() -> dict[int, dict | None]:
            """Each event's hydrology clearing record read from its scenario log, or None where it holds none."""
            out = {}
            for event_iloc in events:
                log = TRITONSWMM_scenario(event_iloc, self._analysis).log
                field = getattr(log, HYDROLOGY_CLEARING_FIELD, None)
                out[event_iloc] = parse_summary_clearing_record(None if field is None else field.get())
            return out

        held_records = records()
        todo = [
            e for e in events if held_records[e] is None or self._HYDROLOGY_INFLOW_STEM not in held_records[e]["stems"]
        ]
        population = axis = step = sub_ids = None
        if todo:
            population = self._hydrology_population(store, ts_group, todo, capture_of)
            step, axis = self._hydrology_axis(store, ts_group, todo, periods_of, capture_of)
        if any(
            held_records[e] is None or self._HYDROLOGY_RPT_STEM not in held_records[e]["stems"]
            for e in events
            if report_of(e) is not None
        ):
            sub_ids = self._hydrology_subcatchment_axis(store, sub_group, events, lambda e: report_of(e))

        with deferred_consolidation(store):
            for event_iloc in events:
                scen = TRITONSWMM_scenario(event_iloc, self._analysis)
                record = held_records[event_iloc]
                if record is not None and record["state"] == "pending":
                    self._finish_pending_hydrology_clearing(scen, record, event_iloc, store)
                    record = parse_summary_clearing_record(getattr(scen.log, HYDROLOGY_CLEARING_FIELD).get())
                held = {} if record is None else record["stems"]
                stems: dict[str, dict[str, list[str]]] = {}
                if self._HYDROLOGY_INFLOW_STEM not in held:
                    cap = capture_of(event_iloc)
                    series, summary = self._hydrology_event_slices(scen, event_iloc, cap, population, step, axis)
                    self._hydrology_write_series(store, ts_group, series, event_iloc)
                    self._hydrology_write_summary(store, node_group, summary, event_iloc, compression_level)
                    stems[self._HYDROLOGY_INFLOW_STEM] = {
                        ts_group: sorted(series.data_vars),
                        node_group: sorted(summary.data_vars),
                    }
                rpt = report_of(event_iloc)
                if self._HYDROLOGY_RPT_STEM not in held and rpt is not None:
                    piece = self._hydrology_subcatchment_slice(scen, event_iloc, rpt, sub_ids)
                    self._hydrology_write_summary(store, sub_group, piece, event_iloc, compression_level)
                    stems[self._HYDROLOGY_RPT_STEM] = {sub_group: sorted(piece.data_vars)}
                if clear and stems:
                    self._clear_hydrology_stores(scen, held, stems)
                reports.pop(event_iloc, None)
        if verbose:
            print(f"Consolidated the hydrology groups of {len(events)} scenario(s) into {store}")
        return store

    def _clear_hydrology_stores(self, scen: TRITONSWMM_scenario, held: dict, stems: dict) -> None:
        """Delete the scenario's hydrology stores named by ``stems``, recording ``pending`` first and ``done`` last."""
        from hhemt.du_sentinels import delete_and_account

        log = scen.log
        self._log_field(log, HYDROLOGY_CLEARING_FIELD).set({"state": "pending", "stems": {**held, **stems}})
        delete_and_account(
            [p for p in self._hydrology_store_paths(scen, stems) if p.exists()],
            scope_dir=scen.scen_paths.sim_folder,
            scope="scenario",
        )
        self._log_field(log, HYDROLOGY_CLEARING_FIELD).set({"state": "done", "stems": {**held, **stems}})

    def _hydrology_store_paths(self, scen: TRITONSWMM_scenario, stems) -> list[Path]:
        """The per-scenario store paths of the named hydrology stems."""
        processed = Path(scen.scen_paths.sim_folder) / "processed"
        return [processed / f"{stem}.zarr" for stem in stems]

    def _finish_pending_hydrology_clearing(
        self, scen: TRITONSWMM_scenario, record: dict, event_iloc: int, store: Path
    ) -> None:
        """Finish a hydrology clearing recorded as pending, from the groups and never from the stores.

        A pending record means every slice was already read back equal, so what is left of the stores (a zarr
        directory with some chunk files removed still exists) is neither compared nor rewritten from. Each
        recorded group is confirmed to hold the event with every recorded variable, the rest of the stores is
        deleted, and the record is set to ``done``. A group missing the event or a variable refuses naming the
        scenario, since the deleted store was then the only copy.
        """
        from hhemt.du_sentinels import delete_and_account

        for groups in record["stems"].values():
            for group, names in groups.items():
                state = self._timeseries_group_state(store, group)
                missing = sorted(set(names) - set(state[0])) if state is not None else list(names)
                if state is None or event_iloc not in state[1] or missing:
                    raise ProcessingError(
                        "finish a recorded clearing of the hydrology stores",
                        store,
                        f"scenario {self._event_slug(event_iloc)} (event_iloc {event_iloc}) records its hydrology "
                        f"stores as being cleared, but {group} does not hold its slice with every recorded "
                        f"variable (missing {missing}, event present: "
                        f"{state is not None and event_iloc in state[1]}); nothing was deleted or marked done",
                    )
        delete_and_account(
            [p for p in self._hydrology_store_paths(scen, record["stems"]) if p.exists()],
            scope_dir=scen.scen_paths.sim_folder,
            scope="scenario",
        )
        self._log_field(scen.log, HYDROLOGY_CLEARING_FIELD).set({"state": "done", "stems": record["stems"]})

    def _retrieve_combined_timeseries(self, ts_mode: str) -> xr.Dataset:
        """Load per-scenario TIMESERIES zarrs and concatenate them along event_iloc.

        Mirrors _retrieve_combined_output but reads the timeseries scenario-path attr
        (_TIMESERIES_MODE_CONFIG) rather than the summary attr, and keeps each scenario's
        `time` dimension. Concat is outer-join on time (scenarios of different weather
        events have different time axes; within a clean-vs-resume PAIR the axes match, so
        the over-time diff has no NaN in the overlap). Raises FileNotFoundError on a missing
        file so the master consolidate loop's allow_incomplete=True skip applies uniformly.
        """
        scen_attr = self._TIMESERIES_MODE_CONFIG[ts_mode]
        lst_ds = []
        for event_iloc in self._analysis.df_sims.index:
            scen = TRITONSWMM_scenario(event_iloc, self._analysis)
            ts_file = getattr(scen.scen_paths, scen_attr)
            if ts_file is None:
                raise ValueError(f"Timeseries path is None for ts_mode '{ts_mode}' and event_iloc={event_iloc}.")
            if not ts_file.exists():
                raise FileNotFoundError(
                    f"Timeseries file not found: {ts_file}. Run timeseries processing before consolidating."
                )
            open_kwargs = {"chunks": "auto", "engine": self._open_engine(), "decode_timedelta": False}
            if open_kwargs["engine"] == "zarr":
                open_kwargs["consolidated"] = zarr_store_has_index(ts_file)
            # Stamp the CURRENT loop position as event_iloc, for the reason given in
            # _retrieve_combined_output's loader. A per-scenario timeseries store carries no
            # event_iloc today, so this adds an index coordinate equal to the positions the
            # concat already produced and changes no data value; it keeps a store that ever
            # does carry one from publishing a stale position.
            lst_ds.append(xr.open_dataset(ts_file, **open_kwargs).assign_coords(event_iloc=[int(event_iloc)]))
        ds_ts = xr.concat(lst_ds, dim="event_iloc", combine_attrs="drop_conflicts", join="outer")

        from hhemt.scenario import compute_event_id_slug

        event_ids = [
            compute_event_id_slug(self._analysis._retrieve_weather_indexer_using_integer_index(ei))
            for ei in self._analysis.df_sims.index
        ]
        return ds_ts.assign_coords(event_id=("event_iloc", event_ids))

    def _select_stem_variables(self, mode: str, ds: xr.Dataset) -> xr.Dataset:
        """The part of one scenario's summary stem that ``mode`` consolidates (``_STEM_VARIABLE_SELECTION``).

        A mode with no entry keeps every variable. ``"include"`` keeps the listed names the stem holds, and
        ``"exclude"`` drops them, so two modes reading one stem never both carry a variable.
        """
        selection = self._STEM_VARIABLE_SELECTION.get(mode)
        if selection is None:
            return ds
        how, names = selection
        if how == "include":
            # Subsetting by name keeps only the coordinates the chosen variables use, so a node coordinate of the
            # stem does not travel into a group that has no node dimension.
            return ds[[v for v in names if v in ds.data_vars]]
        return ds.drop_vars([v for v in names if v in ds.data_vars])

    def _retrieve_combined_output(self, mode: str, *, event_ilocs: "list[int] | None" = None) -> xr.Dataset:
        """
        Load pre-created summary files for each scenario and concatenate them.

        A scenario whose model log records its summary stores as cleared contributes its slice of the
        ``summary`` group instead (``_read_cleared_summary``), restricted to the variables the record names, so the
        result is the same Dataset whether or not the stores were cleared.

        Parameters
        ----------
        mode : str
            One of the keys of _MODE_CONFIG:
            "tritonswmm_triton", "tritonswmm_swmm_node", "tritonswmm_swmm_link",
            "tritonswmm_performance", "triton_only", "triton_only_performance", "triton_loose",
            "triton_loose_performance", "swmm_only_node", "swmm_only_link", "swmm_only_system". An unknown mode
            raises ``ValueError`` listing the valid keys.
        event_ilocs : list of int, optional
            Read only these scenarios, in this order. Default: every scenario of the analysis.
        """
        if mode not in self._MODE_CONFIG:
            raise ValueError(f"Unknown mode: {mode}. Valid modes: {list(self._MODE_CONFIG.keys())}")

        events = [int(i) for i in (self._analysis.df_sims.index if event_ilocs is None else event_ilocs)]
        cleared = self._summary_records(mode)
        drop_flag = mode == "tritonswmm_swmm_node" and self._exclude_coupling_flag()

        lst_ds = []
        for event_iloc in events:
            if event_iloc in cleared:
                lst_ds.append(self._read_cleared_summary(mode, event_iloc, cleared[event_iloc]))
                continue
            ds = self._event_summary_dataset(mode, event_iloc, drop_flag=drop_flag)
            # event_iloc is POSITIONAL. A summary not reprocessed after an add/remove
            # still carries the position it was stamped with, so concat on the embedded
            # value duplicates a coordinate (measured [0, 2, 2]). Re-stamp from the
            # current loop position, as event_id below already is. In-memory only: the
            # per-scenario store on disk is not rewritten.
            ds = ds.assign_coords(event_iloc=[int(event_iloc)])
            # Normalize the producing-stamp coordinates before concat so a mix of
            # stamped (LAYOUT_VERSION 17+) and unstamped (legacy) summaries concats
            # cleanly. The "unknown" sentinel here exists ONLY in the in-memory
            # concatenated tree — it is never written back to the legacy flat
            # summary, so no historical provenance is fabricated.
            if "hhemt_producing_sha" not in ds.coords:
                ds = ds.assign_coords(hhemt_producing_sha=("event_iloc", ["unknown"]))
            if "hhemt_producing_version" not in ds.coords:
                ds = ds.assign_coords(hhemt_producing_version=("event_iloc", ["unknown"]))
            lst_ds.append(ds)

        # Column-set record normalization, mirroring the producing-stamp normalization in
        # the loop above, and for the same reason. The record is the per-scenario
        # PERF_COLUMN_SET_COORD that process_simulation stamps on the performance timeseries
        # store and that rides the summary reduction into the summary read here -- the FIRST
        # of the two heterogeneity-detection sites, covering one sim's allocations; the
        # second is the member join below.
        # A summary written before the column-set guard shipped carries no column-set coord,
        # and a population mixing stamped and unstamped members must concat cleanly. The
        # sentinel exists ONLY in the in-memory concatenated tree -- it is never written
        # back to the legacy flat summary, so no verdict is fabricated for a member whose
        # raw performance{N}.txt inputs are gone.
        from hhemt.process_simulation import (  # function-local: keeps the import graph acyclic
            NAME_SET_UNKNOWN,
            PERF_COLUMN_SET_COORD,
        )

        if any(PERF_COLUMN_SET_COORD in d.coords for d in lst_ds):
            lst_ds = [
                d
                if PERF_COLUMN_SET_COORD in d.coords
                else d.assign_coords({PERF_COLUMN_SET_COORD: ("event_iloc", [NAME_SET_UNKNOWN])})
                for d in lst_ds
            ]

        # VARIABLE-SET HETEROGENEITY DETECTION -- the second detection site, across members,
        # immediately before the join.
        #
        # WHY HERE: `lst_ds` is still a LIST of Datasets each carrying its own variable
        # set. The concat one line below takes no `join=` and therefore defaults to
        # `join="outer"` -- it does NOT raise, it NaN-fills -- and after it runs, a
        # variable a member never emitted is indistinguishable from one it emitted as
        # NaN. This is the last frame in which the question is answerable.
        #
        # DELIVER, DO NOT STOP, and the reason is measured rather than preferred. All
        # three callers of `consolidate_to_datatree` were surveyed: `analysis.py` does not
        # catch; `sensitivity_analysis.py` catches only (FileNotFoundError, ValueError) and
        # routes a caught one to a print; `consolidate_workflow.py` catches Exception and
        # routes it to `logger.error` plus a non-zero return. So on the raise path the
        # finding reaches a RUNTIME LOG and no tree is written -- and a runtime log is
        # excluded in terms from the published surfaces this record has to reach. Raising
        # here would therefore destroy the artifact that is the only thing able to carry
        # the finding. The record is made on the non-raise path.
        #
        # NOT SCOPED TO THE PERFORMANCE MODES. The property is the same at every mode this
        # method serves, the detection costs one pass over already-open metadata, and the
        # consequence of a false positive is one extra coordinate string rather than a
        # failure -- an asymmetry that is only available because this records instead of
        # raising.
        _labels = [str(ei) for ei in events]
        _findings = describe_member_variable_sets(_labels, [set(d.data_vars) for d in lst_ds], mode=mode)
        lst_ds = [
            d.assign_coords({VARIABLE_SET_COORD: ("event_iloc", [f])}) for d, f in zip(lst_ds, _findings, strict=True)
        ]

        ds_combined_outputs = xr.concat(lst_ds, dim="event_iloc", combine_attrs="drop_conflicts")

        from hhemt.scenario import compute_event_id_slug

        event_ids = [
            compute_event_id_slug(self._analysis._retrieve_weather_indexer_using_integer_index(ei)) for ei in events
        ]
        ds_combined_outputs = ds_combined_outputs.assign_coords(event_id=("event_iloc", event_ids))
        return ds_combined_outputs

    def _chunk_for_writing(
        self,
        ds_combined_outputs: xr.Dataset,
        spatial_coords: list[str] | str | None,
        spatial_coord_size: int = 65536,  # 256x256 for x,y coords
        verbose: bool = True,
        max_mem_usage_MiB: int | None = None,
    ):
        """
        Compute optimal chunk sizes for writing xarray datasets to disk.

        This is a wrapper around utils.compute_optimal_chunks() that provides
        the memory budget from analysis configuration, with an optional override
        for testing at specific memory budgets.

        Parameters
        ----------
        ds_combined_outputs : xr.Dataset
            Dataset to compute chunks for
        spatial_coords : List[str] | str | None
            Spatial coordinate names (e.g., ['x', 'y'] or 'node_id')
        spatial_coord_size : int
            Target total cells per spatial chunk (default 65536 = 256^2)
        verbose : bool
            Print chunk information if True
        max_mem_usage_MiB : int | None
            Memory budget override in MiB. If None, reads from
            cfg_analysis.process_output_target_chunksize_mb.

        Returns
        -------
        dict or "auto"
            Chunk specification for each dimension
        """
        from hhemt.utils import compute_optimal_chunks

        if max_mem_usage_MiB is None:
            max_mem_usage_MiB = self._analysis.cfg_analysis.process_output_target_chunksize_mb

        return compute_optimal_chunks(
            ds=ds_combined_outputs,
            spatial_coords=spatial_coords,
            max_mem_usage_MiB=max_mem_usage_MiB,
            spatial_coord_size=spatial_coord_size,
            verbose=verbose,
        )

    def _open_engine(self):
        processed_out_type = self._analysis.cfg_analysis.target_processed_output_type
        if processed_out_type == "zarr":
            return "zarr"
        elif processed_out_type == "nc":
            return "h5netcdf"

    def _already_written(self, f_out) -> bool:
        """
        Checks log file to determine whether the file was written successfully
        """
        proc_log = self._analysis.log.processing_log.outputs
        already_written = False
        if f_out.name in proc_log.keys():
            if proc_log[f_out.name].success is True:
                already_written = True
        return already_written


#: The four descriptor keys ``metadata.build_analysis_crate._descriptor`` projects. Declared here
#: so the mapping this module hands it carries exactly the keys it reads and no others; a wider
#: mapping would be silently truncated there and a narrower one would publish a `None`.
_CRATE_DESCRIPTOR_KEYS: tuple[str, ...] = ("long_name", "units", "standard_name", "cell_methods")


def observation_axis_values(interval_s: float, durations_s, label_sets) -> np.ndarray:
    """The shared ``elapsed_s`` axis of an observation series group.

    The union of the instant 0, every multiple of ``interval_s`` up to the longest duration, each duration (an event's
    own end) and every label in ``label_sets`` (the ``point_elapsed_s`` of each scenario's own store, which only a
    resumed scenario makes differ from the grid). Rounded to micro-seconds so equal labels merge, and integer when every
    value is whole, as the reporting-step axes are.
    """
    durations = np.asarray(list(durations_s), dtype="float64")
    periods = int(np.floor(durations.max() / interval_s + 1e-9))
    parts = [interval_s * np.arange(0, periods + 1), durations, *[np.asarray(x, dtype="float64") for x in label_sets]]
    values = np.unique(np.round(np.concatenate(parts), 6))
    return values.astype("int64") if np.all(values == np.rint(values)) else values


def emitted_vars_and_attrs(node_datasets) -> tuple[set[str], dict[str, dict[str, str | None]]]:
    """Return ``(emitted_vars, emitted_attrs)`` for the crate, from ONE pass over the tree's nodes.

    THIS EXISTS SO THE TWO HALVES CANNOT DIVERGE IN MEMBERSHIP, which is the whole reason it is a
    helper rather than a second comprehension at each call site. ``build_analysis_crate``
    advertises the names in ``emitted_vars`` and describes each one from ``emitted_attrs``, so a
    name present in the first and absent from the second is advertised with a STATIC descriptor
    while reading as store-sourced. Both callers previously built only the first half, each with
    its own comprehension over its own tree handle, and both now derive both halves here.

    WHY THIS LIVES IN THIS MODULE AND NOT IN ``metadata.py``. That module deliberately carries no
    xarray dependency -- its ``emitted_attrs`` parameter is documented as "a precomputed MAPPING
    rather than the datasets themselves" for exactly that reason -- and this function reads
    ``ds.data_vars`` and ``da.attrs``. ``sensitivity_analysis.py`` already imports its sibling
    stamping helpers from here, so this is the module both callers can reach.

    THE CONFLICT POLICY, and it is a DECIDED choice rather than a fallthrough. A flat
    ``{name: attrs}`` mapping cannot express one name described two ways, and a tree MAY carry one
    name in two nodes: ``max_velocity`` is the measured case, carried by both
    ``tritonswmm_swmm_link`` and ``swmm_only_link``. Where two nodes agree, the agreed descriptor
    is used. Where they DISAGREE, the name is OMITTED from the mapping so ``_descriptor`` falls
    back to its static entry -- because there is no single correct description, and publishing
    either one would be a false claim about the other node. That keeps this change MONOTONE in the
    sense ``_descriptor``'s own contract states: it can only replace a static descriptor with a
    store descriptor that actually exists AND is unambiguous. Measured on the live tables, no
    variable's override diverges from its base entry (``max_velocity`` is now the SWMM conduit
    in the base and in both link modes, which are byte-identical to it), so the disagree branch is
    reachable only by a future heterogeneous tree and is inert on the current corpus. An unstamped
    node contributes nothing: ``_descriptor``'s predicate is a non-empty ``long_name``, so a node carrying none
    leaves the name on its static entry regardless of what this returns.
    """
    emitted_vars: set[str] = set()
    attrs_by_var: dict[str, dict[str, str | None]] = {}
    conflicted: set[str] = set()
    for ds in node_datasets:
        for name, da in ds.data_vars.items():
            var = str(name)
            emitted_vars.add(var)
            if var in conflicted:
                continue
            desc = {k: da.attrs.get(k) for k in _CRATE_DESCRIPTOR_KEYS}
            if not desc.get("long_name"):
                continue
            prior = attrs_by_var.get(var)
            if prior is None:
                attrs_by_var[var] = desc
            elif prior != desc:
                conflicted.add(var)
                del attrs_by_var[var]
    return emitted_vars, attrs_by_var


def _stamp_triton_provenance(tree: "xr.DataTree", analysis) -> None:
    """Stamp the producing-TRITON provenance onto a consolidated-tree ROOT as plain attrs.

    Carries ``triton_producing_sha``, plus the per-target TRITON and standalone-SWMM
    producing records stamped below — each captured at COMPILE time onto the system log (a
    DIFFERENT process on HPC; see ``system.py::_capture_tritonswmm_provenance``) — onto the
    consolidated tree root. Kept
    as PLAIN root attrs (NOT ``metadata._EMBEDDED_PROV_KEYS``) so an additive provenance
    stamp does not churn the embedded-core byte-identity golden fixtures and needs no
    LAYOUT_VERSION bump. Shared by both consolidation sites
    (``consolidate_to_datatree`` here + ``consolidate_sensitivity_datatree`` in
    ``sensitivity_analysis.py``). Graceful-absent: when the system log is missing or
    unstamped (a pre-provenance build, or a reconstituted reprex bundle), the attrs are
    simply omitted and ``check_coupled_resume_validity`` treats their absence as
    INDETERMINATE — never a false pre-fix warn. Never raises.
    """
    _sys = getattr(analysis, "_system", None)
    _sys_log = getattr(_sys, "log", None)
    if _sys_log is None:
        return
    try:
        _sys_log.refresh()  # pick up the compile-process write in the cross-process case
    except Exception:
        pass
    try:
        _sha = _sys_log.triton_head_sha.get()
    except Exception:
        return
    # ONE CLONE-LEVEL ATTR. `triton_producing_sha` is retained deliberately and is the only
    # CLONE-level TRITON sha this stamps; the per-target build shas are stamped by the loop
    # below. It is the registry's input, it is what the per-arm provenance table
    # prints per arm, and under a split pin it is what makes the per-arm solver difference
    # legible in the report. The two per-defect booleans that were stamped beside it are
    # retired — see log.py. An OLD tree carrying them still reads correctly, because nothing
    # consults them any more; a NEW tree read by an OLD toolkit shows them absent, which that
    # toolkit already treats as INDETERMINATE rather than as a false warn.
    if _sha is not None:
        tree.attrs["triton_producing_sha"] = str(_sha)
    else:
        # LOUD-ABSENT when THIS log says a TRITON target was built (native: a compile flag)
        # or an image was set up (container: no compile flag is ever set, but setup records
        # sif_sha256 before the label sha). A recorded build or image with no recorded sha is
        # the lost-stamp signature, and this line is the only record of what consolidation
        # read. Both unset (a reprex bundle, a legacy log) stay silent. Everything, the print
        # included, sits inside the try: this function never raises.
        try:
            _built = [
                _f
                for _f in (
                    "compilation_tritonswmm_cpu_successful",
                    "compilation_tritonswmm_gpu_successful",
                    "compilation_triton_cpu_successful",
                    "compilation_triton_gpu_successful",
                )
                if getattr(_sys_log, _f).get() is True
            ]
            if _sys_log.sif_sha256.get():
                _built.append("sif_sha256")
            if _built:
                print(
                    f"[Provenance] WARNING: {_sys_log.logfile} records a TRITON build or image "
                    f"({', '.join(_built)}) but no triton_head_sha; this consolidated tree is NOT "
                    f"stamped with triton_producing_sha. last_writer={_sys_log.last_writer}",
                    flush=True,
                )
        except Exception:
            pass

    # The clone HEAD's committer date (`YYYYMMDD`), same carrier and same graceful-absent rule
    # as the sha above, stamped as a PLAIN root attr beside it and, like it, kept out of
    # `metadata._EMBEDDED_PROV_KEYS`. Independent of the sha: a log carrying a sha and no date
    # (a toolkit that captured the sha before the date existed) stamps the sha alone.
    try:
        _commit_date = _sys_log.triton_head_commit_date.get()
    except Exception:
        _commit_date = None
    if _commit_date is not None:
        tree.attrs["triton_producing_commit_date"] = str(_commit_date)

    # Per-target TRITON and standalone-SWMM provenance, same carrier and same
    # graceful-absent rule as the clone-level sha above: captured at compile time onto the
    # system log by the invocation that ACTUALLY built each target, stamped here as
    # PLAIN root attrs so no _EMBEDDED_PROV_KEYS change and therefore no byte-identity golden
    # regeneration and no LAYOUT_VERSION bump. Each field is stamped independently --
    # container mode supplies a version and no sha, and a half-present record is the
    # honest one. Absence reads as INDETERMINATE downstream, never as agreement.
    for _attr, _field in (
        ("tritonswmm_producing_sha", "tritonswmm_producing_sha"),
        ("triton_only_producing_sha", "triton_only_producing_sha"),
        ("standalone_swmm_producing_version", "standalone_swmm_producing_version"),
        ("standalone_swmm_producing_sha", "standalone_swmm_producing_sha"),
    ):
        try:
            _val = getattr(_sys_log, _field).get()
        except Exception:
            continue
        if _val is not None:
            tree.attrs[_attr] = str(_val)


def _parse_replay_t(text: str, marker: str) -> "float | None":
    """Parse the numeric ``t=`` value from the LAST replay marker in a model log.

    The model log holds one launch attempt (an earlier attempt's log is set aside before the next
    one is written), so this is the LAST resume's replay boundary — the vertical-line marker the
    over-time figure needs.
    Best-effort: returns None when the marker is absent or unparseable.
    """
    _m = None
    for _m in re.finditer(rf"{re.escape(marker)}\s*([-+0-9.eE]+)", text):
        pass  # keep the last match (last exec's replay)
    if _m is None:
        return None
    try:
        return float(_m.group(1))
    except (ValueError, IndexError):
        return None


def _stamp_coupled_resume_evidence(tree: "xr.DataTree", analysis, *, df_status=None) -> None:
    """Stamp per-sub coupled-resume replay evidence onto the consolidated ROOT.

    Captured at CONSOLIDATION time (logs still live, before any raw-output purge) as a PLAIN root attr
    ``coupled_resume_replay_evidence`` = JSON ``{sub_id: {resumed, completed, resume_mechanism, ...}}`` over
    each tritonswmm resume-candidate sim. Makes the resume-validity evidence DURABLE (survives the
    ``"w"``-mode last-exec log being cleared/purged) and bundle-portable, so a downstream combine
    / reprex consumer can assert genuine replay without the raw logs. Mirrors
    ``_stamp_triton_provenance``: a plain root attr (NOT an ``_EMBEDDED_PROV_KEYS`` member) so no
    LAYOUT_VERSION bump / no change to the provenance-core key set the tests pin. Best-effort;
    never raises.
    """
    import json

    from hhemt.analysis_validation import (
        _TRITON_CHECKPOINT_READ_MARKER,
        _TRITON_COMPLETION_MARKER,
        _TRITON_REPLAY_MARKER,
        _TRITON_SNAPSHOT_RESTORE_MARKER,
        _iter_members_or_self,
        resume_mechanism_from_log,
    )
    from hhemt.run_simulation import model_logfile_for

    try:
        import pandas as pd

        df = df_status if df_status is not None else getattr(analysis, "df_status", None)
        if df is None or not {"model_type", "n_resumes", "event_iloc"}.issubset(getattr(df, "columns", [])):
            return
        n_res = pd.to_numeric(df["n_resumes"], errors="coerce").fillna(0)
        coupled_keys = [key for key in registry.keys() if registry.descriptor(key).is_coupled]
        cands = df[(df["model_type"].isin(coupled_keys)) & (n_res >= 1)]
        if len(cands) == 0:
            return
        subs = {(str(k) if k is not None else None): v for k, v in _iter_members_or_self(analysis)}
        evidence: dict[str, dict[str, bool]] = {}
        _id_col = resolve_member_id_column(getattr(cands, "columns", []))
        for _, row in cands.iterrows():
            _sa = row.get(_id_col) if _id_col else None
            sub = subs.get(str(_sa) if _sa is not None else None)
            if sub is None:
                continue
            try:
                text = model_logfile_for(sub, int(row["event_iloc"]), "tritonswmm").read_text(errors="replace")
            except Exception:  # noqa: BLE001 — log unreadable at consolidation: skip this sub, best-effort
                continue
            key = str(_sa) if _sa is not None else str(row.get("scenario_directory", ""))
            # WHICH MECHANISM, not a replay boolean. TRITON restores the coupled SWMM state
            # either from a full-precision per-checkpoint SNAPSHOT (the fast path) or by
            # REPLAYING the recorded exchange history (the fallback, retained for checkpoints
            # written before snapshots existed). Both are correct; only "neither" is the
            # truncation defect. This stamp is the LOAD-BEARING half of the resume-validity
            # machinery -- it has no registry gate and always runs -- so whatever it records
            # here is the most any downstream consumer can ever know once the "w"-mode log is
            # purged. Recording a replay boolean would have made every snapshot-restored sim
            # indistinguishable from the defect.
            _mech = resume_mechanism_from_log(text)
            _replay_t = _parse_replay_t(text, _TRITON_REPLAY_MARKER)
            _snapshot_t = _parse_replay_t(text, _TRITON_SNAPSHOT_RESTORE_MARKER)
            # The positioned resume time, from WHICHEVER marker fired. Both markers carry the
            # identical "...to t=" shape, so one parser serves both.
            _resume_t = _snapshot_t if _mech == "snapshot" else _replay_t
            # Schedule VERIFICATION. The resume schedule is now CONFIGURED, so the
            # parsed resume time is a check against it, not the sole source of truth. Units differ:
            # resume_t is TRITON sim-time SECONDS while schedule entries are checkpoint INDICES,
            # so the last requested boundary in seconds is schedule[-1] * TRITON_reporting_timestep_s.
            # The realized kill is a lower-bounded lag of the request, so the honored predicate is
            # resume_t >= that product. COUPLED-ONLY: a TRITON-only sim (no coupled SWMM) emits
            # neither marker, so resume_t is None and the comparison is None here (its schedule
            # verification rests on df_status n_resumes == len(schedule); see
            # analysis_validation.check_resume_schedule_honored).
            _c = getattr(sub, "cfg_analysis", None)
            _sched = getattr(_c, "resume_interruption_schedule", None)
            _interval = getattr(_c, "TRITON_reporting_timestep_s", None)
            _expected_t = float(_sched[-1]) * float(_interval) if _sched and _interval is not None else None
            _matches = (_resume_t >= _expected_t) if (_resume_t is not None and _expected_t is not None) else None
            _replay_matches = (
                (_replay_t >= _expected_t) if (_replay_t is not None and _expected_t is not None) else None
            )
            evidence[key] = {
                # v2 discriminator. Its ABSENCE is what tells a reader a record is v1 --
                # written by a toolkit that looked for the replay marker and nothing else --
                # so `resume_mechanism_from_stamp` can report INDETERMINATE for a v1
                # `replayed: false` instead of asserting the defect it never measured.
                "stamp_schema": 2,
                "resumed": _TRITON_CHECKPOINT_READ_MARKER in text,
                "completed": _TRITON_COMPLETION_MARKER in text,
                "resume_mechanism": _mech,
                "resume_t": _resume_t,
                "resume_matches_schedule": _matches,
                # RETAINED, and truthful in both worlds: each names ONE marker and says
                # whether that marker fired. They are kept so a v1-shaped reader anywhere
                # (a bundle consumer, a downstream notebook) keeps getting a correct answer
                # to the question it asks. The v1 READING of `replayed: false` as "defective"
                # is what is retired, not the field.
                "replayed": _mech == "replay",
                "restored_from_snapshot": _mech == "snapshot",
                "replay_t": _replay_t,
                "expected_replay_t": _expected_t,
                "replay_matches_schedule": _replay_matches,
            }
        if evidence:
            tree.attrs["coupled_resume_replay_evidence"] = json.dumps(evidence, sort_keys=True)
    except Exception:  # noqa: BLE001 — durable-evidence stamp is best-effort; never block consolidation
        return


def ds_memory_req_MiB(ds):
    """Return the in-memory size of ``ds`` in MiB (``ds.nbytes`` / 2**20)."""
    return ds.nbytes / 1024**2


def make_sure_ds_are_compatible_for_concatenation(ds_ref, ds_comp, lst_common_dims=("x", "y")):
    """Return the dimension and coordinate-value mismatches between two datasets as warning text.

    An empty string means compatible. Most mismatches come back as warning lines, but two
    raise instead: a common dimension whose two coordinates have different lengths (other
    than a length of 1) raises ValueError, and a dataset not opened from a file (no
    ``encoding["source"]``) raises KeyError.
    """
    all_problems = ""
    problems = check_matching_dimensions(ds_ref, ds_comp)
    matching_dim_problems = check_for_matching_dim_values(ds_ref, ds_comp, lst_common_dims)
    all_problems += problems + matching_dim_problems
    # print(all_problems)
    return all_problems


def check_matching_dimensions(ds_ref, ds_comp):
    """Return one warning line per dimension present in one dataset and absent from the other.

    Names the files from each dataset's ``encoding["source"]``, so both must have been
    opened from a file; a dataset built in memory raises KeyError.
    """
    problems = ""
    lst_common_dims = []
    f_ref = ds_ref.encoding["source"]
    f_comp = ds_comp.encoding["source"]
    for dim in ds_ref.dims:
        if dim not in ds_comp.dims:
            problems += f"| WARNING: {dim} in {f_ref} but not in {f_comp} |\n"
        else:
            lst_common_dims.append(dim)
            # print(problems)
    for dim in ds_comp.dims:
        if dim not in ds_ref.dims:
            problems += f"| WARNING: {dim} in {f_comp} but not in {f_ref} |\n"
    # print(problems)
    return problems


def check_for_matching_dim_values(ds_ref, ds_comp, lst_common_dims=("x", "y")):
    """Return one warning line per dimension in ``lst_common_dims`` whose coordinate values differ.

    Compares elementwise. Coordinates of unequal length raise ValueError in the
    subtraction, except that a length-1 coordinate is broadcast against the other and
    the difference is reported as a warning line.
    """
    problems = ""
    f_ref = ds_ref.encoding["source"]
    f_comp = ds_comp.encoding["source"]
    for dim in lst_common_dims:
        ar_dif = ds_ref[dim].values - ds_comp[dim].values
        n_diff = ((ar_dif) != 0).sum()
        if n_diff > 0:
            problems += f"| WARNING: {dim} values are not all equal in {f_ref} and {f_comp} |\n"
    # print(problems)
    return problems


def check_da_for_na(da):
    """Return True if ``da`` contains any NaN."""
    nan_mask = da.isnull()
    any_nans = bool(nan_mask.any().values)
    return any_nans


def return_lst_dic_of_unique_storm_idxs(ds):
    """Return one ``{coord: value}`` selector per unique storm in ``ds``.

    The storm coordinates are every coordinate except x, y, model, simtype, link_id and
    node_id. The probe variable is the first of max_flood_depth, max_flow and
    total_inflow_vol present; a dataset carrying none of them raises
    UnboundLocalError.
    """
    lst_coords = []
    for coord in ds.coords:
        if coord not in [
            "x",
            "y",
            "model",
            "simtype",
            "link_id",
            "node_id",
        ]:  # and (len(ds_triton[coord].values)>1):
            lst_coords.append(coord)
    # Read the unique non-spatial coordinate combinations -- one per storm -- off a single
    # probe element, selected by POSITION 1 along x and y, link_id, or node_id, of the
    # first of max_flood_depth / max_flow / total_inflow_vol the dataset carries.
    if "max_flood_depth" in ds.data_vars:
        datavar = "max_flood_depth"
        idx_loc = dict(x=1, y=1)
    elif "max_flow" in ds.data_vars:
        datavar = "max_flow"
        idx_loc = dict(link_id=1)
    elif "total_inflow_vol" in ds.data_vars:
        datavar = "total_inflow_vol"
        idx_loc = dict(node_id=1)
    if "x" in ds.coords and "y" in ds.coords:
        idx_storms = ds.isel(idx_loc)[datavar].to_dataframe().reset_index().set_index(lst_coords).index.unique()
    else:
        idx_storms = ds.isel(idx_loc)[datavar].to_dataframe().reset_index().set_index(lst_coords).index.unique()
    idx_names = idx_storms.names
    lst_dic_storm_sel = []
    for idx in idx_storms:
        dic_sel = dict()
        for i, name in enumerate(idx_names):
            dic_sel[name] = idx[i]
        lst_dic_storm_sel.append(dic_sel)
    return lst_dic_storm_sel
