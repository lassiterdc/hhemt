"""The SWMM family: what the adapters that read a SWMM model declare, in one place.

DR-3's family helper module for the SWMM side of the seam. ``swmm`` and ``tritonswmm``
share one output parser (``hhemt.swmm_output_parser``) and one shape of per-scenario
stores; everything that differs between them is DATA -- the link capacity series' name, the
report the reader insists on, the flow unit it is read in, the four store attributes a
reader writes and the two ``_write_output`` modes it stamps -- and that data is declared
here so neither the parser nor the per-scenario reader compares an adapter key with a
literal (DR-3, the chunk 2.3 boundary rule).

A declaration is registered by the adapter module that owns the key, at import of that
module, exactly as the adapter itself registers with ``registry.register``. A third adapter
of this family therefore adds its own declaration in its own module, and none of these
readers changes: the family is the set of DECLARATIONS, not a list of keys written in core
code.

``hhemt.swmm_output_parser`` reaches a declaration through :func:`family_for`, which
resolves the key through :func:`hhemt.adapters.registry.is_registered` -- so the key grammar,
the unregistered-key refusal and the test-module import are the registry's, and this module
holds no key of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from hhemt.adapters import registry

#: The renderer kind a SWMM-writing adapter declares in ``Descriptor.consolidated_groups``
#: for the link summary it writes. It is how a caller asks "does this adapter read, and
#: therefore write, a SWMM model?" without naming a key: the descriptor is DR-4's record of
#: exactly that fact, and a new SWMM-family adapter declares this group in its own
#: ``declare`` act.
LINK_SUMMARY_RENDERER = "conduit_flow"

#: Public processing-status vocabulary, not adapter identity.
STATUS_KEY = "swmm"

#: The variables the SWMM node and link groups of every adapter in this family carry beyond hhemt's CF tables (DR-8).
#: ``type`` is the string column of the report's Node Inflow Summary and Link Flow Summary
#: (``constants.LST_COL_HEADERS_NODE_FLOW_SUMMARY`` and ``LST_COL_HEADERS_LINK_FLOW_SUMMARY``), the node's or link's
#: SWMM object type; it lands as a data variable on the entity dimension of the summary and the series stores, and the
#: CF tables hold no string variable of the report tables.
REPORT_VOCABULARY: Mapping[str, Mapping[str, str | None]] = {
    "type": {"units": None, "long_name": "SWMM object type of the node or link", "standard_name": None},
}


def resource_evidence(analysis, scen, event_iloc: int, key: str) -> dict:
    """Expected standalone resources and the observed SWMM report threads (G28)."""
    from hhemt.swmm_output_parser import retrieve_swmm_performance_stats_from_rpt

    cfg = analysis.cfg_analysis
    data = retrieve_swmm_performance_stats_from_rpt(scen.scen_paths.swmm_full_rpt_file)
    return {
        "run_mode": "serial" if cfg.n_omp_threads == 1 else "openmp",
        "n_mpi_procs": 1,
        "n_omp_threads": cfg.n_omp_threads or 1,
        "n_gpus": 0,
        "backend_used": "cpu",
        "n_nodes": 1,
        "actual_nTasks": 1,
        "actual_omp_threads": data.get("actual_omp_threads"),
        "actual_gpus": None,
        "actual_total_gpus": None,
        "actual_gpu_backend": "none",
        "actual_distinct_gpus": None,
        "gpu_binding_verdict": None,
        "actual_build_type": "SWMM",
        "actual_cpu": None,
        "actual_gpu": None,
    }


@dataclass(frozen=True, slots=True)
class SwmmFamily:
    """What one SWMM-reading adapter declares to the shared SWMM readers.

    Every field is data the base branched on. The parser reads the first block; the
    per-scenario reader reads the second.

    PARSING
        ``capacity_name``: the link capacity series' name in this model's frame.
        ``report_required``: the report must exist (the summary tables come from it).
        ``cms_only``: the model's flows are read as m3/s with no conversion.
        ``runoff_continuity``: the Runoff Quantity Continuity rows are read.
        ``include_runoff_quality``: runoff quality summaries are parsed.
    STORES
        ``inp_attr`` / ``rpt_attr`` / ``binary_attr``: the ``ScenarioPaths`` attributes of
        the model file, its report and the binary output the series are read from.
        ``binary_attr`` is ``None`` for the model that writes its binary BESIDE the report
        under the same stem, where the reader computes the path from ``rpt_attr`` and
        refuses its absence.
        ``node_series_attr`` / ``link_series_attr`` / ``system_series_attr``: the
        per-scenario time-series stores this model writes; ``None`` for a store it has not.
        ``node_summary_attr`` / ``link_summary_attr``: the per-scenario summaries.
        ``node_mode`` / ``link_mode``: the modes ``_write_output`` stamps on the two
        summaries.
        ``output_note`` / ``summary_note``: how the reader names this model in its progress
        lines ("Processed {output_note} outputs", "Created {summary_note} summaries").
        ``series_attrs``: the per-scenario time-series stores it writes, in the order the
        reclaim drop set lists them.
    """

    key: str
    capacity_name: str
    report_required: bool
    cms_only: bool
    runoff_continuity: bool
    include_runoff_quality: bool
    output_note: str
    summary_note: str
    inp_attr: str
    rpt_attr: str
    binary_attr: str | None
    node_series_attr: str
    link_series_attr: str
    system_series_attr: str | None
    node_summary_attr: str
    link_summary_attr: str
    node_mode: str
    link_mode: str
    series_attrs: tuple[str, ...]
    summary_stems: tuple[str, ...] = ()


_FAMILIES: dict[str, SwmmFamily] = {}


def register(family: SwmmFamily) -> str:
    """Register ``family``, refusing a malformed key and a second declaration of one key."""
    key = registry.validate_key(family.key)
    existing = _FAMILIES.get(key)
    if existing is not None and existing != family:
        raise ValueError(f"SWMM family {key!r} is already declared; refused {family!r}")
    _FAMILIES[key] = family
    return key


def family_for(key: str) -> SwmmFamily:
    """The declaration of the adapter registered under ``key``.

    The registry resolves ``key`` first, so this accepts exactly the keys the seam knows
    (an adapter module is imported, and its declaration registered, by that lookup) and
    refuses an unregistered key with the registry's own message.
    """
    if not registry.is_registered(key):
        raise ValueError(f"family {key!r} is not a registered adapter key; registered keys are {list(registry.keys())}")
    try:
        return _FAMILIES[key]
    except KeyError:
        raise ValueError(
            f"adapter {key!r} reads no SWMM model, so it declares no SWMM family; "
            f"declared SWMM families are {sorted(_FAMILIES)}"
        ) from None


def declares(key: str) -> bool:
    """Whether ``key``'s adapter declared a SWMM family here.

    The non-raising membership test the per-model tables build with: an adapter may WRITE a
    SWMM-output group (its descriptor says so) without having declared the stores this family
    carries -- the seam's test double does -- and :func:`family_for` is entitled to refuse it.
    A table asks ``declares`` first and never routes such a key into the lookup.
    """
    if not registry.is_registered(key):
        return False
    registry.descriptor(key)  # imports the adapter module, which registers its declaration
    return key in _FAMILIES


def families() -> Mapping[str, SwmmFamily]:
    """Every declared family, keyed by adapter key, in the order its module registered."""
    for key in registry.keys():
        # The registry import is what makes a declaration reachable at all: it imports the
        # adapter module, whose import registers the family.
        registry.descriptor(key)
    return dict(_FAMILIES)


def writes_swmm_outputs(key: str) -> bool:
    """Whether the adapter registered under ``key`` reads a SWMM model.

    Read from its descriptor, which is the seam's record of the groups it writes: an adapter
    that reads a SWMM model writes the link summary, and one that reads none declares no
    such group.
    """
    return LINK_SUMMARY_RENDERER in registry.descriptor(key).consolidated_groups
