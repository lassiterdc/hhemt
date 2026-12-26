"""Which time-series variables a run keeps, and the prune that removes the rest from a per-scenario store.

A coupled run writes per-scenario time-series stores for the SWMM nodes, the SWMM links and the gridded TRITON
surface. Each is large, and a downstream user rarely wants every variable. ``analysis_config`` carries one optional
keep-field per kind (``timeseries_keep_swmm_node``, ``timeseries_keep_swmm_link``,
``timeseries_keep_triton_gridded``): ``None`` keeps everything, a string names a toolkit set (``"all"`` or
``"default"``), and a list names variables. This module holds the single table of names those fields select from,
the two toolkit sets, ``resolve_keep``, and the prune. The standalone SWMM model also writes a store of six system
series (the ``swmm_system`` kind); it has no keep-field, is small, and keeps everything.

The domain is a CLOSED table, evaluated from the writers. Regenerate it with::

    grep -n "_OUT_NODE_SERIES\\|_OUT_LINK_SERIES" src/hhemt/swmm_output_parser.py     # SWMM node and link series
    grep -n "TRITON_RAW_VAR_BY_PREFIX" src/hhemt/process_simulation.py                # gridded series

plus ``coupling_exchange_flow``, which the coupled node store gains when ``toggle_coupling_exchange_flow`` is on, the
three per-interval path-3 variables (``path3_volume_pos``, ``path3_volume_neg``, ``nonconverged_steps``) it gains when
the coupling diagnostics are on, the two per-interval open-water outfall series (``outfall_stage_m``,
``outfall_discharge_m3s``) it gains when the analysis lists a driven-stage outfall, and the two pollutant series a
water-quality model adds.

``"default"`` is family-conditional. Gridded: every variable except ``max_flood_depth``, ``unit_discharge_x`` and
``unit_discharge_y`` (their peaks live in the summary). SWMM node of the coupled family: every variable except
``flooding``, which in the coupled build is the growth rate of volume stored above a node's full volume and not water
lost from the network. SWMM node of the standalone family, and SWMM link of every family: ``"default"`` equals
``"all"``. The series ``volume``, ``lateral_inflow`` and ``link_volume`` are in ``"default"`` for every family. The
``swmm_system`` kind belongs to the standalone family alone, and its ``"default"`` equals ``"all"``.

Variables WITHOUT the kind's time dimension are static (``is_coupling_node``, the per-node statistics, the run-level
variables) and are outside the selection: never pruned, whatever a keep-list says. The property, not a list, defines
them, so a static variable a later change adds is covered without an edit here.

The observation-point variables (``point_flood_depth``, ``point_unit_discharge_x``, ``point_unit_discharge_y``) ride in
the gridded store on their own ``point_elapsed_s`` dimension, not on ``timestep``, so they are outside the
``triton_gridded`` kind by the same property and ``timeseries_keep_triton_gridded`` never selects or prunes them.

The prune is applied after the scenario's summary store is written, because the summaries need every series, and it
never removes a variable outside this table. It is restartable: the pruned names are recorded in the store's
``timeseries_pruned_variables`` attribute BEFORE any array is deleted, so an interrupted prune is recognisable and a
re-run completes it, and a summary rebuilt from a pruned store is refused (``ProcessingError``) instead of silently
losing the statistics of the removed series.
"""

from __future__ import annotations

import contextvars
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from hhemt.constants import LST_SWMM_SYSTEM_SERIES
from hhemt.exceptions import ProcessingError
from hhemt.utils import CallTimeTable, consolidate_zarr_store, write_netcdf, zarr_store_has_index

__all__ = [
    "DOMAIN",
    "FAMILIES_BY_KIND",
    "KINDS",
    "PRUNED_ATTR",
    "SET_NAMES",
    "TIME_DIM_BY_KIND",
    "keep_setting",
    "prune_timeseries_store",
    "pruned_variables",
    "resolve_keep",
]

Kind = Literal["swmm_node", "swmm_link", "swmm_system", "triton_gridded"]
Family = str  # Family names come from the registered adapters, not a closed core type.

KINDS: tuple[str, ...] = ("swmm_node", "swmm_link", "swmm_system", "triton_gridded")
SET_NAMES: tuple[str, ...] = ("all", "default")

#: The store attribute that records which variables a prune removed.
PRUNED_ATTR = "timeseries_pruned_variables"

#: The dimension whose presence makes a variable time-variant, per kind.
TIME_DIM_BY_KIND: dict[str, str] = {
    "swmm_node": "date_time",
    "swmm_link": "date_time",
    "swmm_system": "date_time",
    "triton_gridded": "timestep",
}


def _families_by_kind() -> dict[str, tuple[str, ...]]:
    """The model families that write a store of each kind, derived from the adapters (DR-3).

    An adapter declares the time-series stores it writes in ``_triton_family`` (its gridded
    store) or ``_swmm_family`` (its node, link and system stores); this table turns those
    declarations into "which families write this kind". Nothing here spells a family, and an
    adapter that declared no family of a kind contributes nothing to it.

    BOTH orders are the base's, deterministically: the KIND order is ``KINDS``' own, because
    ``validation._validate_timeseries_keep`` emits its errors in it and ``_domain``'s message
    prints this dict; the family order puts the coupled family first and then follows
    registration order, which is the base's ``(tritonswmm, swmm_only)`` /
    ``(tritonswmm, triton_only)``. Neither order comes from a set's iteration.
    """
    from hhemt.adapters import _swmm_family, _triton_family, registry

    family_kinds: dict[str, set[str]] = {}
    ordered_families: list[str] = []
    coupled_families: set[str] = set()
    for key in registry.keys():
        try:
            descriptor = registry.descriptor(key)
        except registry.AdapterLicenseError:
            # Preflight records this refusal; a table must not resolve the refused
            # adapter again and turn accumulated findings into an exception.
            continue
        declares_triton = _triton_family.declares(key)
        declares_swmm = _swmm_family.declares(key)
        if not (declares_triton or declares_swmm):
            continue
        family = registry.family_for(key)
        if family not in ordered_families:
            ordered_families.append(family)
        kinds = family_kinds.setdefault(family, set())
        if declares_triton:
            kinds.add("triton_gridded")
        if declares_swmm:
            kinds.update({"swmm_node", "swmm_link"})
            if _swmm_family.family_for(key).system_series_attr is not None:
                kinds.add("swmm_system")
        if descriptor.is_coupled:
            coupled_families.add(family)
    rank = {family: (0 if family in coupled_families else 1, index) for index, family in enumerate(ordered_families)}
    return {
        kind: tuple(sorted((f for f in ordered_families if kind in family_kinds[f]), key=lambda f: rank[f]))
        for kind in KINDS
        if any(kind in kinds for kinds in family_kinds.values())
    }


#: The model families that write a store of each kind, read at CALL time (``utils.CallTimeTable``)
#: so a SWMM-family adapter registered after this module's import is seen.
FAMILIES_BY_KIND: Mapping[str, tuple[str, ...]] = CallTimeTable(_families_by_kind)

#: The per-interval path-3 account the coupled node store gains for the coupling diagnostics (T1b); selectable like
#: ``coupling_exchange_flow``. Spelled here, not imported, so this module stays free of the processing import graph.
_COUPLING_DIAGNOSTIC_NODE = ("path3_volume_pos", "path3_volume_neg", "nonconverged_steps")
#: The per-interval stage and discharge of a driven-stage open-water outfall, which the coupled node store gains when
#: ``swmm_open_water_outfalls`` lists one; selectable like ``coupling_exchange_flow``.
_OPEN_WATER_OUTFALL_NODE = ("outfall_stage_m", "outfall_discharge_m3s")
_NODE_COMMON = ("depth", "head", "inflow_flow", "flooding", "volume", "lateral_inflow", "pollutant_conc")
_LINK_COMMON = ("flow", "velocity", "link_depth", "link_volume", "link_pollutant_conc")
_GRIDDED = ("flood_depth", "max_flood_depth", "unit_discharge_x", "unit_discharge_y")
_SYSTEM = tuple(LST_SWMM_SYSTEM_SERIES)


def _family_declarations() -> dict[str, dict[str, object]]:
    """Per family: its link capacity name, whether it couples, and whether it writes a system store.

    Read from the adapters' family declarations, so a family that is not one of the three
    in-tree ones is described by its OWN declaration rather than by a table key written here.
    An adapter that declared no family contributes nothing.
    """
    from hhemt.adapters import _swmm_family, _triton_family, registry

    out: dict[str, dict[str, object]] = {}
    for key in registry.keys():
        try:
            descriptor = registry.descriptor(key)
        except registry.AdapterLicenseError:
            # Match the family-by-kind table: refused adapters supply no domain.
            # Direct registry resolution remains fail-fast.
            continue
        declares_swmm = _swmm_family.declares(key)
        declares_triton = _triton_family.declares(key)
        if not (declares_swmm or declares_triton):
            continue
        family = registry.family_for(key)
        entry = out.setdefault(family, {"capacity_name": None, "coupled": False, "system": False})
        if declares_swmm:
            spec = _swmm_family.family_for(key)
            entry["capacity_name"] = spec.capacity_name
            entry["system"] = bool(entry["system"]) or spec.system_series_attr is not None
        entry["coupled"] = bool(entry["coupled"]) or descriptor.is_coupled
    return out


def _domain_tables() -> tuple[dict[tuple[str, str], tuple[str, ...]], dict[tuple[str, str], tuple[str, ...]]]:
    """``DOMAIN`` and ``_DEFAULT_EXCLUDED``, derived from the declarations at CALL time.

    Every entry is built from what the family's own adapter declared, so a newly registered
    family of the SWMM kind has a domain without an edit here: its link domain carries the
    capacity series name its declaration gives, its node domain gains the coupling variables
    exactly when its adapter couples, and the default exclusions follow the same two facts.
    Kind order is ``KINDS``' and family order is ``FAMILIES_BY_KIND``'s, so the derived tables
    read in the base's order.
    """
    declarations = _family_declarations()
    domain: dict[tuple[str, str], tuple[str, ...]] = {}
    excluded: dict[tuple[str, str], tuple[str, ...]] = {}
    for kind in KINDS:
        for family in FAMILIES_BY_KIND.get(kind, ()):
            declared = declarations.get(family, {"capacity_name": None, "coupled": False, "system": False})
            coupled = bool(declared["coupled"])
            if kind == "swmm_node":
                domain[(kind, family)] = (
                    (*_NODE_COMMON, "coupling_exchange_flow", *_COUPLING_DIAGNOSTIC_NODE, *_OPEN_WATER_OUTFALL_NODE)
                    if coupled
                    else _NODE_COMMON
                )
                if coupled:
                    excluded[(kind, family)] = ("flooding",)
            elif kind == "swmm_link":
                capacity = declared["capacity_name"]
                domain[(kind, family)] = (*_LINK_COMMON, str(capacity)) if capacity else _LINK_COMMON
            elif kind == "swmm_system":
                domain[(kind, family)] = _SYSTEM
            elif kind == "triton_gridded":
                domain[(kind, family)] = _GRIDDED
                excluded[(kind, family)] = ("max_flood_depth", "unit_discharge_x", "unit_discharge_y")
    return domain, excluded


def _domains() -> dict[tuple[str, str], tuple[str, ...]]:
    return _domain_tables()[0]


def _default_excluded() -> dict[tuple[str, str], tuple[str, ...]]:
    return _domain_tables()[1]


#: (kind, family) -> every selectable variable, in a fixed order. Read at CALL time
#: (``utils.CallTimeTable``), so a family registered after this module's import is described by
#: its own declaration instead of raising "no time-series store of that kind".
DOMAIN: Mapping[tuple[str, str], tuple[str, ...]] = CallTimeTable(_domains)

_DEFAULT_EXCLUDED: Mapping[tuple[str, str], tuple[str, ...]] = CallTimeTable(_default_excluded)


def _domain(kind: str, family: str) -> tuple[str, ...]:
    """The domain of ``(kind, family)``, refusing a pair no model writes."""
    try:
        return DOMAIN[(kind, family)]
    except KeyError:
        raise ValueError(
            f"no time-series store of kind {kind!r} exists for model family {family!r}; "
            f"families by kind: {FAMILIES_BY_KIND}"
        ) from None


def keep_setting(cfg, kind: str):
    """The keep-field of one kind read from an analysis config, or None when the config has no such field.

    The three fields are named literally here so that a search for a field name finds the reads. The None default
    serves config stand-ins that do not carry the fields. The ``swmm_system`` kind has no field, so it always reads
    None, which keeps all six series.
    """
    if kind == "swmm_node":
        return getattr(cfg, "timeseries_keep_swmm_node", None)
    if kind == "swmm_link":
        return getattr(cfg, "timeseries_keep_swmm_link", None)
    if kind == "triton_gridded":
        return getattr(cfg, "timeseries_keep_triton_gridded", None)
    if kind == "swmm_system":
        return None
    raise KeyError(f"unknown time-series kind {kind!r}; the kinds are {sorted(FAMILIES_BY_KIND)}")


def _blank_to_none(value):
    """Map a blank keep-field to None: an empty or whitespace-only string, or an empty list, means keep everything."""
    if isinstance(value, str) and not value.strip():
        return None
    if value is not None and not isinstance(value, str) and len(list(value)) == 0:
        return None
    if isinstance(value, str):
        return value.strip()
    return value


def resolve_keep(kind: str, family: str, value: str | Sequence[str] | None) -> tuple[str, ...]:
    """The variable names a keep-field selects for one kind and model family.

    Parameters
    ----------
    kind : {"swmm_node", "swmm_link", "swmm_system", "triton_gridded"}
    family : {"tritonswmm", "swmm_only", "triton_only"}
    value : None, str or sequence of str
        ``None``, a blank string, an empty list and ``"all"`` give the whole domain (a blank keep-field
        keeps everything, as the config description and scope S6 state); ``"default"`` gives the
        family-conditional set; a sequence gives its names, in the order written, repeats dropped, each family
        keeping the names it writes.

    Returns
    -------
    tuple of str

    Raises
    ------
    ValueError
        For a set name that is neither ``"all"`` nor ``"default"``, for a listed name outside the domain, or for a
        (kind, family) pair no model writes. Each message names the domain.
    """
    domain = _domain(kind, family)
    value = _blank_to_none(value)
    if value is None or (isinstance(value, str) and value == "all"):
        return domain
    if isinstance(value, str):
        if value == "default":
            excluded = set(_DEFAULT_EXCLUDED.get((kind, family), ()))
            return tuple(v for v in domain if v not in excluded)
        raise ValueError(
            f"{value!r} is not a toolkit set for {kind} ({family}); the sets are {SET_NAMES}, or list variables "
            f"from the domain {domain}"
        )
    names = list(dict.fromkeys(str(v) for v in value))
    # A list is shared by every family that writes the kind, so it is admitted over their UNION (as preflight
    # does) and each family keeps the part of it that family writes.
    union = {v for f in FAMILIES_BY_KIND[kind] for v in DOMAIN[(kind, f)]}
    outside = [v for v in names if v not in union]
    if outside:
        raise ValueError(f"{outside} are outside the {kind} domain for {family}: {domain}")
    return tuple(v for v in names if v in domain)


def pruned_variables(path: Path) -> tuple[str, ...]:
    """The variables recorded as pruned from the store at ``path``; empty when none, or when the store is absent."""
    path = Path(path)
    if not path.exists():
        return ()
    if path.suffix == ".zarr":
        import zarr

        value = dict(zarr.open_group(str(path), mode="r").attrs).get(PRUNED_ATTR)
    else:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            value = ds.attrs.get(PRUNED_ATTR)
    if value is None:
        return ()
    return tuple(str(v) for v in np.atleast_1d(value))


def _to_prune(ds: xr.Dataset, kind: str, family: str, keep: Sequence[str]) -> list[str]:
    """Time-variant variables of ``ds`` that are in the domain and not in ``keep``."""
    time_dim = TIME_DIM_BY_KIND[kind]
    domain = set(_domain(kind, family))
    return [v for v in ds.data_vars if time_dim in ds[v].dims and v in domain and v not in set(keep)]


#: The scope directory (a scenario folder) whose disk-use sentinel a prune's deletions are accounted against, set
#: for the duration of one ``prune_timeseries_store`` call. A context variable rather than a parameter so that
#: ``_delete_zarr_array`` keeps its two-argument form, which callers patch to interrupt a prune.
_ACCOUNT_SCOPE: contextvars.ContextVar[Path | None] = contextvars.ContextVar("timeseries_prune_scope", default=None)


def _delete_zarr_array(group, name: str) -> None:
    """Delete one array from an open zarr group (its directory and chunk files go with it).

    With an accounting scope set, the array directory is removed through ``du_sentinels.delete_and_account``, the
    toolkit's one deletion tool, so the scenario's disk-use sentinel loses exactly the bytes removed; without a scope
    (a store outside any scenario) the zarr API deletes it. The consolidated index is rebuilt by the caller.
    """
    scope = _ACCOUNT_SCOPE.get()
    if scope is None:
        del group[name]
        return
    from hhemt.du_sentinels import delete_and_account

    delete_and_account([Path(group.store.root) / group.path / name], scope_dir=scope, scope="scenario")


def prune_timeseries_store(
    path: Path, kind: str, family: str, keep: Sequence[str], *, scope_dir: Path | None = None
) -> tuple[str, ...]:
    """Remove from the store at ``path`` the time-variant domain variables that ``keep`` does not name.

    Parameters
    ----------
    path : pathlib.Path
        A per-scenario time-series store, ``*.zarr`` or NetCDF.
    kind, family : str
        As for ``resolve_keep``.
    keep : sequence of str
        The resolved keep-list (``resolve_keep`` output).
    scope_dir : pathlib.Path, optional
        The scenario folder that owns the store. When given, the zarr array deletions are accounted against its
        ``_status/_du.json`` through ``du_sentinels.delete_and_account``. A NetCDF prune is a replace that shrinks the
        file, which no deletion tool accounts; the scenario's next ``consolidate_scenario`` re-derives the total, so
        until then the sentinel reads high, the safe direction.

    Returns
    -------
    tuple of str
        The names removed by THIS call (empty when nothing remained to remove, which is also how a completed prune
        reads on a second call).

    Notes
    -----
    Zarr: ``timeseries_pruned_variables`` is written FIRST (the union with any earlier value), then the arrays are
    deleted, then the consolidated index is rebuilt, so an interrupted prune is recognisable from the attribute and
    re-running it finishes the job and ends in the same state as an uninterrupted one. NetCDF: the kept variables are
    written to a temporary sibling file that replaces the original with ``os.replace``, because ``write_netcdf`` has
    no temp-and-rename and a crash mid-write would leave a partial file where the only copy of the series was.
    """
    path = Path(path)
    if not path.exists():
        raise ProcessingError("prune a time-series store", path, "the store does not exist")
    if path.suffix == ".zarr":
        token = _ACCOUNT_SCOPE.set(Path(scope_dir) if scope_dir is not None else None)
        try:
            return _prune_zarr(path, kind, family, keep)
        finally:
            _ACCOUNT_SCOPE.reset(token)
    return _prune_netcdf(path, kind, family, keep)


def _prune_zarr(path: Path, kind: str, family: str, keep: Sequence[str]) -> tuple[str, ...]:
    import zarr

    indexed = zarr_store_has_index(path)
    with xr.open_zarr(path, consolidated=indexed, chunks=None) as ds:
        doomed = _to_prune(ds, kind, family, keep)
    if not doomed:
        return ()
    group = zarr.open_group(str(path), mode="r+")
    # An earlier interrupted prune may have recorded a name this call's list keeps; a name the store still holds
    # and is not about to delete must not be recorded as pruned.
    still_present = set(group.array_keys()) - set(doomed)
    recorded = sorted((set(pruned_variables(path)) | set(doomed)) - still_present)
    group.attrs[PRUNED_ATTR] = recorded
    try:
        for name in doomed:
            _delete_zarr_array(group, name)
    finally:
        if indexed:
            consolidate_zarr_store(path)
    return tuple(doomed)


def _prune_netcdf(path: Path, kind: str, family: str, keep: Sequence[str]) -> tuple[str, ...]:
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        doomed = _to_prune(opened, kind, family, keep)
        if not doomed:
            return ()
        kept = opened.drop_vars(doomed).load()
    kept.attrs[PRUNED_ATTR] = sorted(set(pruned_variables(path)) | set(doomed))
    temporary = path.with_name(path.name + ".prune.tmp")
    try:
        write_netcdf(kept, temporary)
        os.replace(temporary, path)
    except BaseException:
        if temporary.exists():
            # EXEMPT-DU: transient-intermediate
            temporary.unlink()
        raise
    return tuple(doomed)
