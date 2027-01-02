"""Per-field path-rewrite policy table for bundle emission.

Every Pydantic ``Path`` (or ``Optional[Path]``) field declared on
``analysis_config`` and ``system_config`` must appear in
``_PATH_FIELD_POLICY``. The ``test_all_path_fields_have_policy`` test
asserts this exhaustively — a new Path field added to either config
without a corresponding policy entry fails the test loudly rather than
silently leaking an absolute path into the bundle.
"""

from __future__ import annotations

import copy
import typing
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class PathPolicy(StrEnum):
    """Policy applied to a Pydantic ``Path``-typed cfg field at emit time."""

    BUNDLE_RELATIVE = "bundle_relative"
    """Rewrite the absolute path to its ``analysis_dir``-relative form.

    If the source file is outside ``analysis_dir`` (e.g., DEM, weather
    timeseries, SWMM templates that live elsewhere on HPC), the value
    is set to ``external/{filename}`` mirroring the
    ``_harvest_sources`` fallback. No fail-fast — input files
    routinely live outside ``analysis_dir``.
    """

    BUNDLE_RELATIVE_OR_NONE = "bundle_relative_or_None"
    """If the field is ``None``, preserve as ``None``; otherwise apply
    ``BUNDLE_RELATIVE`` semantics."""

    BUNDLE_RELATIVE_LIST = "bundle_relative_list"
    """``list[Path]`` field: apply ``BUNDLE_RELATIVE`` semantics element-wise.

    A ``None`` or empty list serializes to ``[]``. Each element is routed
    through the same absolute-to-relative rewrite as the scalar
    ``BUNDLE_RELATIVE`` policy (``analysis_root`` first, then
    ``system_root``, then ``external/{filename}`` fallback). Required for
    ``static_plot_configs``: the scalar policies only handle a single
    ``str`` value and would pass a non-empty list through unrewritten,
    leaking absolute paths into the bundle.
    """

    FORCED_DOT = "forced_dot"
    """Set to ``"."`` unconditionally. Bundle invariant:
    ``bundle_root == {system_directory|analysis_dir}`` at consume."""

    HELPER_RESOLVED = "helper_resolved"
    """Path is computed by a helper at consume time and is not stored
    statically in the cfg. Not used in the Phase 1 policy table; reserved
    for fields that may move to runtime-derived resolution in later phases."""

    IS_NONE_ACCEPTABLE = "is_None_acceptable"
    """Set to ``None`` at emit time regardless of the original value.

    Host-specific binary/python paths are irrelevant at report-regen
    time (no simulation re-runs); ``None`` is preferred to a stale
    absolute path leaking into the bundle.
    """


#: Path locations nested inside a sub-model field, keyed by that field. A name is dotted, and ``key[*]``
#: fans out over a list (``get_path_field``). ``enumerate_path_fields`` lists these beside the top-level Path
#: fields of a model that declares the sub-model, so the policy, the rewrite and the harvest see each one.
_NESTED_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    "surface_preparation": (
        "surface_preparation.sources[*].path",
        "surface_preparation.footprints.path",
        "surface_preparation.storage.fill_layer",
    ),
    # Adapter key, then declared input name, then element kind: each leaf is one CSV.
    "supplementary_inputs": ("supplementary_inputs.{*}.{*}.{*}",),
    "prebuilt_model_directories": ("prebuilt_model_directories.{*}.path",),
    "initial_condition": ("initial_condition.path", "initial_condition.polygons"),
    "hecras_mesh": ("hecras_mesh.breaklines[*].path", "hecras_mesh.refinement_regions[*].path"),
}

#: Path leaves of the two config models that carry NO policy, each with the reason. Every other Path leaf is in
#: ``_PATH_FIELD_POLICY``; ``tests/test_bundle_member_configs.py`` walks the models and fails on a leaf in neither.
_PATH_LEAF_REASONS: dict[str, str] = {
    "solver_images.{*}.{*}.engine_dir": "names an engine installed outside the toolkit, not an input to carry",
}

# Per-field policy table. Keys mirror the Pydantic field names on
# system_config and analysis_config verbatim, plus the nested names of ``_NESTED_PATH_FIELDS``.
_PATH_FIELD_POLICY: dict[str, PathPolicy] = {
    # ---- system_config (13 Path fields) -------------------------------
    "system_directory": PathPolicy.FORCED_DOT,
    "watershed_gis_polygon": PathPolicy.BUNDLE_RELATIVE,
    "surface_preparation.sources[*].path": PathPolicy.BUNDLE_RELATIVE_LIST,
    "surface_preparation.footprints.path": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "surface_preparation.storage.fill_layer": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "supplementary_inputs.{*}.{*}.{*}": PathPolicy.BUNDLE_RELATIVE_LIST,
    "hecras_mesh.breaklines[*].path": PathPolicy.BUNDLE_RELATIVE_LIST,
    "hecras_mesh.refinement_regions[*].path": PathPolicy.BUNDLE_RELATIVE_LIST,
    "landuse_lookup_file": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "SWMM_model": PathPolicy.BUNDLE_RELATIVE,
    "swmm_coupling_nodes_file": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "landuse_raster": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "observation_points": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "SWMM_software_directory": PathPolicy.IS_NONE_ACCEPTABLE,
    "TRITONSWMM_software_directory": PathPolicy.IS_NONE_ACCEPTABLE,
    "subcatchment_raingage_mapping": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    # ---- analysis_config (Path fields) --------------------------------
    # Phase-4 (4d): python_path retired off analysis_config (no longer a Path field).
    "weather_timeseries": PathPolicy.BUNDLE_RELATIVE,
    "external_boundary_gis": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "weather_event_summary_csv": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "sensitivity_analysis": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "weather_event_windows_csv": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "weather_events_to_simulate": PathPolicy.BUNDLE_RELATIVE,
    "initial_condition.path": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "initial_condition.polygons": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "TRITON_initial_qx_raster": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "TRITON_initial_qy_raster": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "manhole_table": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "analysis_dir": PathPolicy.FORCED_DOT,
    "experiment_cfg_yaml": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "brand_theme": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "dataset_license_file": PathPolicy.BUNDLE_RELATIVE_OR_NONE,
    "static_plot_configs": PathPolicy.BUNDLE_RELATIVE_LIST,
    "prebuilt_model_directories.{*}.path": PathPolicy.BUNDLE_RELATIVE_LIST,
}


#: Path policies whose fields name a bundle-carried input file (self-contained emit).
#: FORCED_DOT (analysis_dir / system_directory) are directory markers, IS_NONE_ACCEPTABLE
#: (software dirs) are nulled and never bundled, HELPER_RESOLVED is runtime-derived — none
#: names a file to carry. Lives HERE rather than in ``_emit.py`` so
#: ``config/bundle_exclude.py`` can import it without importing ``hhemt.bundle._emit``:
#: ``config/reprex_taxonomy.py`` documents the invariant that no module reachable from
#: ``hhemt.bundle.__init__`` may import ``hhemt.config.*``, and this module is the leaf.
_SELF_CONTAINED_POLICIES = frozenset(
    {
        PathPolicy.BUNDLE_RELATIVE,
        PathPolicy.BUNDLE_RELATIVE_OR_NONE,
        PathPolicy.BUNDLE_RELATIVE_LIST,
    }
)

#: The analysis-root copy of the system's surface provenance record (DR-11), and the sidecar holding its
#: sha256. The analysis binds the copy when it takes up its prepared surface; the DEM processing section
#: reads it and declares both files as sources of its figure, so the bundle harvest of declared sources
#: ships them to the same analysis-relative names at the bundle root. Neither is a config ``Path`` field,
#: so neither belongs in ``_PATH_FIELD_POLICY``; the names live in this leaf module so the binder, the
#: renderer and the bundle read one spelling.
SURFACE_RECORD_FILENAME = "surface_record.json"
SURFACE_RECORD_SHA256_FILENAME = "surface_record.json.sha256"

#: The analysis-root files a bundle ships for the surface record, in shipping order.
BUNDLE_SHIPPED_SURFACE_FILES: tuple[str, ...] = (SURFACE_RECORD_FILENAME, SURFACE_RECORD_SHA256_FILENAME)

#: A retrieval cache's manifest is ``{system_directory}/surface/retrieved/{descriptor key}/manifest.json``. Every
#: descriptor writes the same filename, so the generic ``external/{filename}`` archive name would make two descriptors'
#: manifests collide. A bundle archives each under its descriptor key instead, and the licensing subsection of the
#: metadata report reads it from there when the live cache is absent.
RETRIEVAL_MANIFEST_FILENAME = "manifest.json"
_RETRIEVAL_CACHE_DIRNAME = "retrieved"


def retrieval_manifest_key(path: Path) -> str | None:
    """The descriptor key of a retrieval manifest at ``path``, or None when ``path`` is not one."""
    if path.name == RETRIEVAL_MANIFEST_FILENAME and path.parent.parent.name == _RETRIEVAL_CACHE_DIRNAME:
        return path.parent.name
    return None


def bundled_retrieval_manifest_rel(key: str) -> Path:
    """Where a bundle holds the retrieval manifest of descriptor ``key``, relative to the bundle root."""
    return Path("external") / _RETRIEVAL_CACHE_DIRNAME / key / RETRIEVAL_MANIFEST_FILENAME


@dataclass(frozen=True)
class ExcludableInput:
    """One row of the ADR-20 excludable-input catalog.

    ``excludable=False`` means the field is carried self-contained and MAY NOT be opted
    out — it is still catalogued (the bidirectional guard test demands total coverage of
    ``_SELF_CONTAINED_POLICIES``) but ``BundleExcludeConfig`` rejects it.
    """

    description: str
    reproducibility_cost: str
    excludable: bool = True


#: ADR-20 (as amended 2026-07-14): the documented menu an operator authors an exclude-config
#: against (``hhemt bundle --list-excludable``). TOTAL over every cfg field whose
#: ``_PATH_FIELD_POLICY`` is in ``_SELF_CONTAINED_POLICIES`` — enforced bidirectionally by
#: ``test_all_self_contained_fields_have_catalog_entry``, mirroring
#: ``test_all_path_fields_have_policy``. A new self-contained Path field therefore CANNOT be
#: added without a catalog entry.
_EXCLUDABLE_CATALOG: dict[str, ExcludableInput] = {
    # ---- system_config ----
    "surface_preparation.sources[*].path": ExcludableInput(
        description="The local terrain files of the surface sources, one per source that names a path.",
        reproducibility_cost=(
            "Usually the single largest input. Excluding it makes the bundle unrunnable "
            "without a successful input_deposit fetch — the terrain IS the experiment."
        ),
    ),
    "surface_preparation.footprints.path": ExcludableInput(
        description="The local building-footprint file, when the surface preparation stanza names one.",
        reproducibility_cost=(
            "Modest. Excluding it makes a reproduced run need an input_deposit fetch before the footprint "
            "layer can be built."
        ),
    ),
    "surface_preparation.storage.fill_layer": ExcludableInput(
        description="The storage-fill polygon layer of the surface preparation, when the stanza has a storage section.",
        reproducibility_cost=(
            "Small. Excluding it makes a reproduced run need an input_deposit fetch before the terrain can be filled."
        ),
    ),
    "supplementary_inputs.{*}.{*}.{*}": ExcludableInput(
        description="The per-element CSVs an adapter reads beside the SWMM model (a LIST, one per input).",
        reproducibility_cost=(
            "Small. Excluding them makes a reproduced run need an input_deposit fetch before the adapter can prepare."
        ),
    ),
    "hecras_mesh.breaklines[*].path": ExcludableInput(
        description="The breakline files of the HEC-RAS variable mesh, one per entry of hecras_mesh.breaklines.",
        reproducibility_cost=(
            "Small. Excluding them makes a reproduced variable mesh need a fetch route, because the breaklines "
            "decide where HEC-RAS places its cells."
        ),
    ),
    "hecras_mesh.refinement_regions[*].path": ExcludableInput(
        description="The refinement-region files of the HEC-RAS variable mesh, one per entry of "
        "hecras_mesh.refinement_regions.",
        reproducibility_cost=(
            "Small. Excluding them makes a reproduced variable mesh need a fetch route, because the regions "
            "decide where HEC-RAS places its cells."
        ),
    ),
    "prebuilt_model_directories.{*}.path": ExcludableInput(
        description="The prebuilt model directories of the analysis, one per adapter key that names one (DR-15).",
        reproducibility_cost=(
            "Can be as large as the solver inputs themselves. Excluding it makes a reproduced run need an "
            "input_deposit fetch before the adapter's prebuilt products can be copied."
        ),
    ),
    "watershed_gis_polygon": ExcludableInput(
        description="Watershed boundary polygon used to clip the DEM/landuse rasters.",
        reproducibility_cost="Small; excluding it buys almost no space and adds a fetch dependency.",
    ),
    "landuse_raster": ExcludableInput(
        description="Landuse raster the spatially-varying Manning's n grid is built from.",
        reproducibility_cost=(
            "Large. Excluding it blocks Manning's preprocessing when toggle_use_constant_mannings=False."
        ),
    ),
    "landuse_lookup_file": ExcludableInput(
        description="Landuse-code -> Manning's n lookup table.",
        reproducibility_cost="Tiny; excluding it buys no space. Almost never worth a fetch dependency.",
    ),
    "SWMM_model": ExcludableInput(
        description="The plain runnable SWMM .inp model the coupled, hydrology and standalone models derive from.",
        reproducibility_cost=(
            "Modest in size but load-bearing: no SWMM model can be derived without it. "
            "This is the field to exclude for a LICENSED or proprietary municipal network — "
            "omit contentUrl and supply a citation naming how to obtain it."
        ),
    ),
    "swmm_coupling_nodes_file": ExcludableInput(
        description=(
            "Coupling-node list (swmm_coupling_mode: list): the SWMM junctions the coupled model exchanges water at."
        ),
        reproducibility_cost=(
            "Tiny, and it DEFINES the coupled set; excluding it blocks the coupled run. Exclude "
            "it only together with the SWMM_model network it names (for example a licensed network)."
        ),
    ),
    "subcatchment_raingage_mapping": ExcludableInput(
        description="Subcatchment -> raingage mapping table.",
        reproducibility_cost="Tiny; excluding it buys no space.",
    ),
    "observation_points": ExcludableInput(
        description="Observation-point CSV (id,x,y): where TRITON records depth and unit discharge through time.",
        reproducibility_cost=(
            "Tiny; excluding it buys no space and drops the observation series from a reproduced run. Without "
            "it the points cannot be re-derived, because the file's row order is the points' identity."
        ),
    ),
    # ---- analysis_config ----
    "weather_timeseries": ExcludableInput(
        description="Gridded precipitation / weather forcing the simulations are driven by.",
        reproducibility_cost=(
            "Typically the second-largest input after the DEM, and often the best exclusion "
            "candidate for an oversized bundle. The run cannot start without it."
        ),
    ),
    "initial_condition.path": ExcludableInput(
        description="The supplied initial-condition raster (ESRI ASCII grid) the models start from, when the "
        "analysis's initial_condition is a supplied raster.",
        reproducibility_cost=(
            "As large as the processed DEM. Excluding it makes a reproduced run start dry, which is a different "
            "experiment; exclude it only with a fetch route for the file."
        ),
    ),
    "initial_condition.polygons": ExcludableInput(
        description="The open-water polygon layer the initial water surface is seeded from, when the analysis's "
        "initial_condition seeds from open water.",
        reproducibility_cost=(
            "Small. Excluding it makes a reproduced run need an input_deposit fetch before the initial water "
            "surface can be seeded."
        ),
    ),
    "TRITON_initial_qx_raster": ExcludableInput(
        description="Initial unit-discharge raster in x (ESRI ASCII grid) TRITON starts from.",
        reproducibility_cost=(
            "As large as the processed DEM. Excluding it makes a reproduced run start with no flow, which is a "
            "different experiment; exclude it only with a fetch route for the file."
        ),
    ),
    "TRITON_initial_qy_raster": ExcludableInput(
        description="Initial unit-discharge raster in y (ESRI ASCII grid) TRITON starts from.",
        reproducibility_cost=(
            "As large as the processed DEM. Excluding it makes a reproduced run start with no flow, which is a "
            "different experiment; exclude it only with a fetch route for the file."
        ),
    ),
    "manhole_table": ExcludableInput(
        description="Per-node manhole table: each coupling node's manhole diameter and loss coefficient.",
        reproducibility_cost=(
            "Tiny, and it defines the per-node values. A bundle without the table cannot reproduce the per-node "
            "manhole values, so a reproduced run takes the constants or is refused; exclude it only with a fetch "
            "route for the file."
        ),
    ),
    "weather_events_to_simulate": ExcludableInput(
        description="The event list (which storms/windows to simulate).",
        reproducibility_cost="Tiny, and it defines the ensemble. Excluding it buys no space.",
    ),
    "weather_event_summary_csv": ExcludableInput(
        description="Per-event summary table used by reporting.",
        reproducibility_cost="Small; excluding it degrades reporting rather than the run.",
    ),
    "external_boundary_gis": ExcludableInput(
        description="Boundary line the water-level forcing is applied along.",
        reproducibility_cost="Small; excluding it blocks the coastal boundary condition.",
    ),
    "sensitivity_analysis": ExcludableInput(
        description="Sensitivity-analysis specification (the SA design).",
        reproducibility_cost="Small; excluding it blocks a sensitivity re-run.",
    ),
    "weather_event_windows_csv": ExcludableInput(
        description="Per-event simulation windows. Tiny; the run cannot start without it.",
        reproducibility_cost=(
            "Never a sensible exclusion. Without it a regenerated bundle has no declared "
            "window, so every per-sim hydrology panel loses its clip."
        ),
    ),
    "experiment_cfg_yaml": ExcludableInput(
        description="Primary analysis config the per-analysis configs derive from.",
        reproducibility_cost="Tiny; excluding it buys no space.",
    ),
    "static_plot_configs": ExcludableInput(
        description="Static-plot configuration files (a LIST — one input_deposit block per element).",
        reproducibility_cost="Tiny; excluding them degrades reporting only.",
    ),
    "brand_theme": ExcludableInput(
        description="Brand/theme YAML for report styling.",
        reproducibility_cost=(
            "NOT EXCLUDABLE. _emit_resolved_brand_theme rewrites the bundled cfg to point at "
            "the emitted brand_theme.resolved.yaml sidecar, so an exclusion here would emit an "
            "input_deposit block that no consumer ever fetches — a dangling by-reference record."
        ),
        excludable=False,
    ),
    "dataset_license_file": ExcludableInput(
        description=(
            "License-details YAML naming the dataset's license ('name', optional 'link') when it "
            "is not one of the seven SPDX ids the config field accepts."
        ),
        reproducibility_cost=(
            "Tiny in bytes, and NOT EXCLUDABLE. The file IS the dataset's terms of use: a "
            "deposit or a re-rendered report that recovered its license from somewhere it has "
            "to fetch would state terms the bundle itself cannot show, so it travels "
            "self-contained like every other tiny load-bearing input."
        ),
        excludable=False,
    ),
}


@dataclass
class RewriteResult:
    """Outcome of ``_rewrite_paths_to_relative``.

    Attributes:
        cfg_dict: The rewritten cfg dict (with absolute paths replaced
            per policy).
        invariants: Per-policy bookkeeping consumed by the Phase 3
            ``bundle_manifest.json`` extension. Keys mirror the
            ``PathPolicy`` enum values; values are lists of field names
            that took that policy at this emit.
    """

    cfg_dict: dict
    invariants: dict[str, list[str]] = field(default_factory=dict)


def enumerate_path_fields(cfg_model: type) -> list[str]:
    """Return the names of all ``Path``-typed fields on a Pydantic v2
    model class, including ``Optional[Path]``.

    Uses ``model_fields`` (Pydantic v2 API). The v1 ``__fields__`` API
    is intentionally NOT used — it is removed in Pydantic v2.
    """
    names: list[str] = []
    for name, finfo in cfg_model.model_fields.items():
        annotation = finfo.annotation
        if annotation is Path:
            names.append(name)
            continue
        args = typing.get_args(annotation)
        if args and Path in args:
            names.append(name)
        names.extend(_NESTED_PATH_FIELDS.get(name, ()))
    return names


def get_path_field(cfg: Any, name: str) -> Any:
    """The value of one path field from a config model or a config dict, whether it is top-level or nested.

    A nested name is dotted. A step written ``key[*]`` fans out over a list, and a step written ``{*}`` fans out over
    the values of the mapping the previous step reached, in insertion order. A name with a fan-out
    returns a list, with ``None`` standing for an element that states no path (a descriptor-keyed source), so
    positions stay aligned with `put_path_field`. A name without one returns the value, or ``None`` when an
    intermediate step is absent.
    """
    steps = name.split(".")
    nodes = [cfg]
    fanned = False
    for index, step in enumerate(steps):
        star = step.endswith("[*]")
        mapped = step == "{*}"
        key = step[:-3] if star else step
        last = index == len(steps) - 1
        following: list[Any] = []
        fanned = fanned or mapped or star
        for node in nodes:
            if mapped:
                following.extend(node.values() if isinstance(node, dict) else [])
                continue
            child = node.get(key) if isinstance(node, dict) else getattr(node, key, None)
            if star:
                following.extend(child or [])
            elif child is not None or last:
                following.append(child)
        nodes = following
    if fanned:
        return nodes
    return nodes[0] if nodes else None


def put_path_field(out: dict, name: str, new_value: Any) -> None:
    """Write the value `get_path_field` reads, into the config dict ``out``.

    A nested name copies the sub-mapping first, so the dict the caller started from is not changed. A fan-out
    name takes a list of the same length `get_path_field` returned. Absent intermediate steps write nothing.
    """
    steps = name.split(".")
    if len(steps) == 1:
        out[name] = new_value
        return
    if out.get(steps[0]) is None:
        return
    out[steps[0]] = copy.deepcopy(out[steps[0]])
    nodes = [out[steps[0]]]
    values = iter(new_value) if isinstance(new_value, list) else None
    for index, step in enumerate(steps[1:], start=1):
        star = step.endswith("[*]")
        key = step[:-3] if star else step
        if index == len(steps) - 1:
            if step == "{*}":
                # A terminal mapping fan-out replaces the values, in the order ``get_path_field`` read them.
                assert values is not None, "a fan-out name takes a list"
                for node in nodes:
                    for entry in node:
                        node[entry] = next(values)
                return
            for node in nodes:
                value = next(values) if values is not None else new_value
                # The other variant of a discriminated stanza has no such key; writing None would invent a field.
                if value is None and key not in node:
                    continue
                node[key] = value
            return
        following: list[Any] = []
        for node in nodes:
            if step == "{*}":
                following.extend(node.values())
                continue
            child = node.get(key)
            if child is None:
                continue
            following.extend(child) if star else following.append(child)
        nodes = following


def rebase_bundle_relative_paths(cfg_dict: dict, cfg_model: type, bundle_root: Path) -> dict:
    """Return a copy of `cfg_dict` with every non-absolute Path-field value resolved
    against `bundle_root`.

    THE SINGLE REBASE IMPLEMENTATION. A bundle's stored `cfg_system.yaml` /
    `cfg_analysis.yaml` are ARCHIVE records whose Path fields were rewritten to
    `external/{filename}` (BUNDLE_RELATIVE) or `"."` (FORCED_DOT) at emit time, and those
    resolve only against the bundle root, which a config loader is not given. Every
    consumer that validates one of those files through a runnable-config model rebases
    here rather than inline.

    This module imports nothing from `hhemt`, so it is importable from `config/`,
    `bundle/` and `eda/` without a cycle; `cfg_model` is a parameter for that reason.
    """
    out = dict(cfg_dict)
    for name in set(enumerate_path_fields(cfg_model)):
        value = get_path_field(out, name)
        if value is None:
            continue
        if isinstance(value, list):
            put_path_field(
                out,
                name,
                [str((bundle_root / v).resolve()) if v is not None and not Path(v).is_absolute() else v for v in value],
            )
            continue
        if isinstance(value, str) and not Path(value).is_absolute():
            put_path_field(out, name, str((bundle_root / value).resolve()))
    return out


def load_bundle_config(cfg_path: Path, cfg_model: type, bundle_root: Path):
    """Read a bundle's archived config YAML, rebase its Path fields, and validate.

    The one-line substitution for `yaml_to_model(cfg_path, cfg_model)` at every site that
    reads a BUNDLE archive rather than a runnable config. Keeps the MODEL, because the
    render path consumes real submodels (`report`, `eda`, `brand_theme`).
    """
    import pydantic
    import yaml

    from hhemt.exceptions import ConfigurationError

    raw = rebase_bundle_relative_paths(
        yaml.safe_load(Path(cfg_path).read_text()), cfg_model, Path(bundle_root).resolve()
    )
    # Only the validate call is wrapped, as in loaders._load_config: pydantic's error names
    # the model and the field but never the file, so the bundle's config path is attached here.
    try:
        return cfg_model.model_validate(
            raw,
            # A bundle's archived cfg is an ARCHIVE RECORD. This function validates the
            # record's SHAPE; whether the bundle carries the files the record declares is a
            # separate question with a separate, per-caller answer, and it is deliberately not
            # asked here:
            #   - load_eda_context and _combine.py read scalars only and require nothing on
            #     disk (_combine's own note at :666 records zero Path fields in its read set);
            #   - Bundle.from_directory is a construction step, and the one field its
            #     regenerate_report path OPENS -- brand_theme -- is checked explicitly there,
            #     by _assert_render_inputs_present, where the requirement actually lives;
            #   - the DOI/run path's answer is experiments.py::_assert_declared_inputs_exist,
            #     which fetches via contentUrl, sha256-verifies, and reports citation +
            #     place-it-at on failure.
            # Do not add an earlier, weaker refusal here: it preempts that last one and says
            # less than any of the three.
            context={"existence": "metadata"},
        )
    except pydantic.ValidationError as exc:
        raise ConfigurationError(
            field=Path(cfg_path).name,
            message=f"schema violation: {exc}",
            config_path=Path(cfg_path),
        ) from exc
