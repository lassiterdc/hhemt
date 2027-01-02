"""The solver-adapter seam: the six acts, the descriptor and the launch stage.

ADR-2 defines the seam. A solver adapter is a Python class implementing
:class:`SolverAdapter`, found through the in-tree registry (``hhemt.adapters.registry``).
The interface has exactly six acts, and each act owns one kind of solver-specific work:

``declare``        returns the adapter's :class:`Descriptor` and starts no work.
``provision``      obtains a runnable solver build for a system.
``build_inputs``   writes one scenario's solver inputs.
``compose_launch`` returns the ordered :class:`LaunchStage` tuple for one run and
                   **starts no process** -- the orchestration core starts every process
                   from those stages.
``judge_completion`` reads the run's files and returns a :class:`CompletionVerdict`
                   for one stage of the chain; it never trusts an exit code alone.
``consolidate``    writes one scenario's summary datasets in its tree family.

The two record types live here rather than in the registry because every act returns or
accepts one, and because the boundary test (ADR-2) keys on this package: nothing outside
``hhemt.adapters`` may branch on an adapter key, and the records let it pass capabilities
instead.

Both records validate on construction. A malformed declared field is a bug in the adapter
module that declared it, and it must surface at import of that module -- the alternative,
a group path or a section name that is only wrong once a run reaches it, is a failure that
shows up as a missing figure hours later.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from hhemt.adapters.license import LicenseDeclaration
from hhemt.swmm_runnable import SECTION_ROLE_TABLE, SWMM_ROLES, SwmmRole

if TYPE_CHECKING:
    from hhemt.run_simulation import TRITONSWMM_run
    from hhemt.scenario import TRITONSWMM_scenario
    from hhemt.system import TRITONSWMM_system

#: The six acts of the seam, in the order ADR-2 states them. One tuple for the registry's
#: registration-time check and for the conformance suite, so a seventh act cannot be added
#: to the interface without both reading it.
ADAPTER_ACTS: tuple[str, ...] = (
    "declare",
    "provision",
    "build_inputs",
    "compose_launch",
    "judge_completion",
    "consolidate",
)

#: The footprint treatment kinds an analysis may configure (DR-10); a descriptor declares the subset it applies.
FOOTPRINT_TREATMENT_KINDS: frozenset[str] = frozenset({"raise_by_height", "raise_to_elevation", "remove"})


class ParallelForm(StrEnum):
    """A parallel execution form a launch stage may take.

    These are the forms an adapter can *accept*, which is what the descriptor declares.
    The analysis's ``run_mode`` is the form a run *asks for*; the core refuses the pair
    when the adapter does not declare the requested form.
    """

    SERIAL = "serial"
    OPENMP = "openmp"
    MPI = "mpi"
    GPU = "gpu"


#: The initial-water sources of the ``analysis_config.initial_condition`` stanza (DR-10).
INITIAL_WATER_SOURCES: frozenset[str] = frozenset({"seed_from_open_water", "supplied_raster"})

#: The external-boundary record kinds (DR-8); equal to ``water_level_boundary.BOUNDARY_TYPES``, which this module
#: cannot import without a cycle, and a test pins the two together.
EXTERNAL_BOUNDARY_KINDS: frozenset[str] = frozenset({"water_level", "free_outflow", "normal_slope", "froude_number"})

#: The modes of ``system_config.hecras_mesh`` (DR-3).
MESH_MODES: frozenset[str] = frozenset({"grid_matched", "variable"})


def _require_frozen_subset(name: str, values: frozenset[str], allowed: frozenset[str]) -> None:
    if not isinstance(values, frozenset):
        raise ValueError(f"{name} must be a frozenset; got {values!r}")
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"{name} carries unknown value(s) {sorted(unknown)}; expected a subset of {sorted(allowed)}")


class ScenarioInput(StrEnum):
    """A prepared scenario input an adapter may read.

    The set is closed at the two inputs the design names, because "coupled adapter" is
    *derived* from them (ADR-2, ADR-4): an adapter accepts the SWMM network and the 2D
    surface products exactly when it couples a surface solver to a drainage network.
    """

    SWMM_NETWORK = "swmm_network"
    SURFACE_PRODUCTS = "surface_products"


#: The vocabulary of ``Descriptor.prebuilt_contents`` (DR-9): the ``ScenarioInput`` values plus ``runoff``.
PREBUILT_CONTENT_KINDS: frozenset[str] = frozenset(
    {scenario_input.value for scenario_input in ScenarioInput} | {"runoff"}
)

#: The values of ``analysis_config.runoff_source`` (DR-6); the keys a descriptor's ``runoff_sources`` may carry.
RUNOFF_SOURCE_SELECTIONS: frozenset[str] = frozenset({"swmm_hydrographs", "rain_on_grid"})


class CompletionVerdict(StrEnum):
    """What a judge-completion act reports after reading a run's files."""

    #: The run's own outputs are all present and complete.
    COMPLETE = "complete"
    #: The run did not finish. A retry or a resume may still finish it.
    INCOMPLETE = "incomplete"
    #: The run finished and its outputs are missing or unusable. A retry alone will not fix it.
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class IncompleteReason:
    """Why a launch stage is judged INCOMPLETE, as the adapter reads it from one attempt."""

    #: The sentence the stage loop logs.
    text: str
    #: Whether a retry would repeat the failure, so the attempt spends the whole consecutive-failure budget.
    retry_repeats: bool = False


def _require_non_empty(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string; got {value!r}")


def _require_string_tuple(name: str, values: tuple[str, ...]) -> None:
    if not isinstance(values, tuple) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{name} must be a tuple of strings; got {values!r}")


@dataclass(frozen=True, slots=True)
class SupplementaryElementKind:
    """One kind of element a supplementary input supplies values for (DR-11).

    ``value_kinds`` are the columns of the user's CSV for this kind, one per value. ``swmm_section`` is the SWMM
    section whose rows the CSV's element names key to, or ``None`` for a kind with no SWMM counterpart (an unkeyed
    kind). ``row_selector`` narrows that section to the rows that carry an element of this kind, and is called with one
    parsed section row (its whitespace-split tokens); it is ``None`` when every row of the section is an element.

    ``may_be_empty`` marks a kind whose elements are optional (DR-5): the configuration entry may be absent and the
    CSV may be header-only, while a row that is supplied still needs every value.
    """

    name: str
    value_kinds: tuple[str, ...]
    swmm_section: str | None = None
    row_selector: Callable[[tuple[str, ...]], bool] | None = None
    may_be_empty: bool = False

    def __post_init__(self) -> None:
        _require_non_empty("SupplementaryElementKind.name", self.name)
        _require_string_tuple("SupplementaryElementKind.value_kinds", self.value_kinds)
        if not self.value_kinds:
            raise ValueError(f"SupplementaryElementKind {self.name!r} must name at least one value kind")
        for value_kind in self.value_kinds:
            _require_non_empty(f"SupplementaryElementKind {self.name!r} value kind", value_kind)
        if len(set(self.value_kinds)) != len(self.value_kinds):
            raise ValueError(
                f"SupplementaryElementKind {self.name!r} value kinds must be unique; got {self.value_kinds}"
            )
        if not isinstance(self.may_be_empty, bool):
            raise ValueError(
                f"SupplementaryElementKind {self.name!r} may_be_empty must be a bool; got {self.may_be_empty!r}"
            )
        if self.swmm_section is not None and self.swmm_section not in SECTION_ROLE_TABLE:
            raise ValueError(f"SupplementaryElementKind {self.name!r} names unknown SWMM section {self.swmm_section!r}")
        if self.row_selector is not None:
            if self.swmm_section is None:
                raise ValueError(f"SupplementaryElementKind {self.name!r} carries a row selector but no SWMM section")
            if not callable(self.row_selector):
                raise ValueError(f"SupplementaryElementKind {self.name!r} row_selector must be callable or None")


@dataclass(frozen=True, slots=True)
class SupplementaryInput:
    """A named set of per-element values an adapter declares in its descriptor (DR-11, ADR-6 as amended).

    It names one or more element kinds, each with its own value kinds, so the user supplies one CSV per element
    kind. Every requirement is unconditional: a value needed only when an element is of some sort sits on the kind
    for that sort.
    """

    name: str
    element_kinds: tuple[SupplementaryElementKind, ...]

    def __post_init__(self) -> None:
        _require_non_empty("SupplementaryInput.name", self.name)
        if (
            not isinstance(self.element_kinds, tuple)
            or not self.element_kinds
            or not all(isinstance(kind, SupplementaryElementKind) for kind in self.element_kinds)
        ):
            raise ValueError(
                f"SupplementaryInput {self.name!r} must carry a non-empty tuple of SupplementaryElementKind; "
                f"got {self.element_kinds!r}"
            )
        kind_names = [kind.name for kind in self.element_kinds]
        if len(set(kind_names)) != len(kind_names):
            raise ValueError(f"SupplementaryInput {self.name!r} element kind names must be unique; got {kind_names}")


@dataclass(frozen=True, slots=True)
class LaunchCapabilities:
    """The launch capabilities a descriptor declares.

    ``host_folders`` are host directories the adapter writes outside the analysis tree.
    The core binds exactly these into a container run, so an adapter that writes nowhere
    outside the analysis declares none and needs no extra bind.
    """

    parallel_forms: frozenset[str]
    host_folders: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        known = {form.value for form in ParallelForm}
        unknown = set(self.parallel_forms) - known
        if unknown:
            raise ValueError(
                f"LaunchCapabilities.parallel_forms carries unknown form(s) {sorted(unknown)}; "
                f"expected a subset of {sorted(known)}"
            )
        if not self.parallel_forms:
            raise ValueError(
                "LaunchCapabilities.parallel_forms must name at least one form; an adapter with none can never launch"
            )
        if not isinstance(self.host_folders, tuple) or not all(isinstance(p, Path) for p in self.host_folders):
            raise ValueError(f"LaunchCapabilities.host_folders must be a tuple of Paths; got {self.host_folders!r}")

    @property
    def serial_only(self) -> bool:
        """True when the adapter declares only the serial form: never srun-wrapped, blind to the run mode."""
        return set(self.parallel_forms) == {ParallelForm.SERIAL.value}

    def accepts(self, form: ParallelForm) -> bool:
        """Whether this adapter accepts ``form``."""
        return form.value in self.parallel_forms


@dataclass(frozen=True, slots=True)
class Descriptor:
    """The record an adapter's declare act returns (ADR-2, ADR-4).

    It carries the fields this design reads and no others. A further capability field
    lands in this type with the plan that first reads it.
    """

    key: str
    label: str
    launch_capabilities: LaunchCapabilities
    accepted_scenario_inputs: frozenset[str] = frozenset()
    translated_swmm_sections: Mapping[str, frozenset[str]] = field(default_factory=dict)
    consolidated_groups: Mapping[str, str] = field(default_factory=dict)
    #: ``None`` resolves to the key, unless the key is one of the three pinned families
    #: (``registry.family_for``). ADR-3: "a new key defaults to its own name".
    tree_family: str | None = None
    #: The name of this adapter's per-scenario output directory. It is a ``ScenarioPaths``
    #: FIELD name when the dataclass carries one (the two TRITON adapters) and a directory
    #: name under ``sim_folder`` otherwise (the standalone SWMM adapter, whose report and
    #: binary output are its own declared files), which is what ``output_dir`` resolves.
    output_dir: str = ""
    #: The subdirectory of ``output_dir`` this adapter writes ``config_NNNN.cfg`` checkpoints
    #: into, or ``None`` when the solver writes none.
    hotstart_cfg_dir: str | None = None
    #: The in-SIF binary name a container run falls back to when the spec pins no entry.
    in_sif_executable: str = ""
    #: Whether this solver writes ``config_NNNN.cfg`` hotstart checkpoints.
    writes_checkpoints: bool = False
    #: The sentence this adapter's build refusal reports when its solver is not compiled. It
    #: lives here because the RUNNER reports it (the analysis path reads the exception text),
    #: and the two sites spelled it differently at the base; a core module that keeps a table
    #: of them would enumerate the three adapters, which DR-3 forbids. Empty for an adapter
    #: with no build lifecycle (the seam's test double).
    compile_refusal: str = ""

    #: G28: the performance reader, compilation validator, raw rebuild gate and status
    #: exporter read these declarations rather than guessing a solver from its key.
    performance_summary_path: str | None = None
    performance_summary_reader: str | None = None
    performance_summary_mode: str | None = None
    compilation_success_attr: str | None = None
    compilation_label: str = ""
    gpu_compile_path_attr: str | None = None
    software_source: str | None = None
    raw_binary_attr: str | None = None
    raw_binary_name: str | None = None
    resource_reader: Callable | None = None
    defect_triggers: frozenset[str] = frozenset()
    #: ``coupled_stamp`` reads positioned replay evidence; ``count`` reads the realized
    #: checkpoint count and reporting steps. None means this verification does not apply.
    resume_schedule_evidence: str | None = None
    #: Relative consolidated-tree path carrying this adapter's coupling diagnostics.
    coupling_diagnostics_group: str | None = None
    #: DR-9/DR-12: reviewed solver terms; resolution refuses a missing declaration.
    license_declaration: LicenseDeclaration | None = None
    #: DR-5/DR-9: whether the solver honours a nodata cell of the surface products. Preflight refuses the
    #: ``mask`` missing-value method while a listed adapter that accepts ``surface_products`` declares False.
    realizes_masked_cells: bool = False
    #: DR-9/DR-10: the footprint treatment kinds this adapter applies to a DEM it owns, a subset of
    #: ``FOOTPRINT_TREATMENT_KINDS``. Preflight refuses a listed adapter that accepts surface products and
    #: does not declare the analysis's configured kind.
    footprint_treatments: frozenset[str] = frozenset()
    #: DR-10: whether this adapter's network model holds the storage of the storage dispositions, so the adapter reads
    #: the storage-filled terrain and the storage preflight covers it.
    network_holds_storage: bool = False
    #: DR-9/DR-15: the products this adapter takes from a user's prebuilt model directory instead of building them,
    #: a subset of ``PREBUILT_CONTENT_KINDS``. An analysis may name a ``prebuilt_model_directories`` entry only for
    #: an adapter whose set is non-empty.
    prebuilt_contents: frozenset[str] = frozenset()
    #: DR-10: the initial-water sources this adapter can start from, a subset of ``INITIAL_WATER_SOURCES``. Preflight
    #: refuses a set ``initial_condition`` stanza whose ``source`` is not in the set of a listed adapter.
    initial_water_sources: frozenset[str] = frozenset()
    #: DR-10: whether the solver reads initial discharge rasters. Preflight refuses ``TRITON_initial_qx_raster`` or
    #: ``TRITON_initial_qy_raster`` while a listed adapter declares False.
    reads_initial_discharge: bool = False
    #: DR-8: the external-boundary record kinds this adapter translates, a subset of ``EXTERNAL_BOUNDARY_KINDS``.
    #: Preflight refuses a boundary layer holding a kind outside the set of a listed adapter. The default is every kind.
    external_boundary_kinds: frozenset[str] = EXTERNAL_BOUNDARY_KINDS
    #: DR-14: whether the solver can give an open edge (``open_boundaries`` 1). Preflight refuses an adapter whose
    #: effective open-boundary value is 1 while this is False.
    gives_open_edge: bool = True
    #: DR-3: the ``system_config.hecras_mesh`` modes this adapter reads, a subset of ``MESH_MODES``. A non-empty set
    #: makes the stanza required while the adapter is listed, and preflight refuses a mode outside the set.
    mesh_modes: frozenset[str] = frozenset()
    #: The ``system_config`` field that, when not empty, moves the network model's storage onto the 2D surface, so the
    #: adapter reads the terrain without storage fill. ``None`` for an adapter with no such field.
    network_storage_moved_by: str | None = None
    #: DR-8: the variable names this adapter consolidates beyond hhemt's CF tables, each mapped to its attribute
    #: entry in the shape of a ``cf_conventions`` table entry. The extension is private to this adapter: the
    #: consolidation gate reads it only for a group this adapter owns.
    vocabulary_extension: Mapping[str, Mapping[str, str | None]] = field(default_factory=dict)
    #: DR-6: from each ``analysis_config.runoff_source`` value this adapter can run under to the name of the
    #: ``RunoffSource`` it reads under that value. The default is the hydrology source under ``swmm_hydrographs``,
    #: which is what every adapter read before the selection existed.
    runoff_sources: Mapping[str, str] = field(default_factory=lambda: {"swmm_hydrographs": "hydrology"})
    #: DR-7: whether this adapter's solver applies rainfall losses (infiltration, interception) of its own. The
    #: ``rain_on_grid`` product is gross rainfall, so a run whose adapter applies none is labelled as gross rainfall.
    applies_rainfall_losses: bool = False
    #: DR-11: the named per-element values this adapter reads that the SWMM description does not carry.
    supplementary_inputs: tuple[SupplementaryInput, ...] = ()

    def __post_init__(self) -> None:
        _require_frozen_subset("Descriptor.initial_water_sources", self.initial_water_sources, INITIAL_WATER_SOURCES)
        _require_frozen_subset(
            "Descriptor.external_boundary_kinds", self.external_boundary_kinds, EXTERNAL_BOUNDARY_KINDS
        )
        _require_frozen_subset("Descriptor.mesh_modes", self.mesh_modes, MESH_MODES)
        for flag in ("reads_initial_discharge", "gives_open_edge", "network_holds_storage"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"Descriptor.{flag} must be a bool; got {getattr(self, flag)!r}")
        _require_non_empty("Descriptor.key", self.key)
        _require_non_empty("Descriptor.label", self.label)
        if self.license_declaration is not None and not isinstance(self.license_declaration, LicenseDeclaration):
            raise ValueError("Descriptor.license_declaration must be a LicenseDeclaration or None")
        if not isinstance(self.realizes_masked_cells, bool):
            raise ValueError(f"Descriptor.realizes_masked_cells must be a bool; got {self.realizes_masked_cells!r}")
        if not isinstance(self.footprint_treatments, frozenset):
            raise ValueError(f"Descriptor.footprint_treatments must be a frozenset; got {self.footprint_treatments!r}")
        unknown_treatments = set(self.footprint_treatments) - FOOTPRINT_TREATMENT_KINDS
        if unknown_treatments:
            raise ValueError(
                f"Descriptor.footprint_treatments carries unknown kind(s) {sorted(unknown_treatments)}; "
                f"expected a subset of {sorted(FOOTPRINT_TREATMENT_KINDS)}"
            )
        if not isinstance(self.prebuilt_contents, frozenset):
            raise ValueError(f"Descriptor.prebuilt_contents must be a frozenset; got {self.prebuilt_contents!r}")
        unknown_contents = set(self.prebuilt_contents) - PREBUILT_CONTENT_KINDS
        if unknown_contents:
            raise ValueError(
                f"Descriptor.prebuilt_contents carries unknown product(s) {sorted(unknown_contents)}; "
                f"expected a subset of {sorted(PREBUILT_CONTENT_KINDS)}"
            )
        if not isinstance(self.vocabulary_extension, Mapping):
            raise ValueError(f"Descriptor.vocabulary_extension must be a mapping; got {self.vocabulary_extension!r}")
        for variable, attributes in self.vocabulary_extension.items():
            _require_non_empty("Descriptor.vocabulary_extension variable name", variable)
            if not isinstance(attributes, Mapping) or not all(
                isinstance(attr, str) and (value is None or isinstance(value, str))
                for attr, value in attributes.items()
            ):
                raise ValueError(
                    f"Descriptor.vocabulary_extension[{variable!r}] must map attribute names to strings or None; "
                    f"got {attributes!r}"
                )
        performance = (self.performance_summary_path, self.performance_summary_reader, self.performance_summary_mode)
        if any(value is not None for value in performance):
            for name, value in zip(("path", "reader", "mode"), performance, strict=True):
                _require_non_empty(f"Descriptor.performance_summary_{name}", value)
        if self.compilation_success_attr is not None:
            _require_non_empty("Descriptor.compilation_success_attr", self.compilation_success_attr)
            _require_non_empty("Descriptor.compilation_label", self.compilation_label)
        if self.resource_reader is not None and not callable(self.resource_reader):
            raise ValueError("Descriptor.resource_reader must be callable or None")
        if self.resume_schedule_evidence not in (None, "coupled_stamp", "count"):
            raise ValueError("Descriptor.resume_schedule_evidence must be coupled_stamp, count, or None")
        if self.tree_family is not None:
            _require_non_empty("Descriptor.tree_family", self.tree_family)
        if self.writes_checkpoints:
            # A checkpoint writer must name where its checkpoints live: the core's resume
            # prune reads the directory through these two fields and would silently no-op.
            _require_non_empty("Descriptor.output_dir (a checkpoint writer)", self.output_dir)
            _require_non_empty("Descriptor.hotstart_cfg_dir (a checkpoint writer)", self.hotstart_cfg_dir or "")
        if self.output_dir:
            _require_non_empty("Descriptor.output_dir", self.output_dir)
        if self.hotstart_cfg_dir is not None:
            _require_non_empty("Descriptor.hotstart_cfg_dir", self.hotstart_cfg_dir)
        if self.compile_refusal:
            _require_non_empty("Descriptor.compile_refusal", self.compile_refusal)
        if not isinstance(self.launch_capabilities, LaunchCapabilities):
            raise ValueError(
                f"Descriptor.launch_capabilities must be a LaunchCapabilities; got {self.launch_capabilities!r}"
            )

        known_inputs = {scenario_input.value for scenario_input in ScenarioInput}
        unknown_inputs = set(self.accepted_scenario_inputs) - known_inputs
        if unknown_inputs:
            raise ValueError(
                f"Descriptor.accepted_scenario_inputs carries unknown input(s) {sorted(unknown_inputs)}; "
                f"expected a subset of {sorted(known_inputs)}"
            )

        unknown_roles = set(self.translated_swmm_sections) - set(SWMM_ROLES)
        if unknown_roles:
            raise ValueError(
                f"Descriptor.translated_swmm_sections names unknown role(s) {sorted(unknown_roles)}; "
                f"expected a subset of {list(SWMM_ROLES)}"
            )
        for role, sections in self.translated_swmm_sections.items():
            if not isinstance(sections, frozenset):
                raise ValueError(
                    f"Descriptor.translated_swmm_sections[{role!r}] must be a frozenset of section "
                    f"names; got {sections!r}"
                )
            unknown_sections = set(sections) - set(SECTION_ROLE_TABLE)
            if unknown_sections:
                # The SWMM section domain is closed at SectWords[]; a name outside it can
                # never be translated, so it would silently drop a section at preflight.
                raise ValueError(
                    f"Descriptor.translated_swmm_sections[{role!r}] names unknown SWMM "
                    f"section(s) {sorted(unknown_sections)}"
                )

        for renderer_kind, group in self.consolidated_groups.items():
            _require_non_empty("Descriptor.consolidated_groups renderer kind", renderer_kind)
            _require_non_empty(f"Descriptor.consolidated_groups[{renderer_kind!r}]", group)
            if not group.startswith("/") or group.endswith("/") or "//" in group:
                raise ValueError(
                    f"Descriptor.consolidated_groups[{renderer_kind!r}] must be an absolute tree path with no trailing "
                    f"slash and no empty segment; got {group!r}"
                )

        if not isinstance(self.runoff_sources, Mapping):
            raise ValueError(f"Descriptor.runoff_sources must be a mapping; got {self.runoff_sources!r}")
        unknown_runoff_selections = set(self.runoff_sources) - RUNOFF_SOURCE_SELECTIONS
        if unknown_runoff_selections:
            raise ValueError(
                f"Descriptor.runoff_sources carries unknown runoff_source value(s) "
                f"{sorted(unknown_runoff_selections)}; "
                f"expected a subset of {sorted(RUNOFF_SOURCE_SELECTIONS)}"
            )
        for selection, source_name in self.runoff_sources.items():
            _require_non_empty(f"Descriptor.runoff_sources[{selection!r}]", source_name)
        if not isinstance(self.applies_rainfall_losses, bool):
            raise ValueError(f"Descriptor.applies_rainfall_losses must be a bool; got {self.applies_rainfall_losses!r}")
        if not isinstance(self.supplementary_inputs, tuple) or not all(
            isinstance(item, SupplementaryInput) for item in self.supplementary_inputs
        ):
            raise ValueError(
                f"Descriptor.supplementary_inputs must be a tuple of SupplementaryInput; "
                f"got {self.supplementary_inputs!r}"
            )
        input_names = [item.name for item in self.supplementary_inputs]
        repeated_inputs = sorted({name for name in input_names if input_names.count(name) > 1})
        if repeated_inputs:
            raise ValueError(f"Descriptor.supplementary_inputs names must be unique; repeated: {repeated_inputs}")

    @property
    def is_coupled(self) -> bool:
        """Whether this adapter accepts both the SWMM network and the 2D surface products."""
        return self.accepts_input(ScenarioInput.SWMM_NETWORK) and self.accepts_input(ScenarioInput.SURFACE_PRODUCTS)

    def accepts_input(self, scenario_input: ScenarioInput) -> bool:
        """Whether this adapter accepts ``scenario_input``."""
        return scenario_input.value in self.accepted_scenario_inputs

    def translated_sections(self, role: SwmmRole) -> frozenset[str]:
        """The SWMM sections this adapter translates for ``role``; empty when it reads none."""
        return self.translated_swmm_sections.get(role, frozenset())


@dataclass(frozen=True, slots=True)
class LaunchStage:
    """One process of the ordered chain a compose-launch act returns (DR-1, ADR-2).

    The adapter owns the executable and its arguments, the environment only it can spell and the resume step;
    the core owns the wrapping (srun, mpirun, the container host environment, module loads, the library-path
    block) and starts the process. ``name`` is unique within a chain (:func:`validate_stage_chain`) and is what
    the run log, the per-stage route record and the preflight refusal print; the completion check keeps taking the
    stage's position number. ``image`` names the container image the stage runs in, by digest, or is ``None`` for a
    stage that runs in the run's own environment (DR-4, DR-5).
    """

    name: str
    executable: str
    arguments: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict)
    #: The reporting step a resumed run starts at; 0 for a clean start and for every adapter without checkpoints.
    sim_start_reporting_tstep: int = 0
    #: The record key the GPU bind guard writes under, or ``None`` when no guard applies.
    gpu_guard_record_key: str | None = None
    #: The image reference this stage runs in, or ``None``.
    image: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty("LaunchStage.name", self.name)
        _require_non_empty("LaunchStage.executable", self.executable)
        _require_string_tuple("LaunchStage.arguments", self.arguments)
        for name, value in self.environment.items():
            _require_non_empty("LaunchStage.environment key", name)
            if not isinstance(value, str):
                raise ValueError(f"LaunchStage.environment[{name!r}] must be a string; got {value!r}")
        if not isinstance(self.sim_start_reporting_tstep, int) or isinstance(self.sim_start_reporting_tstep, bool):
            raise ValueError(
                f"LaunchStage.sim_start_reporting_tstep must be an int; got {self.sim_start_reporting_tstep!r}"
            )
        if self.sim_start_reporting_tstep < 0:
            raise ValueError(
                f"LaunchStage.sim_start_reporting_tstep must be >= 0; got {self.sim_start_reporting_tstep}"
            )
        if self.gpu_guard_record_key is not None:
            _require_non_empty("LaunchStage.gpu_guard_record_key", self.gpu_guard_record_key)
        if self.image is not None:
            _require_non_empty("LaunchStage.image", self.image)


def validate_stage_chain(stages: tuple[LaunchStage, ...]) -> tuple[LaunchStage, ...]:
    """Return ``stages`` after checking it is a non-empty tuple of :class:`LaunchStage` with unique names (DR-1)."""
    if not isinstance(stages, tuple) or not stages or not all(isinstance(stage, LaunchStage) for stage in stages):
        raise ValueError(f"a launch chain must be a non-empty tuple of LaunchStage; got {stages!r}")
    names = [stage.name for stage in stages]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"a launch chain's stage names must be unique; repeated: {duplicated}")
    return stages


def input_stamp_of(adapter: object, scenario: TRITONSWMM_scenario) -> str | None:
    """The stamp of the inputs ``adapter``'s build-inputs act consumes for ``scenario``, or ``None`` when it has none.

    The stamp is an optional read, not a seventh act: ``input_stamp(scenario)`` is a plain method an adapter that
    can name its inputs defines, and the answer is a string that changes whenever any value its writer consumes
    changes. An adapter without the method, or one that returns ``None`` (an adapter not running for this
    scenario, or one whose inputs are all on disk already), has no stamp, and the core keeps its behaviour:
    nothing is recorded or compared. Adapters are structural (no base class), so the default lives here.
    """
    act = getattr(adapter, "input_stamp", None)
    return None if act is None else act(scenario)


def incomplete_reason_of(adapter: object, run: TRITONSWMM_run, stage: int) -> IncompleteReason | None:
    """Why ``adapter`` judges stage ``stage`` of ``run`` INCOMPLETE, or ``None`` when it cannot say.

    An optional read beside the judge-completion act, on the pattern of :func:`input_stamp_of`: an adapter whose
    solver records why it did not finish defines ``incomplete_reason(run, stage)``. It only reports; the verdict
    stays the judge-completion act's.
    """
    act = getattr(adapter, "incomplete_reason", None)
    return None if act is None else act(run, stage)


def launch_input_names_of(adapter: object) -> tuple[str, ...] | None:
    """The files ``adapter``'s preparation records for its solve, or ``None`` when it has no such record.

    An optional read, on the pattern of :func:`input_stamp_of`: an adapter whose preparation stage records its launch
    inputs defines ``launch_input_names()``, which names them relative to its output folder. It takes no run, so a
    caller can refuse an adapter without it before any file changes.
    """
    act = getattr(adapter, "launch_input_names", None)
    return None if act is None else tuple(act())


@runtime_checkable
class SolverAdapter(Protocol):
    """The six-act adapter interface (ADR-2).

    Structural, exactly as ``hhemt.execution.ExecutionStrategy`` is: an adapter module
    defines a plain class with these six methods and registers an instance. No base class
    is required, so a solver author's class stays readable and hhemt's own adapters can
    import whatever their solver needs.

    The parameter types name the core objects the moved code reads today. They are
    documented rather than enforced, because the acts run on the object graph the core
    hands them and a test double hands its own.
    """

    def declare(self) -> Descriptor:
        """Return this adapter's descriptor. Must not import a solver or read a file."""
        ...

    def provision(self, system: TRITONSWMM_system) -> None:
        """Obtain a runnable build of this adapter's solver for ``system``."""
        ...

    def build_inputs(self, scenario: TRITONSWMM_scenario) -> None:
        """Write ``scenario``'s inputs for this adapter's solver."""
        ...

    def compose_launch(
        self,
        run: TRITONSWMM_run,
        *,
        pickup_where_leftoff: bool,
        debug: bool = False,
        verbose: bool = True,
        executable: str | None = None,
    ) -> tuple[LaunchStage, ...]:
        """Return the ordered launch stages for one run (non-empty, unique names). Must start no process.

        ``pickup_where_leftoff`` selects the resume behaviour (a checkpoint pick, where the
        adapter has checkpoints); ``debug`` reaches the cfg lines an adapter writes for a
        clean start; ``verbose`` gates the progress messages the act prints;
        ``executable`` is the already-closed executable the CORE computed -- the base computed
        the container closure before the completed-run gate, the forced-rerun prune and the
        resume pick, so the core closes it there and hands it down. ``None`` makes the adapter
        close it itself, which is what a direct caller and the conformance suite pass.
        """
        ...

    def judge_completion(self, run: TRITONSWMM_run, stage: int) -> CompletionVerdict:
        """Read ``run``'s files and report whether stage ``stage`` (its position in the chain) completed.

        Never trust an exit code alone. An adapter whose chain has one stage ignores the index.
        """
        ...

    def consolidate(self, scenario: TRITONSWMM_scenario) -> None:
        """Write ``scenario``'s summary datasets in this adapter's tree family."""
        ...

    # --- the per-scenario reads and resume acts the core makes of an adapter ---------------
    # These are protocol members so that a class satisfying the seam answers EVERY read the
    # core makes of it: an adapter (or a test double) that omits one would crash the launch,
    # the completion read or the runner's checkpoint branch. The defaults are the honest
    # answer for an adapter with no per-scenario output directory and no checkpoints, so a
    # solver author implements only what that solver actually writes.

    def host_executable(self, run: TRITONSWMM_run) -> Path | None:
        """The solver binary this run launches, before any container closure."""
        return None

    def output_dir(self, run: TRITONSWMM_run) -> Path | None:
        """This adapter's per-scenario output directory, or ``None`` when it has none.

        The name comes from ``declare().output_dir``: a ``ScenarioPaths`` field when the
        dataclass carries one, else a directory name under ``sim_folder``.
        """
        name = self.declare().output_dir
        if not name:
            return None
        scen_paths = run._scenario.scen_paths
        if hasattr(scen_paths, name):
            return getattr(scen_paths, name)
        return scen_paths.sim_folder / name

    def container_output_dir(self, run: TRITONSWMM_run) -> Path | None:
        """The host output directory the container closure must bind, or ``None``.

        It defaults to :meth:`output_dir`, because a solver whose outputs land in its own
        directory needs that directory writable inside the image. An adapter whose executable
        writes the files it is handed (the standalone SWMM model) declares ``None``: the base
        bound nothing for it, and a bind it does not need changes the mount closure.
        """
        return self.output_dir(run)

    def hotstart_cfg_dir(self, run: TRITONSWMM_run) -> Path | None:
        """The ``config_NNNN.cfg`` directory this adapter writes, or ``None``."""
        subdirectory = self.declare().hotstart_cfg_dir
        output_dir = self.output_dir(run)
        if not subdirectory or output_dir is None:
            return None
        return output_dir / subdirectory

    def complete_hotstart_cfgs(self, run: TRITONSWMM_run) -> list[tuple[int, Path]]:
        """Every complete checkpoint cfg of this run, ``(reporting_step, path)``, oldest first."""
        return []

    def retrieve_hotstart_cfg(self, run: TRITONSWMM_run) -> Path | None:
        """The checkpoint cfg a resume should launch at, or ``None`` for a clean start."""
        return None

    def prune_hotstart_cfgs_above_step(self, run: TRITONSWMM_run, *, target_step: int) -> int:
        """Delete every checkpoint above ``target_step``; return the number removed."""
        return 0
