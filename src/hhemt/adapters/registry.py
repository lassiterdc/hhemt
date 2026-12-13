"""The in-tree adapter registry: keys, tree families, persisted names, test modules.

ADR-3 makes a model type one registered string key. This module is the only reader of
the key set:

* **Key grammar.** A key matches ``^[a-z][a-z0-9]*$`` and any other key is refused at
  registration. The grammar is what keeps a key usable as a Snakemake rule name, a
  ``_status/`` flag fragment and a path segment, all of which are persisted names.
* **Modules.** ``ADAPTER_MODULES`` is the key set: a key's adapter module is imported the
  first time that key is asked for, so importing this package imports no adapter.
* **Tree families.** The three existing keys are pinned (``triton`` -> ``triton_only``,
  ``tritonswmm`` -> ``tritonswmm``, ``swmm`` -> ``swmm_only``); a new key defaults to its
  own name. A tree family is not identity -- it names the consolidated-tree branch, and
  it admits underscores the key grammar does not.
* **Persisted names.** ``PERSISTED_NAME_PATTERNS`` is every name hhemt writes with a key
  in it. Each one is generated from a registered key here, so the grammar that admits a
  key and the names that carry it cannot drift apart.
* **Test modules.** ``HHEMT_TEST_ADAPTER_MODULES`` is a colon-separated module list the
  registry imports at first use, which is how a ``run_simulation_runner`` child started by
  a generated rule reaches a test double that lives under ``tests/`` and cannot be a
  package member. They are imported *after* the in-tree keys on every lookup, so a test
  module can never lead the registration order DR-4's page order reads.

Registration is refused rather than repaired. A duplicate key, an adapter missing an act,
a key that fails the grammar and a declared family that contradicts a pin each raise here,
at import of the adapter module that carries the defect.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hhemt.adapters.base import ADAPTER_ACTS, Descriptor, SolverAdapter
from hhemt.adapters.license import license_refusals

#: The one key grammar (ADR-3). Written once; the registry, the descriptor-producing
#: adapters and the conformance suite all read it from here.
ADAPTER_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9]*$")

#: A consolidated-tree family, which is not a key: the three pinned families carry
#: underscores, because they are branch names in a persisted tree rather than graph keys.
TREE_FAMILY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")

#: The tree families of the three existing keys, pinned so no persisted branch moves
#: (ADR-3). They mirror ``processing_analysis``'s tree paths; that is why they are read
#: from here rather than spelled at each site.
PINNED_TREE_FAMILIES: Mapping[str, str] = {
    "triton": "triton_only",
    "tritonswmm": "tritonswmm",
    "swmm": "swmm_only",
}

#: Key -> the module that registers it. This table IS the key set: the registry imports a
#: key's module the first time the key is asked for, so nothing imports an adapter eagerly.
#: The three existing keys are the registered keys ADR-3 keeps unchanged.
ADAPTER_MODULES: dict[str, str] = {
    "triton": "hhemt.adapters.triton",
    "tritonswmm": "hhemt.adapters.tritonswmm",
    "swmm": "hhemt.adapters.swmm",
    "tritonloose": "hhemt.adapters.tritonloose",
    "hecras2d": "hhemt.adapters.hecras2d",
    "hecras2dloose": "hhemt.adapters.hecras2dloose",
    "hecras2dpipe": "hhemt.adapters.hecras2dpipe",
}

#: The adapters an analysis that states no ``adapter_keys`` runs (DR-7), in registration order. Pinned to the three
#: keys registered before ``tritonloose`` and NOT derived from ``ADAPTER_MODULES``. Standing rule SR-1: a newly
#: registered adapter key never enters this default; a run of it is opt-in through an explicit ``adapter_keys`` list.
DEFAULT_ADAPTER_KEYS: tuple[str, ...] = ("triton", "tritonswmm", "swmm")

#: The marker an adapter's entry in ``ADAPTER_SINKS`` carries when it reaches no launch-layer sink (the seam's test
#: double). It is a declaration, not an absence: an adapter missing from ``ADAPTER_SINKS`` has declared nothing.
NO_SINKS = "no-sinks"

#: Adapter key -> the launch-layer sinks its acts reach, as ``module:qualified.name`` entries of
#: ``[tool.pytest-admission].sinks``, or ``NO_SINKS``. ADR-7 wave 3: a collection check in
#: ``tests/test_adapter_sink_declarations.py`` fails on any registered adapter missing from this table, so an adapter
#: that arrives later cannot be admitted with an undeclared sink. The sinks named are the ones the adapter's
#: ``provision`` calls; ``compose_launch`` starts no process, and the core's run launchers are the core's sinks.
#: ``tritonloose`` inherits ``TritonAdapter.provision`` and so declares the same sink as ``triton``.
ADAPTER_SINKS: Mapping[str, tuple[str, ...] | str] = {
    "triton": ("hhemt.system:TRITONSWMM_system.compile_TRITON_only",),
    "tritonswmm": ("hhemt.system:TRITONSWMM_system.compile_TRITON_SWMM",),
    "swmm": ("hhemt.system:TRITONSWMM_system.compile_SWMM",),
    "tritonloose": ("hhemt.system:TRITONSWMM_system.compile_TRITON_only",),
    "double": NO_SINKS,
    "hecras2d": ("hhemt.run_simulation:run_image_stage",),
    "hecras2dloose": ("hhemt.run_simulation:run_image_stage",),
    "hecras2dpipe": ("hhemt.run_simulation:run_image_stage",),
}

#: The colon-separated module list the registry imports at first use (ADR-2, DR-3), so a
#: generated rule's runner child reaches a test double under ``tests/``.
TEST_ADAPTER_MODULES_ENV = "HHEMT_TEST_ADAPTER_MODULES"

#: Every persisted name hhemt writes with an adapter key in it, as a format template.
#: ``{key}`` is the adapter key; every other field is a name fragment validated against
#: ``_ID_FRAGMENT_PATTERN``. The templates reproduce today's spellings byte for byte --
#: the three keys are registered unchanged, so no migration is needed (ADR-3).
#:
#: Sources, so a rename is a one-line change here rather than a search:
#:   run_rule / run_token / run_sentinel  workflow.py, run_simulation_runner.py
#:   sim_log / member_sim_log             run_simulation.model_logfile_name
#:   scenario_log                         scenario.py (per-model log)
#:   sim_flag / member_sim_flag           constants.sim_run_flag_per_member
#:   process_flag / member_process_flag   constants.process_timeseries_flag_per_member
#:   gpu_bind_record / gpu_bind_dir       gpu_bind_guard.py
#:   output_dir                           analysis.py (per-model TRITON output folder)
#:   provenance_run_activity              provenance.py (the ro-crate CreateAction @id)
PERSISTED_NAME_PATTERNS: Mapping[str, str] = {
    "run_rule": "run_{key}",
    "run_token": "run_{key}_evt-{event_id}",
    "run_sentinel": "run_{key}_evt-{event_id}.json",
    "sim_log": "model_{key}_evt-{event_id}.log",
    "member_sim_log": "model_{key}_{analysis_id}_evt-{event_id}.log",
    "scenario_log": "log_{key}.json",
    "sim_flag": "_status/c_run_{key}_evt-{event_id}_complete.flag",
    "member_sim_flag": "_status/c_run_{key}_member-{member_id}_evt-{event_id}_complete.flag",
    "process_flag": "_status/d_process_{key}_evt-{event_id}_complete.flag",
    "member_process_flag": "_status/d_process_{key}_member-{member_id}_evt-{event_id}_complete.flag",
    "gpu_bind_record": "_status/gpu_bind_{key}.json",
    "gpu_bind_dir": "_status/_gpu_bind/{key}",
    "output_dir": "out_{key}",
    "provenance_run_activity": "#run-{member_id}-{event_id}-{key}",
}

#: The stipulated charset for a name fragment that reaches a path or rule name
#: (``member_id`` / ``event_id``: ``^[A-Za-z0-9_.]+$``). A positive allowlist, because the
#: failure it prevents -- a fragment that changes a path or corrupts a rule name -- is
#: silent once the name is on disk.
_ID_FRAGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.]+$")

_TEMPLATE_FIELD = re.compile(r"\{([a-z_]+)\}")


class AdapterKeyError(ValueError):
    """A key that fails the grammar, or a grammar-valid key that names no registered adapter.

    A ``ValueError`` so a caller's existing invalid-argument handling keeps working. A
    user-facing preflight re-raises it with its field context, which is where it becomes a
    ``ConfigurationError`` and exit code 2.
    """


class AdapterLicenseError(ValueError):
    """An adapter whose license declaration is missing or unresolved."""


class AdapterRegistrationError(ValueError):
    """An adapter that cannot be registered: a duplicate key, a missing act, or a pinned-family conflict."""


_LOCK = threading.Lock()
_ADAPTERS: dict[str, SolverAdapter] = {}
_DESCRIPTORS: dict[str, Descriptor] = {}
_REGISTRATION_ORDER: list[str] = []
#: Tree family -> the key that registered it, filled by ``register`` so that one family has one owner.
_FAMILY_TO_KEY: dict[str, str] = {}
_IMPORTED_MODULES: set[str] = set()
_COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {}


def validate_key(key: str) -> str:
    """Return ``key`` unchanged, or raise :class:`AdapterKeyError` naming the grammar."""
    if not isinstance(key, str) or not ADAPTER_KEY_PATTERN.match(key):
        raise AdapterKeyError(f"adapter key {key!r} does not match {ADAPTER_KEY_PATTERN.pattern}")
    return key


def resolve_tree_family(key: str, declared: str | None) -> str:
    """The consolidated-tree family of ``key`` given the ``declared`` one (``None`` = default).

    The three existing keys are pinned: a declared family that contradicts the pin is a
    registration error, because it would move a persisted branch. A new key defaults to
    its own name and may declare its own family instead.
    """
    pinned = PINNED_TREE_FAMILIES.get(key)
    if pinned is not None:
        if declared is not None and declared != pinned:
            raise AdapterRegistrationError(
                f"adapter key {key!r} is pinned to tree family {pinned!r} but declared {declared!r}; "
                "the pin keeps an existing consolidated-tree branch from moving"
            )
        return pinned

    family = key if declared is None else declared
    if not TREE_FAMILY_PATTERN.match(family):
        raise AdapterRegistrationError(f"tree family {family!r} does not match {TREE_FAMILY_PATTERN.pattern}")
    return family


def register(adapter: SolverAdapter) -> str:
    """Register ``adapter`` under the key its declare act returns, and return that key."""
    missing = [act for act in ADAPTER_ACTS if not callable(getattr(adapter, act, None))]
    if missing:
        raise AdapterRegistrationError(
            f"{type(adapter).__name__} implements no callable act(s) {missing}; "
            f"the seam has exactly {list(ADAPTER_ACTS)}"
        )

    declared = adapter.declare()
    if not isinstance(declared, Descriptor):
        raise AdapterRegistrationError(
            f"{type(adapter).__name__}.declare() returned {type(declared).__name__}, not a Descriptor"
        )
    key = validate_key(declared.key)
    family = resolve_tree_family(key, declared.tree_family)

    with _LOCK:
        existing = _ADAPTERS.get(key)
        if existing is not None and existing is not adapter:
            raise AdapterRegistrationError(
                f"adapter key {key!r} is already registered by "
                f"{type(existing).__module__}.{type(existing).__qualname__}; "
                f"refused {type(adapter).__module__}.{type(adapter).__qualname__}"
            )
        holder = _FAMILY_TO_KEY.get(family)
        if holder is not None and holder != key and holder in _ADAPTERS:
            raise AdapterRegistrationError(
                f"adapter key {key!r} declares tree family {family!r}, which adapter key {holder!r} already holds; "
                "a consolidated-tree family belongs to one adapter, so it names the owner of its groups"
            )
        _ADAPTERS[key] = adapter
        _DESCRIPTORS[key] = declared
        _FAMILY_TO_KEY[family] = key
        if key not in _REGISTRATION_ORDER:
            _REGISTRATION_ORDER.append(key)
    return key


def owner_of_group(group: str) -> SolverAdapter | None:
    """The one registered adapter whose tree family names ``group``'s tree, or ``None`` for a toolkit-owned group.

    The family is a group's first path segment; a group under a sensitivity master's ``{analysis_id}/`` prefix
    is read from the first segment that names a registered family, so the member copy keeps its adapter.
    """
    keys()
    for segment in group.strip("/").split("/"):
        key = _FAMILY_TO_KEY.get(segment)
        if key is not None and key in _ADAPTERS and resolve_tree_family(key, _DESCRIPTORS[key].tree_family) == segment:
            return _ADAPTERS[key]
    return None


def _import_test_adapter_modules() -> None:
    """Import every module named in ``HHEMT_TEST_ADAPTER_MODULES`` that is not imported yet.

    Read on every registry lookup rather than once, because a test session sets the variable
    after ``hhemt`` is imported: the module list is a session setting, and a first-use flag
    would make the setting depend on import order.
    """
    modules = [name.strip() for name in os.environ.get(TEST_ADAPTER_MODULES_ENV, "").split(":")]
    for module in modules:
        if not module or module in _IMPORTED_MODULES:
            continue
        importlib.import_module(module)
        _IMPORTED_MODULES.add(module)


def _import_module_for(key: str) -> None:
    """Import ``key``'s adapter module, if the table names one and it is not imported yet."""
    module = ADAPTER_MODULES.get(key)
    if module is None or module in _IMPORTED_MODULES:
        return
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        raise AdapterKeyError(
            f"adapter key {key!r} names module {module!r}, which does not exist; correct the entry in ADAPTER_MODULES"
        ) from exc
    _IMPORTED_MODULES.add(module)


def get(key: str) -> SolverAdapter:
    """Return the adapter registered under ``key``, importing its module on first use.

    The in-tree table is imported before the test modules, so a session that sets
    ``HHEMT_TEST_ADAPTER_MODULES`` still registers its in-tree keys first (the order
    ``keys()`` documents and DR-4's page order reads).
    """
    validate_key(key)
    _import_module_for(key)
    _import_test_adapter_modules()
    adapter = _ADAPTERS.get(key)
    if adapter is None:
        raise AdapterKeyError(
            f"adapter key {key!r} is not registered; registered keys: {list(_REGISTRATION_ORDER) or 'none'}"
        )
    refusals = license_refusals(_DESCRIPTORS[key])
    if refusals:
        raise AdapterLicenseError("; ".join(refusals))
    return adapter


def keys() -> tuple[str, ...]:
    """Every registered key, in registration order.

    Registration order is the page order the reports use, and it is the order of
    ``ADAPTER_MODULES`` followed by any test module registered later. The in-tree import
    therefore runs BEFORE the test-module import: a test double that led the key order would
    lead the page order DR-4 reads from here.
    """
    for key in tuple(ADAPTER_MODULES):
        _import_module_for(key)
    _import_test_adapter_modules()
    return tuple(_REGISTRATION_ORDER)


def is_registered(key: str) -> bool:
    """Whether ``key`` names a registered adapter. A grammar-invalid key is simply not registered."""
    if not isinstance(key, str) or not ADAPTER_KEY_PATTERN.match(key):
        return False
    _import_module_for(key)
    _import_test_adapter_modules()
    return key in _ADAPTERS


def descriptor(key: str) -> Descriptor:
    """The descriptor ``key``'s adapter declared at registration."""
    get(key)
    return _DESCRIPTORS[key]


def family_for(key: str) -> str:
    """The consolidated-tree family of ``key``: pinned for the three existing keys, else the key."""
    return resolve_tree_family(key, descriptor(key).tree_family)


@dataclass(frozen=True, slots=True)
class AdapterScenarioPaths:
    """One adapter's per-scenario path declaration (DR-6).

    ``fields`` maps a ``ScenarioPaths`` field name to the path this adapter writes there, or
    to ``None`` when the model is switched off -- the base's ``None`` for a disabled model is
    preserved field for field, with the base's own two exceptions (``triton_swmm_cfg`` and
    ``sim_tritonswmm_executable`` stayed set whatever the switches said) kept set as well, so
    every reader that treated ``None`` as "this model does not run" keeps its meaning.
    ``directories`` are the directories the adapter writes into, which the scenario creates
    when it is built; a disabled adapter declares none.
    """

    fields: Mapping[str, Path | None] = field(default_factory=dict)
    directories: tuple[Path, ...] = ()


def model_switched_on(key: str, system: object) -> bool:
    """Whether ``key``'s model runs for ``system``: the analysis's adapter list (ADR-4).

    Since layout 35 the selection is ONE analysis-level list, and the analysis hands it to the
    system it constructs (``system.enabled_adapter_keys``), so this is the one place the
    adapters read it: a model the analysis does not list keeps every scenario path ``None`` and
    writes no output directory, exactly as the base's per-model switch gates wrote them.

    A system with no selection (a stand-in, or a system no analysis has claimed yet) reports
    every model enabled: there is no persisted path to gate, and refusing to spell a path
    because the caller's stub states no selection would make the declaration untestable.
    """
    enabled = getattr(system, "enabled_adapter_keys", None)
    if enabled is None:
        return True
    return key in enabled


def scenario_paths(
    key: str,
    *,
    sim_folder: Path,
    processed_output_folder: Path,
    out_type: str,
    system: object,
    enabled: bool | None = None,
) -> AdapterScenarioPaths:
    """The per-scenario paths ``key``'s adapter module declares (DR-6).

    The declaration is a module-level ``scenario_paths`` function in the module that defines
    the adapter class -- the sibling of its ``declare`` act and the one place its path
    spellings live. It is looked up here rather than added to the six-act interface, because
    ADR-2 fixes the interface at six acts and a path is data an adapter owns, not work it
    does. An adapter that declares none (the seam's test double) contributes no paths.

    ``enabled`` overrides :func:`model_switched_on`; ``build_scenario_paths`` passes the
    analysis's adapter list through it from chunk 3b.1 on.
    """
    adapter = get(key)
    module = sys.modules[type(adapter).__module__]
    provider = getattr(module, "scenario_paths", None)
    if provider is None:
        return AdapterScenarioPaths()
    return provider(
        sim_folder=sim_folder,
        processed_output_folder=processed_output_folder,
        out_type=out_type,
        system=system,
        enabled=model_switched_on(key, system) if enabled is None else enabled,
    )


def _template(kind: str) -> str:
    try:
        return PERSISTED_NAME_PATTERNS[kind]
    except KeyError:
        raise KeyError(
            f"unknown persisted-name kind {kind!r}; known kinds: {sorted(PERSISTED_NAME_PATTERNS)}"
        ) from None


def _fragment_fields(template: str) -> tuple[str, ...]:
    return tuple(name for name in _TEMPLATE_FIELD.findall(template) if name != "key")


def _validate_fragments(kind: str, template: str, fragments: Mapping[str, str]) -> None:
    expected = set(_fragment_fields(template))
    given = set(fragments)
    if expected != given:
        raise TypeError(f"persisted-name kind {kind!r} takes fragment(s) {sorted(expected)}; got {sorted(given)}")
    for name, value in fragments.items():
        if not isinstance(value, str) or not _ID_FRAGMENT_PATTERN.match(value):
            raise ValueError(f"fragment {name}={value!r} does not match {_ID_FRAGMENT_PATTERN.pattern}")


def persisted_name(kind: str, key: str, **fragments: str) -> str:
    """The persisted name of ``kind`` for adapter ``key``, with its name ``fragments``.

    ``kind`` is a :data:`PERSISTED_NAME_PATTERNS` entry; ``fragments`` are its
    ``event_id`` / ``member_id`` / ``analysis_id``. The key and every fragment are
    validated, so a name that could not be read back by ``persisted_name_pattern`` is
    never generated.
    """
    template = _template(kind)
    validate_key(key)
    _validate_fragments(kind, template, fragments)
    return template.format(key=key, **fragments)


def persisted_name_pattern(kind: str) -> re.Pattern[str]:
    """The pattern that matches a persisted name of ``kind`` and captures each field."""
    cached = _COMPILED_PATTERNS.get(kind)
    if cached is not None:
        return cached

    template = _template(kind)
    pieces: list[str] = []
    for part in re.split(r"(\{[a-z_]+\})", template):
        match = re.fullmatch(r"\{([a-z_]+)\}", part)
        if match is None:
            pieces.append(re.escape(part))
        elif match.group(1) == "key":
            pieces.append(f"(?P<key>{ADAPTER_KEY_PATTERN.pattern[1:-1]})")
        else:
            pieces.append(f"(?P<{match.group(1)}>{_ID_FRAGMENT_PATTERN.pattern[1:-1]})")
    compiled = re.compile("^" + "".join(pieces) + "$")
    _COMPILED_PATTERNS[kind] = compiled
    return compiled
