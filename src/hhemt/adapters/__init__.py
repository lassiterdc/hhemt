"""The solver-adapter seam: one interface, one registry, one module per adapter.

ADR-2 puts every solver-specific act behind one in-process adapter: ``declare``,
``provision``, ``build_inputs``, ``compose_launch``, ``judge_completion`` and
``consolidate``. ``base`` holds the interface and the two records it exchanges (the
descriptor a declare act returns and the launch stages a compose-launch act
returns); ``registry`` maps an adapter key to its adapter module and spells every
persisted name that carries a key.

The core never imports an adapter module directly: it asks the registry for a key, and
the registry imports that key's module on first use. A test module outside this package
is reached through ``HHEMT_TEST_ADAPTER_MODULES``.

Public surface:

    base.SolverAdapter          - the six-act interface
    base.Descriptor             - what a declare act returns (ADR-2, ADR-4)
    base.LaunchStage            - one process of the chain a compose-launch act returns (ADR-2, DR-1)
    base.SupplementaryInput     - a named set of per-element values an adapter declares (DR-11)
    base.LaunchCapabilities     - the descriptor's launch-capability field
    base.ParallelForm           - serial, openmp, mpi, gpu
    base.ScenarioInput          - the scenario inputs an adapter may accept
    base.CompletionVerdict      - what a judge-completion act returns
    registry.ADAPTER_MODULES    - key -> adapter module path (the in-tree key set)
    registry.register           - register an adapter instance by its declared key
    registry.get                - resolve a key, importing its module on first use
    registry.keys               - every key, in registration order
    registry.descriptor         - the declared descriptor of a key
    registry.family_for         - the consolidated-tree family of a key
    registry.persisted_name     - a persisted name carrying a key
"""

from __future__ import annotations

from hhemt.adapters.base import (
    ADAPTER_ACTS,
    RUNOFF_SOURCE_SELECTIONS,
    CompletionVerdict,
    Descriptor,
    LaunchCapabilities,
    LaunchStage,
    ParallelForm,
    ScenarioInput,
    SolverAdapter,
    SupplementaryElementKind,
    SupplementaryInput,
    validate_stage_chain,
)
from hhemt.adapters.registry import (
    ADAPTER_KEY_PATTERN,
    ADAPTER_MODULES,
    PERSISTED_NAME_PATTERNS,
    PINNED_TREE_FAMILIES,
    TEST_ADAPTER_MODULES_ENV,
    AdapterKeyError,
    AdapterRegistrationError,
    descriptor,
    family_for,
    get,
    is_registered,
    keys,
    persisted_name,
    persisted_name_pattern,
    register,
    resolve_tree_family,
    validate_key,
)

__all__ = [
    "ADAPTER_ACTS",
    "ADAPTER_KEY_PATTERN",
    "ADAPTER_MODULES",
    "PERSISTED_NAME_PATTERNS",
    "PINNED_TREE_FAMILIES",
    "RUNOFF_SOURCE_SELECTIONS",
    "TEST_ADAPTER_MODULES_ENV",
    "AdapterKeyError",
    "AdapterRegistrationError",
    "CompletionVerdict",
    "Descriptor",
    "LaunchCapabilities",
    "LaunchStage",
    "ParallelForm",
    "ScenarioInput",
    "SolverAdapter",
    "SupplementaryElementKind",
    "SupplementaryInput",
    "descriptor",
    "family_for",
    "get",
    "is_registered",
    "keys",
    "persisted_name",
    "persisted_name_pattern",
    "register",
    "resolve_tree_family",
    "validate_key",
    "validate_stage_chain",
]
