"""Renderer arms, labels and display order derived from adapter declarations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

from hhemt.adapters import registry
from hhemt.config.analysis import ordered_adapter_keys

RENDERER_ORDER: tuple[str, ...] = ("peak_flood_depth", "conduit_flow")


def _ordered_keys(keys) -> list[str]:
    return ordered_adapter_keys(SimpleNamespace(adapter_keys=list(keys)))


class _ModelOrder(Sequence[str]):
    """A live sequence, including adapters registered after a caller imports it."""

    def __init__(self, *, coupled_first: bool = False):
        self._coupled_first = coupled_first

    def _values(self) -> list[str]:
        keys = _ordered_keys(registry.keys())
        if self._coupled_first:
            keys.sort(key=lambda key: not registry.descriptor(key).is_coupled)
        return keys

    def __getitem__(self, index):
        return self._values()[index]

    def __len__(self) -> int:
        return len(registry.keys())

    def __iter__(self):
        return iter(self._values())


class _ArmGroups(Mapping[str, dict[str, str]]):
    """The in-tree consolidation matrix, derived on access.

    External adapters own their consolidation acts rather than entries in the
    core writer's mode table. Rendering resolves every listed adapter directly
    from its descriptor below, including external adapters.
    """

    def __getitem__(self, kind: str) -> dict[str, str]:
        if kind not in RENDERER_ORDER:
            raise KeyError(kind)
        return {
            key: registry.descriptor(key).consolidated_groups[kind]
            for key in _ordered_keys(registry.ADAPTER_MODULES)
            if kind in registry.descriptor(key).consolidated_groups
        }

    def __iter__(self):
        return iter(RENDERER_ORDER)

    def __len__(self) -> int:
        return len(RENDERER_ORDER)


class _DisplayNames(Mapping[str, str]):
    """Live labels for both in-tree and externally registered adapters."""

    def __getitem__(self, key: str) -> str:
        if key not in registry.keys():
            raise KeyError(key)
        return registry.descriptor(key).label

    def __iter__(self):
        return iter(_ordered_keys(registry.keys()))

    def __len__(self) -> int:
        return len(registry.keys())


# Views preserve the public lookup/iteration API without freezing registry state
# in modules that use ``from ... import``. The legacy tie-break stays coupled-first.
PAGE_MODEL_ORDER: Sequence[str] = _ModelOrder()
MODEL_ORDER: Sequence[str] = _ModelOrder(coupled_first=True)
ARM_GROUPS: Mapping[str, dict[str, str]] = _ArmGroups()
MODEL_DISPLAY_NAMES: Mapping[str, str] = _DisplayNames()


def arms_for(renderer_kind: str, enabled_model_types) -> list[str]:
    """Every model arm this renderer can plot for this analysis, in MODEL_ORDER.

    Returns [] when the renderer is not applicable to the analysis at all --
    which is the condition the callers' skip placeholder answers.
    """
    enabled = set(enabled_model_types)
    return [
        key for key in MODEL_ORDER if key in enabled and renderer_kind in registry.descriptor(key).consolidated_groups
    ]


def resolve_arm_group(renderer_kind: str, enabled_model_types, *, model_type: str | None = None) -> str | None:
    """The DataTree group for one arm, or None when there is no applicable arm.

    `model_type=None` selects the FIRST applicable arm in MODEL_ORDER, which
    reproduces the retired coupled-wins behaviour byte-for-byte for the legacy
    single-figure rules. An explicit `model_type` selects that arm and returns
    None if it is not applicable, so a caller iterating `arms_for` never has to
    re-check applicability.
    """
    arms = arms_for(renderer_kind, enabled_model_types)
    if not arms:
        return None
    if model_type is None:
        return registry.descriptor(arms[0]).consolidated_groups[renderer_kind]
    if model_type not in arms:
        return None
    return registry.descriptor(model_type).consolidated_groups[renderer_kind]


def groups_for(renderer_kind: str, enabled_model_types) -> list[str]:
    """Every applicable group for this renderer -- the union a shared colour
    scale must span so one arm's range is never borrowed by another."""
    return [
        registry.descriptor(key).consolidated_groups[renderer_kind]
        for key in arms_for(renderer_kind, enabled_model_types)
    ]


def page_sections(enabled_model_types) -> list[tuple[str, str, str]]:
    """Ordered `(model_type, renderer_kind, group)` sections for one scenario page.

    Group by adapter in registration order, then by renderer kind. A renderer
    section exists exactly when that adapter declares its consolidated group.
    """
    out: list[tuple[str, str, str]] = []
    enabled = set(enabled_model_types)
    for model in PAGE_MODEL_ORDER:
        if model not in enabled:
            continue
        for kind in RENDERER_ORDER:
            group = registry.descriptor(model).consolidated_groups.get(kind)
            if group is not None:
                out.append((model, kind, group))
    return out


def arm_label(enabled_model_types) -> str:
    """Label the legacy single surface arm, using its coupled-first tie-break."""
    arms = arms_for("peak_flood_depth", enabled_model_types)
    return MODEL_DISPLAY_NAMES[arms[0]] if arms else ""
