"""First-use source registry; importing it does not import source implementations.

Add a descriptor by mapping its key to its module in ``DESCRIPTOR_MODULES``.
That module calls ``register(SourceDescriptor(...))`` at import time. No fetcher
changes are needed for another source.
"""

from __future__ import annotations

import importlib

from hhemt.retrieval.base import SourceDescriptor

DESCRIPTOR_MODULES: dict[str, str] = {
    "us_3dep_1m": "hhemt.retrieval.descriptors.us_3dep_1m",
    "noaa_crm": "hhemt.retrieval.descriptors.noaa_crm",
    "nlcd": "hhemt.retrieval.descriptors.nlcd",
    "ms_building_footprints": "hhemt.retrieval.descriptors.ms_building_footprints",
}
_DESCRIPTORS: dict[str, SourceDescriptor] = {}


def register(descriptor: SourceDescriptor) -> None:
    """Register one descriptor, refusing a duplicate rather than overwriting it."""
    if descriptor.key in _DESCRIPTORS:
        raise ValueError(f"source descriptor {descriptor.key!r} is already registered")
    _DESCRIPTORS[descriptor.key] = descriptor


def get_descriptor(key: str) -> SourceDescriptor:
    """Load the requested source module once, then return its registered descriptor."""
    if key not in _DESCRIPTORS:
        if key not in DESCRIPTOR_MODULES:
            raise ValueError(f"unknown source descriptor {key!r}")
        importlib.import_module(DESCRIPTOR_MODULES[key])
    if key not in _DESCRIPTORS:
        raise ValueError(f"source module {DESCRIPTOR_MODULES[key]!r} did not register {key!r}")
    return _DESCRIPTORS[key]
