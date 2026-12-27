"""The registered test double: importing this module puts ``DOUBLE`` in the adapter registry."""

from __future__ import annotations

from hhemt.adapters import registry
from tests.adapter_double.double_adapter import DoubleAdapter

DOUBLE = DoubleAdapter()
registry.register(DOUBLE)
