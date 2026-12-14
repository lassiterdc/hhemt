"""Review of chunk 1g.1: the new system field must be registered wherever every config field is enumerated."""

from __future__ import annotations

from hhemt.config.reprex_taxonomy import all_field_bucket
from hhemt.config.system import system_config
from hhemt.sensitivity_classes import FIELD_PRODUCTS


def test_hecras_mannings_is_bucketed_for_the_reprex_taxonomy() -> None:
    assert "hecras_mannings" in system_config.model_fields
    # It decides what the HEC-RAS geometry carries, as hecras_mesh does, so a reproducer keeps it.
    assert all_field_bucket("hecras_mannings") == all_field_bucket("hecras_mesh")


def test_hecras_mannings_changes_the_prepared_inputs_of_the_same_product_as_hecras_mesh() -> None:
    # Two sensitivity members that differ only in hecras_mannings differ in the written geometry, so they must not
    # share a class: the field belongs to the product that hecras_mesh belongs to.
    assert FIELD_PRODUCTS["system.hecras_mannings"] == FIELD_PRODUCTS["system.hecras_mesh"]
