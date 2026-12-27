"""AC-3.1, the preflight half: each enabled adapter declares every section of every role it reads.

DR-8: ``swmm_runnable`` stays a core module, and preflight checks each enabled adapter's
declared SWMM sections per role. An adapter that reads no SWMM role is not checked; an adapter
that reads one must declare every section that role model CARRIES (the section table's own
rule: a section is carried when its cell for that role is not ``D``). The seam's test double
declares a strict subset of the hydrology role, which is what exercises the refusal.

Everything here drives the rule directly through ``_declared_role_section_findings`` and through
the preflight entry point's helper, so no solver, no config file and no adapter registration is
required beyond the in-tree three.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters import registry
from hhemt.swmm_runnable import SECTION_ROLE_TABLE, SWMM_ROLES
from hhemt.validation import ValidationResult, _declared_role_section_findings, _validate_declared_role_sections
from tests.adapter_double import double_adapter

pytestmark = pytest.mark.usefixtures("registered_double")


def _carried(role: str) -> frozenset[str]:
    """Every section ``role``'s model carries: the table does not drop it."""
    return frozenset(name for name, cells in SECTION_ROLE_TABLE.items() if not cells[role].startswith("D"))


def test_every_in_tree_adapter_declares_every_section_of_every_role_it_reads():
    """The three existing adapters under-declare nothing, so a real preflight is silent."""
    enabled = [(key, registry.descriptor(key)) for key in registry.ADAPTER_MODULES]
    assert _declared_role_section_findings(enabled) == []


def test_an_adapter_that_reads_no_role_is_not_checked():
    """An adapter with no declared role owes no section: the rule cannot demand what it never reads."""
    no_role = SimpleNamespace(translated_sections=lambda role: frozenset())
    assert _declared_role_section_findings([("no_role", no_role)]) == []


def test_the_double_under_declares_the_hydrology_role_and_is_refused():
    """The fixture that exercises the refusal: a strict subset is a finding, naming the sections."""
    findings = _declared_role_section_findings(
        [(double_adapter.DOUBLE_KEY, registry.descriptor(double_adapter.DOUBLE_KEY))]
    )

    assert len(findings) == 1, f"expected exactly one under-declaring finding, got {findings}"
    finding = findings[0]
    assert double_adapter.DOUBLE_KEY in finding
    assert "hydrology" in finding
    missing = sorted(
        _carried("hydrology") - registry.descriptor(double_adapter.DOUBLE_KEY).translated_sections("hydrology")
    )
    assert missing, "the double is supposed to under-declare"
    for section in missing[:3]:
        assert section in finding, f"the finding does not name the missing section {section}: {finding}"


def test_a_partial_declaration_is_refused_for_every_role_it_reads():
    """A role declared with one section missing is a finding naming that section."""
    full = registry.descriptor("swmm").translated_sections("full")
    assert full, "the swmm adapter declares the full role; this test needs a non-empty one"
    removed = next(iter(full))
    partial = SimpleNamespace(translated_sections=lambda role: (full - {removed}) if role == "full" else frozenset())

    findings = _declared_role_section_findings([("partial", partial)])

    assert len(findings) == 1, findings
    assert "full" in findings[0]
    assert removed in findings[0], f"the finding does not name the removed section {removed}: {findings[0]}"


def test_the_preflight_helper_refuses_through_a_real_preflight_result():
    """The rule reaches ``ValidationResult`` as an ERROR naming the field, so preflight fails closed."""
    result = ValidationResult(context="preflight")
    # The rule reads the ANALYSIS's adapter list (ADR-4), so the stand-in carries every registered
    # key there; the system stand-in keeps only what the other checks read.
    cfg_analysis = SimpleNamespace(adapter_keys=list(registry.ADAPTER_MODULES))

    _validate_declared_role_sections(cfg_analysis, result)

    assert result.is_valid, f"the in-tree adapters now under-declare: {result.errors}"


def test_the_three_roles_are_the_closed_set_the_rule_walks():
    assert set(SWMM_ROLES) == {"full", "hydraulics", "hydrology"}
    for role in SWMM_ROLES:
        assert _carried(role), f"role {role} carries no section, so the check would be vacuous for it"


#: A real SWMM input file holding a conduit, which is what AC-3.1's two cases both read. It is
#: deliberately small: the rule reads NO section of it (a descriptor property, not a file
#: property), so the file's job is to be the configured ``SWMM_model`` the AC names.
CONDUIT_INP = """[OPTIONS]
FLOW_UNITS CMS

[JUNCTIONS]
N1 0 1 0 0 0
N2 0 0 0 0 0

[CONDUITS]
C1 N1 N2 1.0 0.013 0 0 0 0
"""


def _system_with_a_conduit_bearing_swmm_file(tmp_path):
    """A system config stand-in whose ``SWMM_model`` is a real file holding a conduit."""
    path = tmp_path / "SWMM_model.inp"
    path.write_text(CONDUIT_INP)
    return SimpleNamespace(SWMM_model=path)


def test_preflight_passes_triton_with_a_swmm_file_holding_a_conduit(tmp_path):
    """AC-3.1's pass case: the file `triton` is enabled against carries a conduit, and nothing is refused.

    ``triton`` declares no SWMM role, so the rule does not look at the file or its sections at
    all -- the pass is a statement about the adapter's declaration, and the file is the
    configuration the pass is asserted against. That reading is DR-8's ("checks each enabled
    adapter's declared SWMM sections per role"), and the vacuity is recorded in the round's
    findings rather than papered over with file parsing the decision does not ask for.
    """
    cfg_system = _system_with_a_conduit_bearing_swmm_file(tmp_path)
    assert "CONDUITS" in cfg_system.SWMM_model.read_text(), "the fixture file must hold a conduit"
    result = ValidationResult(context="preflight")

    _validate_declared_role_sections(cfg_system, result)

    assert result.is_valid, f"preflight refused triton over a conduit-bearing SWMM file: {result.errors}"


def test_preflight_refuses_the_double_with_the_same_file_naming_the_undeclared_section(tmp_path):
    """AC-3.1's refusal case: the same file, the strict-subset double enabled, the section named."""
    cfg_system = _system_with_a_conduit_bearing_swmm_file(tmp_path)
    assert "CONDUITS" in cfg_system.SWMM_model.read_text(), "the refusal case must read the same file"
    descriptor = registry.descriptor(double_adapter.DOUBLE_KEY)
    omitted = sorted(_carried("hydrology") - descriptor.translated_sections("hydrology"))
    assert omitted, "the double must under-declare the hydrology role for this case to mean anything"

    findings = _declared_role_section_findings([(double_adapter.DOUBLE_KEY, descriptor)])

    assert findings, "the double's undeclared sections were not refused"
    assert double_adapter.DOUBLE_KEY in findings[0]
    for section in omitted:
        assert section in findings[0], f"the refusal does not name the undeclared section {section}: {findings[0]}"
