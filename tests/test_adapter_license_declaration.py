"""AC-L1-1: declaration shape and quotations against independently read source text.

These snapshots are not imported from the declaration: they are the pinned texts
read on 2026-12-01. Tests need neither solver builds nor network access. Only
whitespace is normalized when checking quotations against the source snapshots.
"""

from dataclasses import FrozenInstanceError, replace
from datetime import date

import pytest

from hhemt.adapters import base, registry
from hhemt.adapters.license import NOT_LEGAL_ADVICE, LicenseDeclaration, ProgramLicense
from tests.adapter_double import double_adapter

# https://github.com/lassiterdc/triton/blob/deefa6e6/LICENSE
TRITON_TERMS = """TRITON Software License

Copyright (c) 2019-present, UT-Battelle, LLC and Tennessee Technological University.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

1.  Redistributions of source code must retain the above copyright notice, this list
of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this
list of conditions and the following disclaimer in the documentation and/or other
materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors maybe
used to endorse or promote products derived from this software without specific prior
written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
"""

# USEPA/Stormwater-Management-Model, v5.2.4:
# https://github.com/USEPA/Stormwater-Management-Model/blob/7952ca837988b1c32f791812eccc9fd64547e093/README.md
# No LICENSE exists in that tag. The whole Disclaimer and release paragraph follow,
# wrapped for readability, not inferred from a website or SPDX badge.
SWMM_TERMS = """The United States Environmental Protection Agency (EPA) GitHub project code is provided on an "as is"
basis and the user assumes responsibility for its use. EPA has relinquished control of the information and no longer
has responsibility to protect the integrity, confidentiality, or availability of the information. Any reference to
specific commercial products, processes, or services by service mark, trademark, manufacturer, or otherwise, does not
constitute or imply their endorsement, recommendation or favoring by EPA. The EPA seal and logo shall not be used in
any manner to imply endorsement of any commercial product or activity by EPA or the United States Government.

SWMM is a dynamic hydrology-hydraulic water quality simulation model. It is used for single event or long-term
(continuous) simulation of runoff quantity and quality from primarily urban areas. SWMM source code is written in the
C Programming Language and released in the Public Domain.
"""

SOURCE_TERMS = {"TRITON": TRITON_TERMS, "EPA SWMM": SWMM_TERMS}


def _contains_quote(text, quote):
    return " ".join(quote.split()) in " ".join(text.split())


@pytest.mark.parametrize(
    "key,programs",
    [
        ("triton", ("TRITON",)),
        ("tritonswmm", ("TRITON", "EPA SWMM")),
        ("swmm", ("EPA SWMM",)),
        ("tritonloose", ("TRITON", "EPA SWMM")),
    ],
)
def test_registered_declarations_quote_the_reviewed_programs(key, programs):
    declaration = registry.get(key).declare().license_declaration
    assert isinstance(declaration, LicenseDeclaration)
    assert tuple(program.program for program in declaration.programs) == programs
    for program in declaration.programs:
        assert program.terms_name.strip()
        assert program.terms_version.strip()
        assert date.fromisoformat(program.date_read).isoformat() == program.date_read
        assert program.status == "conditional"
        assert program.permitted_routes
        assert program.permitted_routes <= {"build_from_source", "user_supplied_binary", "container_image"}
        assert program.acceptance_required is False
        assert program.conditions
        for quotation in program.conditions:
            assert _contains_quote(SOURCE_TERMS[program.program], quotation), (program.program, quotation)


def test_quote_guard_rejects_an_invented_condition():
    assert not _contains_quote(TRITON_TERMS, "A commercial run requires payment to the toolkit author.")
    assert not _contains_quote(SWMM_TERMS, "Redistribution of source code is forbidden.")


def test_triton_redistribution_and_nonendorsement_clauses_are_all_retained():
    program = registry.descriptor("triton").license_declaration.programs[0]
    assert len(program.conditions) == 3  # The license's numbered clauses, not an adapter count.
    assert "Redistributions of source code" in program.conditions[0]
    assert "Redistributions in binary form" in program.conditions[1]
    assert "endorse or promote" in program.conditions[2]
    assert program.permitted_routes == {"build_from_source", "container_image"}
    assert program.spdx is None  # BSD-style, not a claim of exact SPDX equivalence.


def test_swmm_records_public_domain_and_the_epa_endorsement_restriction():
    program = registry.descriptor("swmm").license_declaration.programs[0]
    assert program.terms_version == "USEPA/Stormwater-Management-Model@v5.2.4:README.md"
    assert any("Public Domain" in quote for quote in program.conditions)
    assert any("EPA seal and logo" in quote for quote in program.conditions)
    assert any('"as is"' in quote for quote in program.conditions)
    assert program.permitted_routes == {"build_from_source", "user_supplied_binary", "container_image"}


def test_coupled_declaration_uses_the_same_reviewed_terms_as_each_standalone():
    coupled = registry.descriptor("tritonswmm").license_declaration
    assert coupled.programs == (
        *registry.descriptor("triton").license_declaration.programs,
        *registry.descriptor("swmm").license_declaration.programs,
    )


@pytest.mark.contract("adapter-registry-leak")
@pytest.mark.usefixtures("registered_double")
def test_double_is_explicitly_cleared_without_programs():
    declaration = registry.descriptor(double_adapter.DOUBLE_KEY).license_declaration
    assert declaration.programs == ()
    assert declaration.status == "cleared"
    assert "not legal advice" in NOT_LEGAL_ADVICE.lower()


def _program(**changes):
    fields = dict(
        program="Example",
        terms_name="Example terms",
        terms_version="example-1",
        date_read="2026-12-01",
        status="cleared",
        permitted_routes=frozenset({"build_from_source"}),
        acceptance_required=False,
        conditions=("An independently reviewed condition.",),
    )
    fields.update(changes)
    return ProgramLicense(**fields)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"status": "approved"}, "status"),
        ({"permitted_routes": frozenset({"download"})}, "unknown route"),
        ({"permitted_routes": {"build_from_source"}}, "frozenset"),
        ({"conditions": ()}, "conditions"),
        ({"conditions": ("",)}, "conditions"),
        ({"terms_version": ""}, "terms_version"),
        ({"date_read": "2026-02-30"}, "day"),
        ({"acceptance_required": "false"}, "acceptance_required"),
    ],
)
def test_descriptor_construction_refuses_invalid_program_records(changes, match):
    with pytest.raises(ValueError, match=match):
        base.Descriptor(
            key="example",
            label="Example",
            launch_capabilities=base.LaunchCapabilities(frozenset({"serial"})),
            license_declaration=LicenseDeclaration((_program(**changes),)),
        )


def test_descriptor_allows_absence_but_refuses_an_untyped_declaration():
    descriptor = base.Descriptor("example", "Example", base.LaunchCapabilities(frozenset({"serial"})))
    assert descriptor.license_declaration is None  # The resolution gate belongs to L2.
    with pytest.raises(ValueError, match="license_declaration"):
        replace(descriptor, license_declaration="cleared")


@pytest.mark.parametrize("programs", [[_program()], ("cleared",)])
def test_declaration_requires_an_immutable_tuple_of_records(programs):
    with pytest.raises(ValueError, match="programs"):
        LicenseDeclaration(programs)


def test_declaration_status_does_not_hide_unresolved_or_conditional_programs():
    cleared = _program()
    conditional = replace(cleared, status="conditional")
    unresolved = replace(cleared, status="unresolved", permitted_routes=frozenset())
    assert LicenseDeclaration((cleared,)).status == "cleared"
    assert LicenseDeclaration((cleared, conditional)).status == "conditional"
    assert LicenseDeclaration((conditional, unresolved)).status == "unresolved"
    with pytest.raises(FrozenInstanceError):
        cleared.status = "unresolved"
    with pytest.raises(FrozenInstanceError):
        LicenseDeclaration().programs = (cleared,)
