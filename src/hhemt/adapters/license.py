"""Adapter-owned solver terms, read as engineering declarations, not legal advice.

DR-12 separates a terms reading from the gate that consumes it. ``conditional``
means the quoted notice/endorsement conditions still apply; it does not invent an
acceptance requirement where the text contains none. Terms versions identify the
reviewed source, not a claim that every configurable solver revision is identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from hhemt.adapters.base import Descriptor, LaunchStage

NOT_LEGAL_ADVICE = "These solver license declarations are not legal advice."
LICENSE_STATUSES = frozenset({"cleared", "conditional", "unresolved"})
PROVISION_ROUTES = frozenset({"build_from_source", "user_supplied_binary", "container_image"})


@dataclass(frozen=True, slots=True)
class ProgramLicense:
    """One program's reviewed terms and verbatim conditions (whitespace preserved).

    ``terms_version`` is the acceptance token. ``date_read`` is an ISO calendar
    date, kept as text so the declaration can be serialized without a date codec.
    SPDX is optional: a BSD-style text is not assumed to be an exact SPDX license.
    """

    program: str
    terms_name: str
    terms_version: str
    date_read: str
    status: Literal["cleared", "conditional", "unresolved"]
    permitted_routes: frozenset[str]
    acceptance_required: bool
    conditions: tuple[str, ...]
    spdx: str | None = None

    def __post_init__(self) -> None:
        for name in ("program", "terms_name", "terms_version", "date_read"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ProgramLicense.{name} must be a non-empty string")
        if self.spdx is not None and (not isinstance(self.spdx, str) or not self.spdx.strip()):
            raise ValueError("ProgramLicense.spdx must be a non-empty string or None")
        if self.date_read != date.fromisoformat(self.date_read).isoformat():
            raise ValueError("ProgramLicense.date_read must be an ISO calendar date")
        if self.status not in LICENSE_STATUSES:
            raise ValueError(f"ProgramLicense.status is unknown: {self.status!r}")
        if not isinstance(self.permitted_routes, frozenset):
            raise ValueError("ProgramLicense.permitted_routes must be a frozenset")
        unknown = self.permitted_routes - PROVISION_ROUTES
        if unknown:
            raise ValueError(f"ProgramLicense.permitted_routes carries unknown route(s): {sorted(unknown)}")
        if not isinstance(self.acceptance_required, bool):
            raise ValueError("ProgramLicense.acceptance_required must be a bool")
        if not isinstance(self.conditions, tuple) or not self.conditions:
            raise ValueError("ProgramLicense.conditions must be a non-empty tuple of quotations")
        if any(not isinstance(condition, str) or not condition.strip() for condition in self.conditions):
            raise ValueError("ProgramLicense.conditions must contain non-empty quotations")


@dataclass(frozen=True, slots=True)
class LicenseDeclaration:
    """All programs an adapter invokes; an empty tuple is cleared (the test double).

    A declaration is unresolved if any program is unresolved, and conditional if
    any remaining program is conditional. Consumers must not infer clearance from
    the mere presence of this record.
    """

    programs: tuple[ProgramLicense, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.programs, tuple) or any(not isinstance(p, ProgramLicense) for p in self.programs):
            raise ValueError("LicenseDeclaration.programs must be a tuple of ProgramLicense records")

    @property
    def status(self) -> str:
        if any(program.status == "unresolved" for program in self.programs):
            return "unresolved"
        if any(program.status == "conditional" for program in self.programs):
            return "conditional"
        return "cleared"


def license_refusals(
    descriptor: Descriptor,
    *,
    routes: Collection[str] | None = None,
    accepted: Mapping[str, str] | None = None,
) -> list[str]:
    """Return every license refusal for this adapter, without resolving it again.

    Context-free resolution checks declarations and unresolved terms only. A full
    preflight/run check also supplies routes and the adapter-keyed acceptance map.
    Every invoked program must permit at least one requested route.
    """
    key = descriptor.key
    declaration = descriptor.license_declaration
    if declaration is None:
        return [f"adapter {key!r} has no license declaration. {NOT_LEGAL_ADVICE}"]
    refusals = []
    for program in declaration.programs:
        prefix = f"adapter {key!r}, program {program.program!r}"
        if program.status == "unresolved":
            refusals.append(f"{prefix}: license terms are unresolved. {NOT_LEGAL_ADVICE}")
        if routes is not None and not program.permitted_routes.intersection(routes):
            refusals.append(
                f"{prefix}: requested route(s) {sorted(routes)} are not permitted; "
                f"permitted routes: {sorted(program.permitted_routes)}"
            )
        if accepted is not None and program.acceptance_required and accepted.get(key) != program.terms_version:
            refusals.append(
                f"{prefix}: solver_license_acceptance[{key!r}] must accept terms version "
                f"{program.terms_version!r}; recorded {accepted.get(key)!r}. {NOT_LEGAL_ADVICE}"
            )
    return refusals


@dataclass(frozen=True, slots=True)
class StageRef:
    """A launch stage as configuration names it: its name, and the image digest it runs in (``None`` for none).

    A :class:`~hhemt.adapters.base.LaunchStage` carries both attributes, so it passes wherever a stage is read for
    its route. Preflight and the provenance record see a stage only through ``solver_images``, because a chain is
    composed against a run and neither has one.
    """

    name: str
    image: str | None = None


#: The name every registered adapter gives its one stage, and the stage a configuration that names none stands for.
DEFAULT_STAGE_NAME = "solve"


def configured_stages(key: str, cfg_system: object | None) -> tuple[StageRef, ...]:
    """The stages ``cfg_system.solver_images`` names for adapter ``key``, in configured order.

    An image entry (a SHA-256 alone) names an image-bearing stage; an engine entry names a stage that runs a
    user-installed engine. An adapter with no entry has one stage, :data:`DEFAULT_STAGE_NAME`, provisioned the
    way the cluster provisions everything else.
    """
    entries = (getattr(cfg_system, "solver_images", None) or {}).get(key) or {}
    if not entries:
        return (StageRef(DEFAULT_STAGE_NAME),)
    return tuple(StageRef(name, entry.sha256 if entry.engine_dir is None else None) for name, entry in entries.items())


def provision_routes(
    key: str, stage: StageRef | LaunchStage, cfg_system: object | None, cfg_hpc_system: object | None
) -> str:
    """Derive DR-12's route for one stage of one adapter (DR-3).

    ``container_image`` when the stage names an image, or ``cfg_system.solver_images`` names one for it, or the
    cluster's ContainerSpec is set. ``user_supplied_binary`` when ``solver_images`` names a user-installed engine
    for that adapter and stage: an explicit entry is more specific than the cluster's container, so it decides
    first. Otherwise ``build_from_source``. ContainerSpec lives on hpc_system_config, shared by its partitions,
    rather than on PartitionSpec. No user-supplied-binary route is inferred from a path.
    """
    entry = ((getattr(cfg_system, "solver_images", None) or {}).get(key) or {}).get(stage.name)
    if stage.image is not None or (entry is not None and entry.engine_dir is None):
        return "container_image"
    if entry is not None:
        return "user_supplied_binary"
    return "container_image" if getattr(cfg_hpc_system, "container", None) is not None else "build_from_source"


# Read from github.com/lassiterdc/triton, deefa6e6:LICENSE, 2026-12-01.
# Source/binary redistribution is expressly permitted, subject to these three
# clauses. No explicit acceptance is demanded. Keep the nonstandard "maybe" as
# written rather than silently relabelling the text BSD-3-Clause.
TRITON_LICENSE = ProgramLicense(
    program="TRITON",
    terms_name="TRITON Software License",
    terms_version="lassiterdc/triton@deefa6e6:LICENSE",
    date_read="2026-12-01",
    status="conditional",
    permitted_routes=frozenset({"build_from_source", "container_image"}),
    acceptance_required=False,
    conditions=(
        "1.  Redistributions of source code must retain the above copyright notice, this list\n"
        "of conditions and the following disclaimer.",
        "2. Redistributions in binary form must reproduce the above copyright notice, this\n"
        "list of conditions and the following disclaimer in the documentation and/or other\n"
        "materials provided with the distribution.",
        "3. Neither the name of the copyright holder nor the names of its contributors maybe\n"
        "used to endorse or promote products derived from this software without specific prior\n"
        "written permission.",
    ),
)

# SWMM_tag_key's default v5.2.4 resolves to 7952ca837988b1c32f791812eccc9fd64547e093
# in github.com/USEPA/Stormwater-Management-Model. That tree has no LICENSE file:
# README.md supplies both the public-domain release and the EPA disclaimer.
# Public domain permits all three routes; the endorsement restriction remains.
# DR-12 deliberately uses this reviewed EPA text for the coupled program too,
# not a claim that the vendored SWMM has the standalone solver's numeric version.
SWMM_LICENSE = ProgramLicense(
    program="EPA SWMM",
    terms_name="EPA SWMM public-domain release and disclaimer",
    terms_version="USEPA/Stormwater-Management-Model@v5.2.4:README.md",
    date_read="2026-12-01",
    status="conditional",
    permitted_routes=PROVISION_ROUTES,
    acceptance_required=False,
    conditions=(
        "SWMM source code is written in the C Programming Language and released in the Public Domain.",
        'The United States Environmental Protection Agency (EPA) GitHub project code is provided on an "as is" '
        "basis and the user assumes responsibility for its use.",
        "The EPA seal and logo shall not be used in any manner to imply endorsement of any commercial product "
        "or activity by EPA or the United States Government.",
    ),
)
