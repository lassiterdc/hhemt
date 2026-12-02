"""Source metadata and download contract for public surface inputs (DR-11).

Fetch callables receive a private staging directory, never the published cache.
They return the files downloaded beneath it. The fetcher publishes each through a
``.part`` filename and records the bytes' checksums in ``manifest.json``.
For 3DEP, call ``select_project_records`` on discovered records before downloading.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypedDict

BBox = tuple[float, float, float, float]


class LicenseStatement(TypedDict):
    """Verbatim source terms, their public URL and the date they were read."""

    text: str
    url: str
    read_date: str


class SourceVariant(TypedDict):
    """Publisher product identity; a variant must be selected explicitly."""

    horizontal_epsg: int | Literal["per_file"]
    vertical_epsg: int | None
    data_year: str
    url: str


@dataclass(frozen=True)
class SourceDescriptor:
    """One source's native metadata and implementation, without eager network IO."""

    key: str
    label: str
    layer: Literal["elevation", "bathymetry", "land_cover", "footprints"]
    coverage: str
    horizontal_epsg: int | Literal["per_file"]
    vertical_epsg: int | None
    native_cell_size: float | None
    data_year: str
    license_statements: tuple[LicenseStatement, ...]
    license_applied: str
    license_reason: str | None
    fetch: Callable[[BBox, Path, Mapping[str, Any]], list[Path]]
    variants: Mapping[str, SourceVariant] = field(default_factory=dict)


def select_variant(descriptor: SourceDescriptor, options: Mapping[str, Any]) -> SourceDescriptor:
    """Resolve a publisher product without inventing a default variant."""
    name = options.get("variant")
    if not descriptor.variants:
        if name is not None:
            raise ValueError(f"source {descriptor.key!r} has no variants; available variants: []")
        return descriptor
    if not isinstance(name, str) or name not in descriptor.variants:
        raise ValueError(
            f"source {descriptor.key!r} requires options.variant; "
            f"available variants: {', '.join(sorted(descriptor.variants))}"
        )
    variant = descriptor.variants[name]
    return replace(
        descriptor,
        horizontal_epsg=variant["horizontal_epsg"],
        vertical_epsg=variant["vertical_epsg"],
        data_year=variant["data_year"],
    )


def select_project_records(records: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Refuse ambiguous 3DEP projects, or select the explicitly requested project.

    Descriptor discovery normalizes each tile's LiDAR project to ``project``.
    The fetcher also applies this rule to caller-provided ``tile_records``.
    """
    projects = {record["project"] for record in records}
    selected = options.get("project")
    if selected is None:
        if len(projects) > 1:
            raise ValueError("us_3dep_1m tiles name multiple LiDAR projects; supply options.project")
        return list(records)
    if selected not in projects:
        raise ValueError(f"3DEP project {selected!r} is absent from the tile records")
    return [record for record in records if record["project"] == selected]
