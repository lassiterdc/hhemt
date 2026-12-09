"""Typed, ordered surface provenance with atomic stage publication.

A stage is visible only after the complete validated record replaces record.json.
The preparing process owns this record; concurrent writers are not supported.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from hhemt.surface.config import SurfaceModel

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class SurfaceInput(SurfaceModel):
    name: str
    path: Path
    sha256: Sha256
    role: str
    horizontal_epsg: int | None = Field(default=None, gt=0)
    vertical_epsg: int | None = Field(default=None, gt=0)
    horizontal_epsg_origin: Literal["read", "supplied"] | None = None
    vertical_epsg_origin: Literal["read", "supplied"] | None = None
    data_year: str | None = None
    data_year_origin: Literal["read", "supplied", "unknown", "absent"]

    @model_validator(mode="after")
    def _year_origin(self) -> SurfaceInput:
        if self.data_year_origin == "absent" and self.data_year is not None:
            raise ValueError("absent data_year_origin requires an absent data_year")
        if self.data_year_origin == "unknown" and self.data_year != "unknown":
            raise ValueError("unknown data_year_origin requires data_year: unknown")
        if self.data_year_origin in {"read", "supplied"} and self.data_year is None:
            raise ValueError("read/supplied data_year_origin requires data_year")
        return self

    @model_validator(mode="after")
    def _epsg_origins(self) -> SurfaceInput:
        for field in ("horizontal_epsg", "vertical_epsg"):
            if getattr(self, f"{field}_origin") is not None and getattr(self, field) is None:
                raise ValueError(f"{field}_origin requires {field}")
        return self


class SurfaceOperation(SurfaceModel):
    op: str
    params: dict[str, Any] = Field(default_factory=dict)


class SurfaceOutput(SurfaceModel):
    product: str
    path: Path
    sha256: Sha256


class SurfaceStage(SurfaceModel):
    stage: str
    inputs: list[SurfaceInput]
    operations: list[SurfaceOperation]
    outputs: list[SurfaceOutput]


class ProjGrid(SurfaceModel):
    path: Path
    sha256: Sha256


class MissingAudit(SurfaceModel):
    cell_count: int = Field(ge=0)
    area_m2: float = Field(ge=0)
    largest_connected_area_m2: float = Field(ge=0)


class FootprintCoverage(SurfaceModel):
    """Threshold-free system figures; analysis coverage lives outside this record."""

    mask_cell_count: int = Field(ge=0)
    fraction_sha256: Sha256


class DataYears(SurfaceModel):
    """The data-year decision over the year-tracked inputs, as last made for the cached products.

    ``observed`` is the sorted set of distinct calendar-year intervals of the inputs whose data year is
    known, ``acknowledged`` the stanza's acknowledgement at the decision, ``unknown`` the names of the
    inputs whose data year is the explicit value ``unknown``, and ``inputs`` the year-tracked rows the
    decision was made over.
    """

    observed: list[str] = Field(default_factory=list)
    acknowledged: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    inputs: list[SurfaceInput] = Field(default_factory=list)


class SurfaceRecord(SurfaceModel):
    schema_version: Literal[1] = 1
    stages: list[SurfaceStage] = Field(default_factory=list)
    proj_grids: list[ProjGrid] = Field(default_factory=list)
    missing_value_audit: dict[Literal["inside_source", "between_sources", "outside_sources"], MissingAudit] = Field(
        default_factory=dict
    )
    footprint_coverage: FootprintCoverage | None = None
    data_years: DataYears | None = None

    @classmethod
    def read(cls, path: Path | str) -> SurfaceRecord:
        """Load and validate an existing record, refusing malformed provenance."""
        return cls.model_validate_json(Path(path).read_text())

    def write(self, path: Path | str) -> None:
        """Validate the whole record before replacing it in the same directory."""
        payload = type(self).model_validate(self.model_dump()).model_dump_json(indent=2) + "\n"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(payload)
            Path(temporary).replace(path)
        finally:
            # EXEMPT-DU: system-dir
            Path(temporary).unlink(missing_ok=True)

    def append_stage(self, path: Path | str, stage: SurfaceStage | dict[str, Any]) -> None:
        """Publish one stage, leaving both memory and disk unchanged on failure."""
        stage = SurfaceStage.model_validate(stage)
        updated = self.model_copy(update={"stages": [*self.stages, stage]})
        updated.write(path)
        self.stages = updated.stages
