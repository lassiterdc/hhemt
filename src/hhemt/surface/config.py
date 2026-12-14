"""Solver-neutral surface preparation stanza.

Paths need not exist when configuration is parsed. Raster-dependent checks belong
in preparation/preflight; every missing-cell cause must be configured explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class SurfaceModel(BaseModel):
    """Reject misspelled fields, including parameters unused by a method."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class InputReference(SurfaceModel):
    """A local file or a retrieval descriptor, never both.

    ``license`` is the license of a user-supplied file: an SPDX identifier, or the explicit value ``unknown``. Left
    unset it is shown as ``unknown`` in the report's licensing subsection and listed as a finding by bundle and
    publish. A descriptor-backed layer takes the license its descriptor records, so it carries none of its own.
    """

    path: Path | None = None
    descriptor: str | None = Field(default=None, min_length=1)
    data_year: str | None = None
    license: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "An SPDX license identifier for a supplied file, or `unknown`. An unset value is reported as "
            "`unknown` and listed as a finding when the analysis is bundled or published. The field is refused "
            "beside `descriptor`, whose record states the license."
        ),
    )

    @model_validator(mode="after")
    def _one_location(self) -> InputReference:
        if (self.path is None) == (self.descriptor is None):
            raise ValueError("Specify exactly one of path and descriptor")
        return self

    @model_validator(mode="after")
    def _license_beside_path(self) -> InputReference:
        if self.descriptor is not None and self.license is not None:
            raise ValueError("license is refused beside descriptor: the descriptor records its own license")
        return self


class SurfaceSource(InputReference):
    """One precedence rank; descriptor references are filled before preparation."""

    name: str = Field(pattern=r"^[A-Za-z0-9_.]+$")
    horizontal_epsg: int | None = Field(default=None, gt=0, strict=True)
    vertical_epsg: int | None = Field(default=None, gt=0, strict=True)
    vertical_offset_m: float | None = None
    resampling: Literal["nearest", "bilinear", "cubic", "average"] | None = None
    descriptor_options: dict[str, Any] = Field(default_factory=dict)
    _origins: dict[str, Literal["read"]] = PrivateAttr(default_factory=dict)

    @property
    def origins(self) -> dict[str, Literal["read"]]:
        """The reference fields a descriptor filled (DR-11), each with origin ``read``; an own value has none."""
        return dict(self._origins)

    @model_validator(mode="after")
    def _path_references(self) -> SurfaceSource:
        if self.path is not None and (self.horizontal_epsg is None or self.vertical_epsg is None):
            raise ValueError("A path source requires integer horizontal_epsg and vertical_epsg")
        return self


class RefuseMissing(SurfaceModel):
    method: Literal["refuse"]


class ConstantMissing(SurfaceModel):
    method: Literal["constant"]
    value: float


class InterpolateMissing(SurfaceModel):
    method: Literal["interpolate"]
    max_search_distance_m: float = Field(gt=0)
    smoothing_iterations: int = Field(ge=0, strict=True)


class MaskMissing(SurfaceModel):
    method: Literal["mask"]


class FillAfterAggregation(SurfaceModel):
    """Keep masked averaging for targets beyond the source bounds."""

    method: Literal["fill_after_aggregation"]
    value: float


MissingPolicy = Annotated[
    RefuseMissing | ConstantMissing | InterpolateMissing | MaskMissing,
    Field(discriminator="method"),
]
OutsideMissingPolicy = Annotated[
    RefuseMissing | ConstantMissing | InterpolateMissing | MaskMissing | FillAfterAggregation,
    Field(discriminator="method"),
]


class MissingValues(SurfaceModel):
    inside_source: MissingPolicy
    between_sources: MissingPolicy
    outside_sources: OutsideMissingPolicy


class RefuseUnsupportedRoughness(SurfaceModel):
    method: Literal["refuse"]


class ConstantUnsupportedRoughness(SurfaceModel):
    method: Literal["constant"]
    value: float = Field(gt=0)


RoughnessUnsupportedPolicy = RefuseUnsupportedRoughness | ConstantUnsupportedRoughness


class OutsideWatershed(SurfaceModel):
    treatment: Literal["bathtub", "open"]
    wall_elevation: float | None = None

    @model_validator(mode="after")
    def _wall_requirement(self) -> OutsideWatershed:
        if self.treatment == "bathtub" and self.wall_elevation is None:
            raise ValueError("bathtub requires wall_elevation")
        if self.treatment == "open" and self.wall_elevation is not None:
            raise ValueError("open refuses wall_elevation")
        return self


class StorageDispositions(SurfaceModel):
    """Storage-fill polygons and the SWMM storage nodes deliberately left unfilled."""

    fill_layer: Path
    node_attribute: str = Field(min_length=1)
    fill_elevation_attribute: str = Field(min_length=1, description="Per-record fill elevation in meters.")
    bypass: list[str] = Field(default_factory=list)


class SurfacePreparation(SurfaceModel):
    """System-tier inputs and explicit treatment of all three missing causes.

    The system-level validator owns fetch_buffer_m's anchor-dependent presence
    rule. The data-year check (``surface.years``) reads the year-tracked rows and ``acknowledged_data_year_intervals``.
    """

    sources: list[SurfaceSource] = Field(min_length=1)
    missing_values: MissingValues
    outside_watershed: OutsideWatershed
    footprints: InputReference | None = None
    storage: StorageDispositions | None = None
    roughness_unsupported: RoughnessUnsupportedPolicy | None = Field(
        default=None,
        discriminator="method",
        description=(
            "Treatment of target cells with no land-cover support. Required, with no default, when a land cover "
            "raster is configured, and the roughness builder refuses a configuration that omits this field."
        ),
    )
    fetch_buffer_m: float | None = Field(default=None, ge=0)
    acknowledged_data_year_intervals: list[str] = Field(
        default_factory=list,
        description=(
            "The list must equal the set of distinct calendar-year intervals, written `YYYY/YYYY`, spanned by "
            "the year-tracked inputs whose data year is known, when that set has more than one member. Surface "
            "preparation and preflight refuse a mixed set unless this list equals the set, and refuse a list "
            "that equals a different set."
        ),
    )

    @model_validator(mode="after")
    def _unique_names(self) -> SurfacePreparation:
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise ValueError("Surface source names must be unique")
        return self

    def input_layers(self) -> list[tuple[str, InputReference]]:
        """Every configured input layer as ``(label, reference)``: each source by its name, then ``footprints``.

        The one enumeration the licensing subsection of the metadata report and the bundle's unset-license findings
        both read, so the two cannot disagree about which layers a surface stanza holds.
        """
        layers: list[tuple[str, InputReference]] = [(source.name, source) for source in self.sources]
        if self.footprints is not None:
            layers.append(("footprints", self.footprints))
        return layers


class _FootprintTreatmentBase(SurfaceModel):
    """The analysis's threshold: a target cell is covered at or above this area fraction."""

    area_fraction_threshold: float = Field(gt=0, le=1)


class RaiseByHeight(_FootprintTreatmentBase):
    kind: Literal["raise_by_height"]
    height_m: float


class RaiseToElevation(_FootprintTreatmentBase):
    kind: Literal["raise_to_elevation"]
    elevation_m: float


class RemoveFootprints(_FootprintTreatmentBase):
    kind: Literal["remove"]


FootprintTreatment = Annotated[
    RaiseByHeight | RaiseToElevation | RemoveFootprints,
    Field(discriminator="kind"),
]
