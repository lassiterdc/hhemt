"""Coverage/license/project gates and checksum publication for source downloads.

``fetch`` runs in the submitting process, not in a setup rule. A manifest is the
completion marker, published last; setup consumers must verify its file digests.
Downloads are staged privately, streamed through ``{name}.part`` and moved into place,
so incomplete bytes never appear at a published file's name.

Bathymetry NetCDF headers are read with xarray rather than requiring optional
GDAL netCDF/HDF5 drivers. Explicit CF grid mappings take precedence. With no
mapping, CF latitude/longitude axes in degrees identify the default geographic
CRS; plain coordinate names alone are not a CRS declaration.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from shapely import wkt
from shapely.geometry import box

from hhemt.retrieval.base import BBox, SourceDescriptor, select_project_records, select_variant

if TYPE_CHECKING:
    from pyproj import CRS


def _netcdf_crs(path: Path) -> CRS | None:
    """Read CF header metadata only, without loading or rewriting raster data."""
    import xarray as xr
    from pyproj import CRS

    with xr.open_dataset(path, decode_cf=False) as dataset:
        declarations = []
        for variable in dataset.data_vars.values():
            mapping = variable.attrs.get("grid_mapping")
            if mapping:
                # CF also permits "crs: x y" for an expanded grid mapping.
                names = [part.rstrip(":") for part in mapping.split() if part.endswith(":")]
                if not names:
                    names = [mapping]
                for name in names:
                    if name not in dataset.variables:
                        raise ValueError(f"CF grid mapping {name!r} is missing")
                    declarations.append(CRS.from_cf(dataset[name].attrs))
        for key in ("spatial_ref", "crs_wkt"):
            if dataset.attrs.get(key):
                declarations.append(CRS.from_user_input(dataset.attrs[key]))
        if declarations:
            crs = declarations[0]
            if any(not crs.equals(other, ignore_axis_order=True) for other in declarations[1:]):
                raise ValueError("NetCDF declares conflicting coordinate reference systems")
            return crs

        axes = {
            standard: [
                coordinate
                for coordinate in dataset.coords.values()
                if coordinate.attrs.get("standard_name") == standard and coordinate.attrs.get("units") == units
            ]
            for standard, units in (("latitude", "degrees_north"), ("longitude", "degrees_east"))
        }
        for latitude in axes["latitude"]:
            for longitude in axes["longitude"]:
                dimensions = set(latitude.dims) | set(longitude.dims)
                if dimensions and any(dimensions <= set(variable.dims) for variable in dataset.data_vars.values()):
                    return CRS.from_epsg(4326)
    return None


def _header_epsg(path: Path, layer: str) -> int:
    """Read the publisher's CRS, refusing unreadable or unidentifiable files."""
    try:
        if layer == "footprints":
            import pyogrio
            from pyproj import CRS

            declared = pyogrio.read_info(path)["crs"]
            crs = CRS.from_user_input(declared) if declared else None
        elif layer == "bathymetry" and path.suffix.lower() in (".nc", ".nc4", ".cdf"):
            crs = _netcdf_crs(path)
        else:
            import rasterio

            with rasterio.open(path) as raster:
                crs = raster.crs
        code = crs.to_epsg() if crs is not None else None
    except Exception as error:
        raise ValueError(f"cannot read native CRS of {path}: {error}") from error
    if code is None:
        raise ValueError(f"file {path} has no CRS with a single EPSG code")
    return int(code)


def fetch(
    descriptor: SourceDescriptor,
    bbox: BBox,
    cache_dir: Path,
    options: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Fetch a contained EPSG:4326 box and return the published cache paths.

    ``options.tile_records``, when supplied for 3DEP, contains normalized records
    with a ``project`` key. Source-side discovery uses ``select_project_records``
    on the same normalized records before downloading. A selected project is
    passed unchanged to the descriptor; no cross-project fallback is permitted.
    """
    if not descriptor.license_statements or not descriptor.license_applied.strip():
        raise ValueError(f"source {descriptor.key!r} requires license statements and license_applied")
    for statement in descriptor.license_statements:
        if any(not statement.get(field, "").strip() for field in ("text", "url", "read_date")):
            raise ValueError(f"source {descriptor.key!r} has an incomplete license statement")
    if len({statement["text"] for statement in descriptor.license_statements}) > 1:
        if not descriptor.license_reason or not descriptor.license_reason.strip():
            raise ValueError(f"source {descriptor.key!r} requires license_reason when statements differ")
    if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
        raise ValueError("bbox must contain four finite EPSG:4326 coordinates")
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("bbox must be a non-empty EPSG:4326 extent in west, south, east, north order")
    coverage = wkt.loads(descriptor.coverage)
    if not coverage.is_valid or not coverage.covers(box(*bbox)):
        raise ValueError(f"bbox is outside coverage of source {descriptor.key!r}; no fallback is available")

    options = dict(options or {})
    descriptor = select_variant(descriptor, options)
    if descriptor.key == "us_3dep_1m" and "tile_records" in options:
        options["tile_records"] = select_project_records(options["tile_records"], options)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fetch-", suffix=".part", dir=cache_dir) as temporary:
        stage = Path(temporary).resolve()
        downloaded = descriptor.fetch(tuple(bbox), stage, options)
        if not downloaded:
            raise ValueError(f"source {descriptor.key!r} returned no files")
        files: list[tuple[Path, Path, int]] = []
        names: set[str] = set()
        for path in downloaded:
            path = Path(path).resolve()
            if not path.is_relative_to(stage) or not path.is_file():
                raise ValueError(f"source {descriptor.key!r} returned a file outside its staging directory: {path}")
            relative = path.relative_to(stage)
            name = relative.as_posix()
            if name in names or relative.name.endswith(".part") or name == "manifest.json":
                raise ValueError(f"source {descriptor.key!r} returned a duplicate or reserved filename: {name}")
            names.add(name)
            code = _header_epsg(path, descriptor.layer)
            if descriptor.horizontal_epsg != "per_file" and code != descriptor.horizontal_epsg:
                raise ValueError(f"file {path} declares EPSG:{code}, expected EPSG:{descriptor.horizontal_epsg}")
            files.append((path, relative, code))

        manifest_path = cache_dir / "manifest.json"
        # System-level retrieval cache, outside analysis DU scopes.
        manifest_path.unlink(missing_ok=True)  # EXEMPT-DU: system-dir
        entries: dict[str, dict[str, Any]] = {}
        published: list[Path] = []
        for path, relative, code in files:
            destination = cache_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(destination.name + ".part")
            digest = hashlib.sha256()
            with path.open("rb") as source, partial.open("wb") as target:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    digest.update(chunk)
                    target.write(chunk)
            partial.replace(destination)
            entries[relative.as_posix()] = {
                "sha256": digest.hexdigest(),
                "horizontal_epsg": code,
                "horizontal_epsg_origin": "read",
            }
            published.append(destination)
        manifest = {
            "descriptor_key": descriptor.key,
            "bbox_4326": list(bbox),
            "license_statements": descriptor.license_statements,
            "license_applied": descriptor.license_applied,
            "license_reason": descriptor.license_reason,
            "horizontal_epsg": descriptor.horizontal_epsg,
            "vertical_epsg": descriptor.vertical_epsg,
            "data_year": descriptor.data_year,
            "variant": options.get("variant"),
            "files": entries,
        }
        partial_manifest = cache_dir / "manifest.json.part"
        partial_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        partial_manifest.replace(manifest_path)
    return published
