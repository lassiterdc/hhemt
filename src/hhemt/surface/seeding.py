"""Open-water seeding: each event's initial water-surface elevation raster (DR-7, comp-open-water-seeding).

Each polygon of the analysis's ``initial_condition`` layer names, in ``outfall_attribute``, a SWMM outfall. That name
matches (after SWMM's ASCII fold) the one ``water_level`` boundary record listing it, and the polygon takes that
record's first time step, in meters on the system vertical datum. The raster is written on the prepared DEM grid, with
no data outside every polygon. It is a water-surface elevation and not a depth: each reading adapter subtracts the DEM
it reads and clips at zero (DR-4, DR-5), so a coupled adapter on a storage-filled DEM and an uncoupled one on the bare
DEM get different depths from the same file.

The BC series is read for its first level only; it enters no data-year comparison.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hhemt.surface.locator import SurfaceProducts

#: The value a cell outside every polygon holds in the seeded GeoTIFF.
SEEDED_NODATA = -9999.0


def seeded_stanza(cfg_analysis: Any):
    """The analysis's ``SeedFromOpenWater`` stanza, or ``None`` when it seeds nothing."""
    stanza = getattr(cfg_analysis, "initial_condition", None)
    return stanza if stanza is not None and stanza.source == "seed_from_open_water" else None


def _read_polygons(stanza: Any, horizontal_epsg: int):
    """The polygon layer reprojected to the system CRS, and the problems that stop it being used."""
    import geopandas as gpd

    path = Path(stanza.polygons)
    field = "analysis.initial_condition.polygons"
    if not path.is_file():
        return None, [f"{field}: the layer {path} does not exist"]
    try:
        frame = gpd.read_file(path)
    except Exception as exc:  # noqa: BLE001 - any reader failure is the layer being unreadable
        return None, [f"{field}: the layer {path} cannot be read: {exc}"]
    if len(frame) == 0:
        return None, [f"{field}: the layer {path} has no polygon"]
    if frame.crs is None:
        return None, [f"{field}: the layer {path} has no CRS, so its polygons cannot be placed on the DEM"]
    if stanza.outfall_attribute not in frame.columns:
        columns = [c for c in frame.columns if c != "geometry"]
        return None, [
            f"analysis.initial_condition.outfall_attribute: {stanza.outfall_attribute!r} is not a column of the "
            f"layer; its columns are {columns}"
        ]
    return frame.to_crs(epsg=int(horizontal_epsg)), []


def _link_polygons(frame, stanza: Any, records: Sequence[Any]):
    """Each polygon's matching ``water_level`` record, and every problem found over all polygons.

    A name that matches no record, a name listed by more than one record and a polygon that overlaps another are
    all collected, so one preflight reports every offender.
    """
    from hhemt.swmm_runnable import _fold

    by_name: dict[str, list[Any]] = {}
    for record in records:
        if record.kind == "water_level":
            for name in record.outfalls:
                by_name.setdefault(_fold(name), []).append(record)
    problems: list[str] = []
    linked: list[tuple[Any, Any]] = []
    unknown: list[str] = []
    ambiguous: dict[str, list[int]] = {}
    not_polygon: list[int] = []
    for position, (_, row) in enumerate(frame.iterrows()):
        geometry = row.geometry
        if geometry is None or geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty:
            not_polygon.append(position)
            continue
        raw = row[stanza.outfall_attribute]
        name = "" if raw is None or raw != raw else str(raw).strip()
        matches = by_name.get(_fold(name), []) if name else []
        distinct = sorted({record.index for record in matches})
        if not distinct:
            unknown.append(f"polygon {position} names {name!r}")
        elif len(distinct) > 1:
            ambiguous[name] = distinct
        else:
            linked.append((geometry, matches[0]))
    if not_polygon:
        problems.append(f"analysis.initial_condition.polygons: record(s) {not_polygon} are not a polygon")
    if unknown:
        problems.append(
            "analysis.initial_condition.outfall_attribute: no water_level boundary record lists the outfall of "
            + "; ".join(unknown)
        )
    for name, indices in ambiguous.items():
        problems.append(
            f"analysis.initial_condition.outfall_attribute: the outfall {name!r} is listed by water_level records "
            f"{indices}, so its level is ambiguous"
        )
    overlapping = [
        f"polygons {i} and {j}"
        for i, (a, _) in enumerate(linked)
        for j, (b, _) in enumerate(linked)
        if i < j and a.intersection(b).area > 0
    ]
    if overlapping:
        problems.append(f"analysis.initial_condition.polygons: {', '.join(overlapping)} overlap")
    return linked, problems


def seeding_problems(cfg_system: Any, cfg_analysis: Any) -> list[str]:
    """Every reason the analysis's open-water seeding cannot run, for the preflight (DR-7).

    Empty when the analysis does not seed. A boundary layer that cannot be read is the boundary preflight's own
    refusal, so a name is not judged against records that could not be built.
    """
    from hhemt.water_level_boundary import boundary_records_for

    stanza = seeded_stanza(cfg_analysis)
    if stanza is None:
        return []
    frame, problems = _read_polygons(stanza, cfg_system.crs.horizontal_epsg)
    if frame is None:
        return problems
    records, record_problems = boundary_records_for(cfg_analysis, cfg_system)
    if record_problems:
        return []
    return _link_polygons(frame, stanza, records)[1]


def initial_water_surface_for(scenario: Any) -> Path:
    """Where this scenario's seeded raster is written."""
    return SurfaceProducts.initial_water_surface(scenario.scen_paths.sim_folder)


def build_seeded_raster(dem_path: Path, shapes: Sequence[tuple[Any, float]], target: Path) -> Path:
    """Write ``target`` on the grid of ``dem_path``: each shape's level inside it, no data outside every shape."""
    import numpy as np
    import rasterio
    from rasterio.features import rasterize

    with rasterio.open(dem_path) as dem:
        profile = {"crs": dem.crs, "transform": dem.transform, "height": dem.height, "width": dem.width}
    values = rasterize(
        shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=SEEDED_NODATA,
        dtype="float64",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        target, "w", driver="GTiff", count=1, dtype="float64", nodata=SEEDED_NODATA, **profile
    ) as raster:
        raster.write(np.asarray(values, dtype="float64"), 1)
    return target


def write_initial_water_surface(scenario: Any) -> Path | None:
    """Write the scenario's ``initial_water_surface.tif`` and return its path; ``None`` when the analysis seeds nothing.

    Inside each polygon the raster holds ``boundary_level_series(scenario, record).meters[0]`` of the polygon's
    record, so two events with different first levels give two different rasters. The file is rewritten on every call
    because the event window it reads from is the scenario's.
    """
    from hhemt.exceptions import ConfigurationError
    from hhemt.water_level_boundary import boundary_level_series, boundary_records_for

    cfg_system = scenario._system.cfg_system
    cfg_analysis = scenario._analysis.cfg_analysis
    stanza = seeded_stanza(cfg_analysis)
    if stanza is None:
        return None
    frame, problems = _read_polygons(stanza, cfg_system.crs.horizontal_epsg)
    linked: list[tuple[Any, Any]] = []
    if frame is not None:
        records, record_problems = boundary_records_for(cfg_analysis, cfg_system)
        problems = [p.message for p in record_problems]
        if not problems:
            linked, problems = _link_polygons(frame, stanza, records)
    if problems:
        raise ConfigurationError(
            field="analysis.initial_condition",
            message="\n  ".join(problems),
            fix_hint="Name, for each polygon, an outfall that one water_level boundary record lists, and keep the "
            "polygons apart",
        )
    first_levels: dict[int, float] = {}
    for _, record in linked:
        if record.index not in first_levels:
            first_levels[record.index] = float(boundary_level_series(scenario, record).meters[0])
    shapes = [(geometry, first_levels[record.index]) for geometry, record in linked]
    products = SurfaceProducts.for_system(cfg_system)
    return build_seeded_raster(products.dem, shapes, initial_water_surface_for(scenario))
