"""Apply the explicit watershed treatment after target-grid aggregation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hhemt.exceptions import ConfigurationError

if TYPE_CHECKING:
    import xarray as xr


def apply(array: xr.DataArray, cfg_system: Any, stanza: Any = None) -> xr.DataArray:
    """Burn bathtub walls by target-cell centres; open returns the array unchanged."""
    policy = (stanza if stanza is not None else cfg_system.surface_preparation).outside_watershed
    if policy.treatment == "open":
        return array
    import geopandas as gpd
    from rasterio.features import geometry_mask

    watershed = gpd.read_file(cfg_system.watershed_gis_polygon)
    if watershed.empty or watershed.crs is None:
        raise ConfigurationError(
            field="watershed_gis_polygon", message="A bathtub watershed requires non-empty polygons with a declared CRS"
        )
    watershed = watershed.to_crs(array.rio.crs)
    inside = geometry_mask(
        watershed.geometry,
        out_shape=array.shape,
        transform=array.rio.transform(),
        all_touched=False,
        invert=True,
    )
    return array.where(inside, policy.wall_elevation)


def outside_watershed_sentinel(cfg_system) -> float | None:
    """The elevation that marks cells outside the watershed in the prepared terrain, or None when none does.

    Under ``surface_preparation.outside_watershed.treatment: bathtub`` the toolkit burned the wall itself, so
    the stanza's ``wall_elevation`` is the value. Otherwise ``dem_outside_watershed_height`` is a declaration
    about a pre-burned source DEM. Tolerates a stand-in config that states neither.
    """
    stanza = getattr(cfg_system, "surface_preparation", None)
    if stanza is not None and stanza.outside_watershed.treatment == "bathtub":
        return stanza.outside_watershed.wall_elevation
    return getattr(cfg_system, "dem_outside_watershed_height", None)
