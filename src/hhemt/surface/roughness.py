"""Map land cover to roughness before native alignment and target aggregation.

Lookup values are overridden by configured class values. Every unmasked class
must have a mapping; unmapped classes never become numeric nodata or silently
inherit the value of another class. Constant-Manning systems need no raster.

A target cell with no land-cover support (no land cover under it, or only masked
land cover) is resolved by the stanza's ``roughness_unsupported`` policy: refuse,
naming the cell count, or fill with the stated positive constant. The field is
required whenever a land cover raster is configured and has no default, so no
non-numeric or sentinel value ever reaches a solver file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from hhemt.exceptions import ConfigurationError
from hhemt.surface.aggregate import average_to_grid

if TYPE_CHECKING:
    import xarray as xr

    from hhemt.surface.locator import SurfaceProducts
    from hhemt.surface.merge import MergedSurface


def build(cfg_system: Any, merged: MergedSurface, products: SurfaceProducts) -> xr.DataArray | None:
    """Return target-grid n values, or None when constant Manning's is selected."""
    if cfg_system.toggle_use_constant_mannings:
        return None
    policy = cfg_system.surface_preparation.roughness_unsupported
    if policy is None:
        raise ConfigurationError(
            field="surface_preparation.roughness_unsupported",
            message=(
                "A land cover raster is configured, so surface_preparation.roughness_unsupported is required: "
                "state {method: refuse} or {method: constant, value: <positive n>} for target cells with no "
                "land-cover support."
            ),
        )
    import pandas as pd
    import rioxarray

    class_column = cfg_system.landuse_lookup_class_id_colname
    n_column = cfg_system.landuse_lookup_mannings_colname
    table = pd.read_csv(cfg_system.landuse_lookup_file)
    mapping = table.set_index(class_column)[n_column].to_dict()
    overrides = getattr(cfg_system, "landuse_class_mannings_overrides", None) or {}
    mapping.update({pd.to_numeric(key): value for key, value in overrides.items()})
    import xarray as xr

    opened = rioxarray.open_rasterio(cfg_system.landuse_raster, masked=True)
    assert isinstance(opened, xr.DataArray)  # a single-file raster opens as one array
    with opened as source:
        landuse = source.squeeze("band", drop=True).load()
    values = landuse.values
    classes = np.unique(values[~np.isnan(values)])
    missing = [value.item() for value in classes if value not in mapping or pd.isna(mapping[value])]
    if missing:
        raise ConfigurationError(field="landuse_lookup_file", message=f"Unmapped land cover classes: {missing}")
    roughness = np.full(values.shape, np.nan, dtype=merged.dtype)
    for value in classes:
        roughness[values == value] = mapping[value]
    mapped = landuse.copy(data=roughness).rio.write_nodata(np.nan)
    native = average_to_grid(mapped, (merged.crs, merged.transform, merged.shape))
    paths = [file.path for source in merged.sources for file in source.files]
    roughness = average_to_grid(native, products.prepared_grid(paths))
    unsupported = int(np.isnan(roughness.values).sum())
    if not unsupported:
        return roughness
    if policy.method == "refuse":
        raise ConfigurationError(
            field="surface_preparation.roughness_unsupported",
            message=(
                f"{unsupported} target cell(s) have no land-cover support and roughness_unsupported is "
                "{method: refuse}. Set {method: constant, value: <positive n>} to give them a roughness."
            ),
        )
    return roughness.fillna(policy.value)
