"""Map land cover to roughness before native alignment and target aggregation.

Lookup values are overridden by configured class values. Every unmasked class
must have a mapping; unmapped classes never become numeric nodata or silently
inherit the value of another class. Constant-Manning systems need no raster.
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
    import pandas as pd
    import rioxarray

    class_column = cfg_system.landuse_lookup_class_id_colname
    n_column = cfg_system.landuse_lookup_mannings_colname
    table = pd.read_csv(cfg_system.landuse_lookup_file)
    mapping = table.set_index(class_column)[n_column].to_dict()
    overrides = getattr(cfg_system, "landuse_class_mannings_overrides", None) or {}
    mapping.update({pd.to_numeric(key): value for key, value in overrides.items()})
    with rioxarray.open_rasterio(cfg_system.landuse_raster, masked=True) as source:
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
    return average_to_grid(native, products.prepared_grid(paths))
