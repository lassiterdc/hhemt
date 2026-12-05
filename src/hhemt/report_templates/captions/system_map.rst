Model inputs for **{{ snakemake.config['analysis_id'] }}**.

The **TRITON DEM** panel shows the processed elevation raster, with the color range confined to the modeled area. Wall cells and outside-watershed fill cells take the configured over-color. Under ``surface_preparation.outside_watershed.treatment: bathtub`` the wall elevation is the ``wall_elevation`` of the stanza. Without a ``wall_elevation`` the map reads ``dem_outside_watershed_height``. The **Manning's n** panel, drawn when an enabled TRITON model reads a roughness raster, shows the processed roughness raster on the grid of the DEM. Maps are drawn in the CRS set by ``system_config.crs.horizontal_epsg``.

The SWMM hydrology and hydraulics panels are included when any listed adapter accepts a SWMM network.

**Sources:**

{{ snakemake.params.source_paths_rst }}
