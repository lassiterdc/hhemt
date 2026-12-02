Model inputs for **{{ snakemake.config['analysis_id'] }}**.

The **TRITON DEM** panel shows the processed elevation raster with its color range confined to the modeled area; wall and outside-watershed fill cells take the configured over-color. Under ``surface_preparation.outside_watershed.treatment: bathtub`` the wall elevation is the stanza's ``wall_elevation``; without it the map reads ``dem_outside_watershed_height``. The **Manning's n** panel shows the processed roughness raster on the DEM's grid. Maps are drawn in the CRS set by ``system_config.crs.horizontal_epsg``.

The SWMM hydrology and hydraulics panels are included when any listed adapter accepts a SWMM network.

**Sources:**

{{ snakemake.params.source_paths_rst }}
