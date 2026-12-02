Peak flood depth, water surface elevation and event hydrology for member **{{ snakemake.wildcards.member_id }}**, event **{{ snakemake.wildcards.event_id }}**.

**Peak flood depth** is the per-cell running maximum of depth in TRITON, the MH of the solver, updated at every solver step. The value can sit above the largest depth printed at any output timestep, because a peak can fall between prints. In coupled runs at solver commits before b3820a44, the value can sit below the printed depth at a manhole cell. **Water surface elevation** is that depth added to the underlying DEM. The colorbar range is computed once across every event, so the scale is comparable between events. Cells that the DEM marks as building or wall are left out of that range. Under a ``bathtub`` outside-watershed treatment the wall is the ``wall_elevation`` of the stanza, and otherwise the wall is ``dem_outside_watershed_height``. Colormaps, the depth colorbar floor, and the quantile clips are configured in ``cfg_analysis.yaml`` under ``report.per_sim.map``. A ``depth_clip_quantile_lower`` there raises the depth colorbar floor to that quantile of the wetted depths across every event. A quantile at or above the colorbar maximum leaves the floor unchanged. The floor never drops below the configured floor.

Both map panels are clipped to the watershed polygon supplied as ``system_config.watershed_gis_polygon``, so every cell shown lies inside the polygon and cells outside the polygon are excluded from both the display and the colorbar range. The polygon boundary is drawn on each map and labeled **watershed polygon** in the legend.

Surface-map availability and consolidated summary groups follow each listed adapter's declared peak-depth capability.

**Flood Drivers** carries the event hydrology: the rainfall time series in the upper sub-panel and the boundary-condition water level in the lower one.

**Sources:**

{{ snakemake.params.source_paths_rst }}
