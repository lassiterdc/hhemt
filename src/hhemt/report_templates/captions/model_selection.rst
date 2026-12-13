Model-selection procedure. Run matrix, benchmarking, hydraulic comparison, and selection.

The page states the requested comparison member and adapter and the resolved class head. Shared runs are charged once. The report marks quantities outside an adapter's declared outputs as absent and excludes them from the accuracy ranking. When raster grids differ, comparisons evaluate on the finer grid using the guarded DEM-resolution kernel. A missing or mismatched surface grid identifier blocks the hydraulic comparison and selection pages. A surface group with no identifier needs the affected analysis re-consolidated, even when the grid of that group is no longer known. A stamped group is checked against the configured grid. Modeled differences are not observational accuracy. Diamonds mark configurations not dominated in both cost and error within one comparable quantity.

Runs with different runoff sources differ in their hydrology. The page labels such a comparison a hydrology difference.

Link comparisons use the maximum flow-to-full-flow ratio and the maximum depth-to-full-depth ratio. A link quantity the solver omits is marked absent.

**Sources:**

{{ snakemake.params.source_paths_rst }}
