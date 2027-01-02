import math
import warnings
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hhemt.config.base import cfgBaseModel, field_meta, when
from hhemt.surface.config import SurfacePreparation


class CRSConfig(cfgBaseModel):
    """Composite horizontal + vertical CRS for the modeled system.

    The horizontal CRS controls map-axis units (Easting/Northing) and
    spatial reprojection. The vertical CRS controls elevation/WSE/depth
    colorbar labels and provides a datum reference for CF-1.13
    `vertical_datum` stamping on consolidated outputs.

    `vertical_epsg` is required (EPSG:5703, NAVD88 height in m, is the dominant North
    American datum). The datum-aware `units.dem_elev_label`/`wse_label`/`depth_label`
    functions consume this field to render colorbar suffixes like `"(m, NAVD88)"`.
    Use EPSG:6360 (NAVD88 ftUS) or EPSG:8228 (NAVD88 ft) when the DEM is in
    non-metric vertical units.
    """

    horizontal_epsg: int = Field(
        ...,
        description=(
            "EPSG code for the horizontal CRS of the DEM. Must be a "
            "projected or geographic CRS. Validated against the DEM "
            "raster's .rio.crs at system processing time."
        ),
    )
    vertical_epsg: int = Field(
        ...,
        description=(
            "EPSG code for the vertical CRS or datum of the system's elevations, for example 5703 for NAVD88 "
            "height in m. The sources' vertical references are reconciled to this code. The code drives "
            "elevation, WSE, and depth colorbar labels in renderers and CF-1.13 vertical_datum stamping on "
            "consolidated outputs."
        ),
    )

    @model_validator(mode="after")
    def validate_crs_types(self):
        import pyproj

        horiz = pyproj.CRS.from_epsg(self.horizontal_epsg)
        if not (horiz.is_projected or horiz.is_geographic):
            raise ValueError(
                f"horizontal_epsg {self.horizontal_epsg} is neither projected nor geographic; check the EPSG code."
            )
        vert = pyproj.CRS.from_epsg(self.vertical_epsg)
        if not vert.is_vertical:
            raise ValueError(
                f"vertical_epsg {self.vertical_epsg} is not a vertical CRS; "
                f"use EPSG:5703 (NAVD88 m), 6360 (NAVD88 ftUS), or 8228 "
                f"(NAVD88 ft)."
            )
        return self


class SolverImageEntry(BaseModel):
    """One launch stage's user-supplied solver: an image by digest, or an installed engine by directory (DR-4).

    The image form carries only the SHA-256, so no image-path field exists beside the retired
    ``container.sif_path``. The engine form carries all 3 fields, because the digest is what makes the engine
    executable a reviewed one.
    """

    model_config = ConfigDict(extra="forbid")

    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Lowercase hex SHA-256 of the image file, or of the engine executable.",
    )
    engine_dir: Path | None = Field(
        None,
        description=(
            "Directory of an engine installed outside the toolkit. Set together with `executable`, or not at all."
        ),
    )
    executable: str | None = Field(
        None, description="Name of the engine executable under `engine_dir`. Set together with `engine_dir`."
    )

    @model_validator(mode="after")
    def _engine_fields_travel_together(self) -> "SolverImageEntry":
        if (self.engine_dir is None) != (self.executable is None):
            raise ValueError("engine_dir and executable are set together or not at all")
        return self


class HecrasMeshFile(BaseModel):
    """One breakline or refinement-region GIS file of a variable mesh, with its own cell size."""

    model_config = ConfigDict(extra="forbid")

    path: Path = Field(description="GIS file of the breaklines, or of the refinement-region polygons.")
    cell_size_m: float = Field(gt=0, description="Nominal cell size in meters for the features of this file.")


class HecrasMesh(BaseModel):
    """The HEC-RAS mesh stanza (DR-3): a mode, and for ``variable`` the inputs of hhemt's cell placement (DR-7)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["grid_matched", "variable"] = Field(
        description=(
            "`grid_matched` puts one cell on each DEM cell. `variable` has hhemt place the cell centres and hand "
            "HEC-RAS the points. The centres form a lattice at `nominal_cell_size_m`, refined per "
            "`refinement_regions`, with rows of points along `breaklines`."
        )
    )
    nominal_cell_size_m: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Spacing in meters of the lattice of cell centres outside every refinement region. Required when "
            "`mode` is `variable`."
        ),
    )
    breaklines: list[HecrasMeshFile] = Field(
        default_factory=list,
        description=(
            "Breakline files of the variable mesh. Points are placed along each line at the `cell_size_m` of the line."
        ),
    )
    refinement_regions: list[HecrasMeshFile] = Field(
        default_factory=list,
        description=(
            "Refinement-region polygon files of the variable mesh. The lattice inside each polygon has the "
            "`cell_size_m` spacing of the polygon's file, and the finest region wins where polygons overlap."
        ),
    )

    @model_validator(mode="after")
    def _mode_fixes_the_inputs(self) -> "HecrasMesh":
        """The variable mode needs a nominal size; the grid-matched mode takes none of the variable inputs."""
        if self.mode == "variable" and self.nominal_cell_size_m is None:
            raise ValueError("hecras_mesh.nominal_cell_size_m is required when mode is 'variable'")
        variable_inputs = self.nominal_cell_size_m is not None or self.breaklines or self.refinement_regions
        if self.mode == "grid_matched" and variable_inputs:
            raise ValueError(
                "hecras_mesh.nominal_cell_size_m, breaklines and refinement_regions apply only to mode 'variable'; "
                "grid_matched puts one cell on each DEM cell"
            )
        return self


class system_config(cfgBaseModel):
    """Pydantic model for TRITON-SWMM system configuration.

    Per-member variation via prefixed sensitivity-CSV columns
    ----------------------------------------------------------------
    When used with hhemt's sensitivity-analysis workflow,
    every field of this SystemConfig may be varied per member via
    sensitivity-CSV/XLSX columns of the form ``system.{field}``. The
    column is mutually exclusive with the ``system_config_yaml`` full-file
    column on a per-row basis. Overlay cells are synthesized into a
    per-``UniqueSystemTarget`` config via Pydantic ``model_validate``
    (re-fires field-level and cross-field validators), then materialized
    to ``{analysis_dir}/_generated/target_{target_id}.yaml`` so runner
    scripts can consume the resolved config via their existing
    ``--system-config`` argument. See the
    ``synthesized per target system yamls under generated`` stipulation
    for the derived-artifact invariant. Coordinated multi-field changes
    (e.g., Manning's-mode toggle + lookup file + colname coupling) should
    still use the ``system_config_yaml`` escape hatch; bare-column
    overlays cannot atomically express multi-field dependencies that
    Pydantic cross-field validators expect.
    """

    solver_license_acceptance: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Solver terms explicitly accepted, keyed by adapter key with the reviewed terms_version as value. "
            "Only programs whose declaration requires acceptance consult this record. "
            "The record is not legal advice."
        ),
    )

    # FILEPATHS
    system_directory: Path = Field(
        ...,
        description="Path where TRITON-SWMM system outputs will be stored.",
        # A toolkit-owned OUTPUT: from_case_study mkdirs it AFTER the pre-download
        # validation, and for the shipped Norfolk case it is ${PACKAGE_DIR}/system,
        # ignored by .gitignore:243 and absent on a fresh clone. Exempt from the
        # load-time existence check for the same reason the two software dirs are.
        json_schema_extra={"toolkit_owned_output": True},
    )
    watershed_gis_polygon: Path = Field(..., description="Watershed or subcatchment gis used for plotting.")
    surface_preparation: SurfacePreparation = Field(
        ...,
        description=(
            "Sets how the terrain of the solvers is prepared. `sources` lists the inputs in precedence order. "
            "Each source is a local `path` or a retrieval `descriptor`, and each carries a horizontal and a "
            "vertical EPSG. `missing_values` sets a method for each of 3 causes. The causes are "
            "`inside_source`, `between_sources`, and `outside_sources`. `outside_watershed` is `bathtub` "
            "with a `wall_elevation`, or `open`. "
            "`footprints` is optional. The sources are merged on the finest source's native grid and "
            "aggregated once onto the target grid."
        ),
    )
    landuse_class_mannings_overrides: dict[int, float] | None = Field(
        None,
        description="Manning's n for individual land cover classes, keyed by class id. An override wins over "
        "the lookup table and supplies a class the table lacks. A class present in the land cover raster "
        "and absent from both is refused.",
        json_schema_extra=field_meta(applies_when=[when("toggle_use_constant_mannings", False)]),
    )
    landuse_raster_data_year: str | None = Field(
        None,
        description="Data year of the land cover raster, an ISO 8601 interval or the literal `unknown`. "
        "Recorded in the surface provenance.",
        json_schema_extra=field_meta(applies_when=[when("toggle_use_constant_mannings", False)]),
    )
    landuse_lookup_data_year: str | None = Field(
        None,
        description="Data year of the land cover lookup table, an ISO 8601 interval or the literal "
        "`unknown`. Recorded in the surface provenance.",
        json_schema_extra=field_meta(applies_when=[when("toggle_use_constant_mannings", False)]),
    )
    observation_points: Path | None = Field(
        None,
        description="CSV of points where TRITON records depth and unit discharge through time. The header is "
        "`id,x,y`. Each row holds a unique string `id` and the point's `x` and `y` in the system's horizontal "
        "CRS, the same coordinates as the DEM. Every point must lie inside the processed DEM and on a cell that "
        "TRITON computes on, so not on the outside-watershed or building fill height. A point that fails is "
        "refused by the `id` of that point. The row order identifies the points in the results. Unset, TRITON "
        "records no observation series. The series are consolidated into the analysis zarr and into no separate "
        "store.",
    )
    landuse_lookup_file: Path | None = Field(
        None,
        description="CSV file containing lookup table relating landuse categories to manning's roughness coefficients",
        json_schema_extra=field_meta(required_when=[when("toggle_use_constant_mannings", False)]),
    )
    SWMM_model: Path = Field(
        ...,
        description="A plain runnable SWMM 5.2 model, a .inp file, in CMS flow units, with no placeholders. The "
        "toolkit derives the coupled hydraulics model, the hydrology model, and the standalone SWMM model from "
        "the file. For each event the toolkit rewrites the simulation window and the rain gauges. The toolkit "
        "also rewrites the rain time series and the water-level time series.",
    )
    swmm_outfalls_to_couple: list[str] = Field(
        default_factory=list,
        description="Names of [OUTFALLS] rows of SWMM_model to convert into junctions that exchange water with the "
        "TRITON surface, for free, normal, or fixed outfalls that no external-boundary water-level record names. "
        "An outfall a water-level record names is converted by that record and must not be listed here.",
    )
    swmm_coupling_mode: Literal["all_junctions", "list", "legacy"] = Field(
        "all_junctions",
        description=(
            "The SWMM nodes where the coupled TRITON-SWMM model may exchange water. The toolkit always "
            "gives TRITON an explicit list that the toolkit writes for each scenario, and this setting "
            "chooses the candidates that the list is selected from. The default, all_junctions, couples "
            "every junction that has a [COORDINATES] row. The list choice takes the nodes named in "
            "swmm_coupling_nodes_file. The third choice selects every node that carries a FLOW [INFLOWS] "
            "line. Applies only to a coupled system, one whose analysis lists the `tritonswmm` adapter."
        ),
        json_schema_extra=field_meta(
            options={
                "all_junctions": (
                    "The default. Every [JUNCTIONS] node of the hydraulics role of SWMM_model with a [COORDINATES] row."
                ),
                "list": (
                    "The nodes named in swmm_coupling_nodes_file. Each node must be a junction with a "
                    "[COORDINATES] row."
                ),
                "legacy": (
                    "An explicit opt-in that selects every node of the hydraulics role of SWMM_model that carries an "
                    "[INFLOWS] line with constituent FLOW, read by SWMM's own rule."
                ),
            },
        ),
    )
    swmm_coupling_nodes_file: Path | None = Field(
        None,
        description=(
            "A one-column file of coupling-node names, read when swmm_coupling_mode is 'list'. The file "
            "holds one name per line, with surrounding whitespace stripped, blank lines skipped, lines "
            "starting with `;` skipped, and no header."
        ),
        json_schema_extra=field_meta(
            applies_when=[when("swmm_coupling_mode", "list")],
            required_when=[when("swmm_coupling_mode", "list")],
        ),
    )
    landuse_raster: Path | None = Field(
        None,
        description="Landuse raster used for creating manning's roughness input.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_constant_mannings", False)]),
    )
    SWMM_software_directory: Path | None = Field(
        None,
        json_schema_extra={"toolkit_owned_output": True, "toolkit_clones_into": True},
        description="Folder containing the SWMM model software, created by the clone/build gate at run/setup.",
    )
    # Optional[Path] (not required) ONLY so a portability-scrubbed render bundle's
    # cfg_system.yaml (which nulls this per bundle/_path_policy.py IS_NONE_ACCEPTABLE)
    # loads for bundle-local EDA/render; requiredness is enforced at the
    # TRITONSWMM_system constructor chokepoint, not at load time. Mirrors the
    # SWMM_software_directory sibling above.
    TRITONSWMM_software_directory: Path | None = Field(
        None,
        json_schema_extra={"toolkit_owned_output": True, "toolkit_clones_into": True},
        description="Folder containing the TRITONSWMM model software, created by the clone/build gate at "
        "run/setup. May be null in the synthesized system_config.yaml of a reconstituted "
        "reprex bundle, because the round-trip re-derives the value from the by-reference "
        "software.",
    )
    TRITONSWMM_git_URL: str = Field(
        ...,
        description="Git repository with TRITONSWMM",
    )
    TRITONSWMM_branch_key: str | None = Field(
        None,
        description=(
            "Git ref the TRITONSWMM clone is pinned to. In native mode the value may be a branch, a tag, "
            "or a commit sha. In container mode the value MUST be a full commit sha, because a container "
            "skips the compile and no clone exists to resolve a branch name against. The pin is re-checked "
            "on every run, and a run is refused when an existing clone sits at a different commit. The "
            "check is the only protection against stale numerics, because an existing clone is never "
            "re-checked-out and the cached build of the clone is never invalidated. Leave unset to build "
            "whatever the default branch of the clone resolves to."
        ),
    )
    TRITONSWMM_extra_c_flags: str = Field(
        default="",
        description=(
            "Extra C compiler flags for the coupled TRITON-SWMM build, appended after `-fopenmp` in the "
            "`-DCMAKE_C_FLAGS` argument of each of the 3 compile commands (CPU, CUDA, and the other GPU "
            "backend). The flags reach the SWMM C library that the TRITON-SWMM build compiles. The TRITON-only "
            "compile ignores the field, because the C-flag site of that compile is never used. The default empty "
            "string appends no flag, so the compile script of a system that leaves the field unset is "
            "byte-identical to a script rendered before the field existed. "
            "The value is part of the identity of the coupled compile, so a change of flags rebuilds the solver. "
            "Optimisation flags such as `-O3` can change floating-point results, so compare the output with the "
            "output of a build without the flags before you trust a run that uses them. Applies only to a native "
            "build. Preflight refuses a non-empty value under the container execution environment, where the SIF "
            "supplies the binary and no compile runs, and refuses a non-empty value when the analysis does not list "
            "the `tritonswmm` adapter. The toolkit splices the text into a single-quoted shell argument, so load "
            "refuses a single quote or a line break."
        ),
        json_schema_extra=field_meta(),
    )
    SWMM_git_URL: str = Field(
        "https://github.com/USEPA/Stormwater-Management-Model.git",
        description="Git repository with SWMM",
    )
    SWMM_tag_key: str | None = Field(
        "v5.2.4",
        description="SWMM tag to checkout.",
    )
    # Phase-4 (4c, hpc-system-profile-config): gpu_compilation_backend, gpu_hardware,
    # preferred_slurm_option_for_allocating_gpus, and
    # additional_modules_needed_to_run_TRITON_SWMM_on_hpc were RETIRED off system_config.
    # GPU hardware/backend now live per-partition on PartitionSpec (resolved via
    # config.hpc_system.resolve_gpu_target + constructor-injected into TRITONSWMM_system);
    # the alloc flavor is hpc_system_config.gpu_allocation_flavor; modules are
    # hpc_system_config.additional_modules (joined via resolve_additional_modules).
    # A one-cycle pop-and-warn shim in validate_toggle_dependencies (below) lets
    # un-migrated YAMLs still load. REMOVE the shim after <release>.
    subcatchment_raingage_mapping: Path | None = Field(
        None,
        description="Lookup table relating spatially indexed rainfall time series to SWMM subcatchment IDs.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_swmm_for_hydrology", True)]),
    )
    rain_on_grid_outside_rate_mm_per_hr: float | None = Field(
        None,
        ge=0,
        description=(
            "Rainfall rate, in mm per hour, applied to every DEM cell that lies inside no SWMM subcatchment when "
            "the analysis's `runoff_source` is `rain_on_grid`. The cells form their own rain zone and their own "
            "column of the rate file. The field has no default, because the rate decides how much water falls "
            "outside the watershed. Preflight refuses a `rain_on_grid` analysis that leaves the rate unset."
        ),
        json_schema_extra=field_meta(),
    )
    solver_images: dict[str, dict[str, SolverImageEntry]] = Field(
        default_factory=dict,
        description=(
            "Solver images or solver engines built or installed outside the toolkit, listed by adapter key and "
            "then by launch-stage name. An entry `{sha256}` names a container image by the SHA-256 of the image "
            "alone. The image is found under `container.sif_root` after `hhemt import-image` has filed the image "
            "there. An entry "
            "`{engine_dir, executable, sha256}` names an installed engine whose executable must hash to the "
            "`sha256`. Provision re-hashes each resolved image or executable and refuses a mismatch. The refusal "
            "names the adapter and the stage."
        ),
        json_schema_extra=field_meta(),
    )
    supplementary_inputs: dict[str, dict[str, dict[str, Path]]] = Field(
        default_factory=dict,
        description=(
            "Values an adapter reads that the SWMM description omits, by adapter key, then by the input "
            "name the adapter declares, then by element type. Each path is a CSV keyed by element name with one "
            "column per value type the adapter declares for that element type. For each declared input of an "
            "enabled adapter, preflight refuses a missing entry or file, a missing column, a keyed element with "
            "no row, a row that names no element of the SWMM section, and any blank cell."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_mesh: HecrasMesh | None = Field(
        default=None,
        description=(
            "How the HEC-RAS 2D mesh is made. Unset for a system that lists no HEC-RAS adapter. Preflight "
            "refuses an analysis that lists a HEC-RAS adapter while this field is unset, because the mesh "
            "decides the results and has no default. `mode: grid_matched` puts one HEC-RAS cell on each DEM "
            "cell, the grid TRITON solves on, so a comparison maps cell to cell. `mode: variable` has hhemt "
            "place the cell centres. The centres form a square lattice at `nominal_cell_size_m`, refined to the "
            "`cell_size_m` of each `refinement_regions` file inside the polygons of the file, plus an evenly "
            "spaced row of points along each `breaklines` feature at the `cell_size_m` of the feature. HEC-RAS "
            "receives the points. `breaklines` and `refinement_regions` are each a list of `{path, cell_size_m}` "
            "GIS files."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_mannings: Literal["refuse", "raster_mean", "land_cover_raster"] = Field(
        default="refuse",
        description=(
            "Handling of a Manning's raster by a HEC-RAS adapter. The HEC-RAS geometry text carries one "
            "Manning's n. With the default `refuse`, a system with `toggle_use_constant_mannings: false` is "
            "refused at preflight when an analysis lists a HEC-RAS adapter. `raster_mean` writes the mean of "
            "`surface/<res>m/roughness.tif` over the cells with `dem.tif` below `dem_outside_watershed_height`, "
            "or over every valid cell when that setting is unset, as the one n. The confound is that TRITON "
            "and the coupled models read the raster cell by cell, so under `raster_mean` a comparison against "
            "the models mixes the solver difference with the loss of roughness structure. `land_cover_raster` "
            "keeps that structure. hhemt classes `roughness.tif` into at most 255 Manning's n classes of width "
            "0.005, and each class takes the mean of the cells in the class, so the domain mean is kept and no "
            "cell is off by more than 0.005. The classes become a HEC-RAS land-cover layer, and HEC-RAS reads "
            "every cell's and face's n from the layer. The `raster_mean` value is still written as the geometry's "
            "base n, and only a cell without a valid roughness takes the base n. The field is read only while "
            "toggle_use_constant_mannings is false."
        ),
        json_schema_extra=field_meta(
            applies_when=[when("toggle_use_constant_mannings", False)],
            options={
                "refuse": "The default. A Manning's raster is refused at preflight when a HEC-RAS adapter is listed.",
                "raster_mean": "One n, the mean of the prepared roughness raster over the wet-domain cells.",
                "land_cover_raster": (
                    "The prepared roughness raster, classed in steps of 0.005, as a HEC-RAS land-cover layer."
                ),
            },
        ),
    )
    hecras_pipe_node_min_area_m2: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Minimum base area, in m2, of named SWMM nodes in the `hecras2dpipe` pipe network, by node name. "
            "Empty by default. After the translator lowers the larger end of a conduit whose end nodes' base "
            "areas differ by more than a factor of 1000, the translator raises each named node to the larger of "
            "the node's translated area and the minimum. A name outside the translated network is refused when "
            "the pipe network is translated. The table enters the `hecras2dpipe` shared-build stamp, so a changed "
            "table builds a new shared geometry. Use the table to hold a small junction above the area where the "
            "HEC-RAS pipe solver goes unstable next to a large neighbour."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_pipe_surface_storage_node_area_m2: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Storage nodes whose pond the 2D surface holds, not the `hecras2dpipe` pipe network, by node name, "
            "each with the base area in m2 of the small node that replaces the storage node. Empty by default, and "
            "then each storage node keeps its storage in the pipe network. A named node keeps its invert, depth, top "
            "inlet and conduits. While the map is not empty, `hecras2dpipe` reads the terrain without storage fill, "
            "so preflight refuses a storage fill polygon whose node is not named. A named node must be a "
            "`[STORAGE]` node with a two-way top inlet whose crest is not below the invert and at most 0.05 m above "
            "the lowest ground of the node's connected mesh cell, and the cell must hold ground of the pond. A "
            "non-empty map enters the `hecras2dpipe` shared-build stamp."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_pipe_node_location_override_m: dict[str, list[float]] = Field(
        default_factory=dict,
        description=(
            "Location override, in the system horizontal CRS, of named SWMM nodes in the `hecras2dpipe` pipe "
            "network, by node name as `[x, y]`. Empty by default. The override applies to the HEC-RAS pipe "
            "geometry only. The named node's point is written at `[x, y]`, the node's terrain elevation is sampled "
            "there, and the node's conduits end there. A conduit joined to a moved node takes the length of the "
            "moved path. SWMM and TRITON inputs are unchanged. A name outside the "
            "translated network is refused when the pipe network is translated. The table enters the "
            "`hecras2dpipe` shared-build stamp, so a changed table builds a new shared geometry. Use the table to "
            "reconnect a node whose inlet lies at another surface location."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_pipe_top_inlet_burial_limit_m: float | None = Field(
        default=None,
        description=(
            "Burial limit, in m, of a top inlet in the `hecras2dpipe` pipe network. Unset by default, and then no "
            "node is checked. When set, the shared build refuses every node whose top inlet elevation lies more "
            "than the limit below the prepared DEM's terrain at the node's final, override-applied position. The "
            "refusal names the node, the terrain, and the inlet elevation. Side inlets are not checked. Positive "
            "when set. A set value enters the `hecras2dpipe` shared-build stamp. Use the limit to catch a node "
            "whose point fell on a building or another raised cell, so the node's inlet is buried far below the "
            "surface the inlet should drain."
        ),
        json_schema_extra=field_meta(),
    )
    hecras_pipe_top_inlet_burial_exempt_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Names of SWMM nodes in the `hecras2dpipe` pipe network that the top-inlet burial check skips. Empty "
            "by default. Each name appears once. A non-empty list is refused when "
            "`hecras_pipe_top_inlet_burial_limit_m` is unset, because no burial check runs then. A name outside "
            "the translated network is refused when the shared build writes the pipe network. Each exempted node "
            "is printed with the node's terrain and top inlet elevation, and every other node is still checked. A "
            "non-empty list enters the `hecras2dpipe` shared-build stamp. Use the list for a node whose buried top "
            "inlet is a known, accepted representation, such as an outfall into a pond."
        ),
        json_schema_extra=field_meta(),
    )
    # ATTRIBUTES
    landuse_lookup_class_id_colname: str | None = Field(
        None,
        description="column name in the landuse_lookup_file corresponding to landuse classification.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_constant_mannings", False)]),
    )
    landuse_lookup_mannings_colname: str | None = Field(
        None,
        description="column name in the landuse_lookup_file corresponding to manning's coefficient.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_constant_mannings", False)]),
    )
    subcatchment_raingage_mapping_gage_id_colname: str | None = Field(
        None,
        description="Column name in subcatchment_raingage_mapping_gage corresponding to the rain gage ids.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_swmm_for_hydrology", True)]),
    )
    # CONSTANTS
    dem_outside_watershed_height: float | None = Field(
        None,
        description="Elevation burned into the DEM outside the watershed boundary. Report figures never "
        "test cells against the threshold directly. Cells at or above the smaller of this "
        "value and dem_building_height, less wall_threshold_buffer_m, are painted as walls. "
        "When dem_building_height is unset, this value acts alone. A value below the real "
        "terrain of the raster paints terrain as wall and reports no error. Leave unset when "
        "the DEM carries no such sentinel.",
    )
    dem_building_height: float | None = Field(
        None,
        description="Elevation burned into DEM cells overlapping buildings. Report figures drop cells "
        "whose value equals this number from the DEM colorbar range, and paint cells at or "
        "above the smaller of this value and dem_outside_watershed_height, less "
        "wall_threshold_buffer_m, as walls. When dem_outside_watershed_height is unset, this "
        "value acts alone. A value that mismatches the raster leaves rooftops in the colorbar "
        "and reports no error. Leave unset when the DEM carries no such sentinel.",
    )
    # TOGGLES
    toggle_use_swmm_for_hydrology: bool = Field(
        ...,
        description="Determines whether a hydrology-only SWMM model will be used for rainfall-runoff calculations.",
    )
    toggle_use_constant_mannings: bool = Field(
        ...,
        description="Determines whether or not to use a constant manning's coefficient.",
    )
    # MODEL SELECTION MOVED (ADR-3, ADR-4, layout 35): which models run is the analysis's
    # adapter list (`analysis_config.adapter_keys`), not a system field. The three
    # `toggle_*_model` fields this block used to carry are gone; V0035 moves their values
    # into each analysis's list.
    # PARAMETERS
    target_dem_resolution: float = Field(
        ...,
        description="Target DEM resolution for TRITON-SWMM in the native resolution of the provided DEM.",
    )
    constant_mannings: float | None = Field(
        None,
        description="Constant manning's coefficient to use. Only applies if toggle_use_constant_mannings is set to "
        "True.",
        json_schema_extra=field_meta(required_when=[when("toggle_use_constant_mannings", True)]),
    )
    processed_xllcorner: float | None = Field(
        None,
        description=(
            "Optional lower-left x-coordinate to anchor processed DEM/Manning outputs, in DEM CRS units. "
            "When set, processed rasters are aligned to this origin."
        ),
    )
    processed_yllcorner: float | None = Field(
        None,
        description=(
            "Optional lower-left y-coordinate to anchor processed DEM/Manning outputs, in DEM CRS units. "
            "When set, processed rasters are aligned to this origin."
        ),
    )
    ncols: int | None = Field(
        None,
        description=("Target number of columns in the processed DEM, mannings, and TRITON results"),
    )
    nrows: int | None = Field(
        None,
        description=("Target number of rows in the processed DEM, mannings, and TRITON results"),
    )
    crs: CRSConfig = Field(
        ...,
        description=(
            "Composite horizontal + vertical CRS for the modeled system. Both horizontal_epsg and "
            "vertical_epsg are required. The surface sources' own references are reconciled to them. "
            "See CRSConfig for full semantics."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def validate_toggle_dependencies(cls, values):
        # REMOVE after <release>: Phase-4 hpc-system-profile-config retired the four
        # HPC system_config fields to PartitionSpec / hpc_system_config. Pop-and-warn
        # so un-migrated YAMLs still LOAD (extra="forbid" would else reject them).
        _retired_hpc_keys = (
            "gpu_hardware",
            "gpu_compilation_backend",
            "preferred_slurm_option_for_allocating_gpus",
            "additional_modules_needed_to_run_TRITON_SWMM_on_hpc",
        )
        if isinstance(values, dict):
            for _k in _retired_hpc_keys:
                if _k in values:
                    values.pop(_k)
                    warnings.warn(
                        f"system_config field '{_k}' is retired (moved to the "
                        f"per-HPC-system config / PartitionSpec). It is ignored. "
                        f"Remove it from your system config YAML.",
                        DeprecationWarning,
                        stacklevel=2,
                    )
        _retired_template_keys = {
            "SWMM_hydraulics": "SWMM_model",
            "SWMM_hydrology": "SWMM_model",
            "SWMM_full": "SWMM_model",
            "triton_swmm_configuration_template": "no config field: the toolkit renders the TRITON cfg itself",
        }
        if isinstance(values, dict):
            for _k, _use in _retired_template_keys.items():
                if _k in values:
                    raise ValueError(
                        f"'{_k}' is not a system config field: SWMM and TRITON templates are no longer used. "
                        f"Replacement: {_use}. For the SWMM models set SWMM_model to one plain runnable .inp and "
                        f"list the outfalls to convert in swmm_outfalls_to_couple."
                    )
        errors = []

        # Conditional requiredness for these ten fields is DECLARED on the fields
        # themselves via `field_meta(required_when=...)` and enforced generically by
        # `cfgBaseModel._enforce_required_when`. The hand-written `validate_from_toggle`
        # calls that used to live here were a SECOND enforcement site the Reproduction
        # Guide's Required cell could not see, so all ten rendered as "Optional" while
        # the config refused to load without them. Do not reintroduce them; see the
        # stipulation "config field descriptions options and conditional requiredness
        # are declared once on the field". Path existence is unaffected -- the base
        # `_check_paths_exist` field validator already covers every Path field.

        processed_xllcorner = values.get("processed_xllcorner")
        processed_yllcorner = values.get("processed_yllcorner")
        ncols = values.get("ncols")
        nrows = values.get("nrows")
        processed_fields = [processed_xllcorner, processed_yllcorner, ncols, nrows]
        if any(val is not None for val in processed_fields) and not all(val is not None for val in processed_fields):
            errors.append("processed_xllcorner, processed_yllcorner, ncols, and nrows must be provided together.")

        if errors:
            raise ValueError("; ".join(errors))
        return values

    @field_validator("surface_preparation", mode="after")
    @classmethod
    def _check_surface_inputs_exist(cls, v, info):
        """Refuse a local surface source or footprint file that does not exist, under the base class's load mode.

        The stanza is a nested model, so the base `_check_paths_exist` (which selects Path-annotated fields) does
        not reach its paths; this applies the same existence rule, with the same document-level `existence`
        context, to each source `path` and to `footprints.path`.
        """
        context = getattr(info, "context", None) or {}
        if context.get("existence", "runnable") != "runnable":
            return v
        referenced = [source.path for source in v.sources if source.path is not None]
        if v.footprints is not None and v.footprints.path is not None:
            referenced.append(v.footprints.path)
        for path in referenced:
            if not Path(path).expanduser().exists():
                raise ValueError(f"File does not exist: {Path(path).expanduser()}")
        return v

    @field_validator("hecras_pipe_node_min_area_m2", "hecras_pipe_surface_storage_node_area_m2", mode="after")
    @classmethod
    def _check_hecras_pipe_node_areas(cls, v, info):
        """Refuse a node area that is not a positive finite number."""
        for name, area in v.items():
            if not math.isfinite(area) or area <= 0.0:
                raise ValueError(f"{info.field_name}[{name!r}] must be a positive finite area, got {area}")
        return v

    @field_validator("hecras_pipe_node_location_override_m", mode="after")
    @classmethod
    def _check_hecras_pipe_node_location_override(cls, v):
        """Refuse a location override that is not an [x, y] pair of finite numbers."""
        for name, coords in v.items():
            if len(coords) != 2 or not all(math.isfinite(coord) for coord in coords):
                raise ValueError(
                    "hecras_pipe_node_location_override_m"
                    f"[{name!r}] must be [x, y] of two finite coordinates, got {coords}"
                )
        return v

    @field_validator("hecras_pipe_top_inlet_burial_limit_m", mode="after")
    @classmethod
    def _check_hecras_pipe_top_inlet_burial_limit(cls, v):
        """Refuse a burial limit that is not a positive finite depth."""
        if v is not None and (not math.isfinite(v) or v <= 0.0):
            raise ValueError(f"hecras_pipe_top_inlet_burial_limit_m must be a positive finite depth, got {v}")
        return v

    @field_validator("hecras_pipe_top_inlet_burial_exempt_nodes", mode="after")
    @classmethod
    def _check_hecras_pipe_top_inlet_burial_exempt_nodes(cls, v):
        """Refuse a node name listed more than once."""
        repeated = sorted({name for name in v if v.count(name) > 1})
        if repeated:
            raise ValueError(f"hecras_pipe_top_inlet_burial_exempt_nodes lists {repeated} more than once")
        return v

    @field_validator("hecras_mesh", mode="after")
    @classmethod
    def _check_hecras_mesh_files_exist(cls, v, info):
        """Refuse a breakline or refinement-region file that does not exist, under the base class's load mode."""
        context = getattr(info, "context", None) or {}
        if v is None or context.get("existence", "runnable") != "runnable":
            return v
        for entry in (*v.breaklines, *v.refinement_regions):
            if not Path(entry.path).expanduser().exists():
                raise ValueError(f"File does not exist: {Path(entry.path).expanduser()}")
        return v

    @field_validator("TRITONSWMM_extra_c_flags", mode="after")
    @classmethod
    def _validate_extra_c_flags(cls, v):
        """Strip the flags, and refuse a single quote or a control character.

        The compile appends the text inside the single-quoted ``-DCMAKE_C_FLAGS='-fopenmp ...'`` argument of a
        generated shell script. A quote would close that argument early, and the rest of the string would run as
        shell text; a line break would end the command line. Refusing is deliberately NOT escaping: an escaped
        quote reaches the compiler as part of a flag, which is not what the user meant either.
        """
        value = v.strip()
        bad = sorted({c for c in value if c == "'" or ord(c) < 32 or ord(c) == 127})
        if bad:
            raise ValueError(
                f"TRITONSWMM_extra_c_flags must not contain a single quote or a control character; found "
                f"{[repr(c) for c in bad]}. The text is spliced into a single-quoted shell argument."
            )
        return value

    @model_validator(mode="after")
    def validate_coupling_declaration(self):
        """Refuse a coupling-node file given under a mode that does not read it.

        The file is read only under ``swmm_coupling_mode: list``. A file set under ``legacy``
        or ``all_junctions`` would be silently ignored, so a user who meant to restrict the
        coupled set would run with a different one and no error. The opposite case, ``list``
        with no file, is NOT checked here: it is the ``required_when`` declaration on
        ``swmm_coupling_nodes_file``, enforced by ``cfgBaseModel._enforce_required_when``, which
        is the one place a conditional requirement is enforced. A second check here would be a
        second enforcement site that the rendered "Required" cell cannot see.
        """
        if self.swmm_coupling_nodes_file is not None and self.swmm_coupling_mode != "list":
            raise ValueError(
                f"system_config.swmm_coupling_nodes_file is set ({self.swmm_coupling_nodes_file}) but "
                f"swmm_coupling_mode is '{self.swmm_coupling_mode}'; the file is read only when "
                "swmm_coupling_mode is 'list'. Set swmm_coupling_mode: list to use the file, or remove "
                "swmm_coupling_nodes_file."
            )
        return self

    @model_validator(mode="after")
    def validate_top_inlet_burial_exemptions(self):
        """Refuse burial exemptions when no burial limit is set, since they would exempt nothing."""
        if self.hecras_pipe_top_inlet_burial_exempt_nodes and self.hecras_pipe_top_inlet_burial_limit_m is None:
            raise ValueError(
                "system_config.hecras_pipe_top_inlet_burial_exempt_nodes is set "
                f"({self.hecras_pipe_top_inlet_burial_exempt_nodes}) but hecras_pipe_top_inlet_burial_limit_m is "
                "unset, so no burial check runs and the list exempts nothing. Set the limit, or remove the list."
            )
        return self

    @model_validator(mode="after")
    def validate_swmm_model_is_si(self):
        """Refuse, at config load, a SWMM_model whose FLOW_UNITS the toolkit cannot read correctly.

        The toolkit reads the coupled report's and the standalone output's flows as m3/s with no conversion,
        so SWMM_model must use CMS. The unit is read by `swmm_runoff_modeling.flow_units_from_inp_text` (the
        last FLOW_UNITS line, matched by prefix as SWMM matches it). A file with no [OPTION... section is
        skipped rather than judged, and an unreadable file is skipped: the runtime guard backstops both.
        """
        import re as _re

        from hhemt.swmm_runoff_modeling import flow_units_from_inp_text

        _text = None
        for _enc in ("utf-8", "latin-1"):
            try:
                _text = Path(self.SWMM_model).read_text(encoding=_enc)
                break
            except (OSError, UnicodeDecodeError):
                continue
        if _text is None or not _re.search(r"^\s*\[OPTION", _text, _re.IGNORECASE | _re.MULTILINE):
            return self
        _found = flow_units_from_inp_text(_text, default=None)
        if _found is None:
            _why = "declares no FLOW_UNITS; SWMM defaults to CFS (US)"
        elif _found != "CMS":
            _why = f"declares FLOW_UNITS {_found}"
        else:
            return self
        raise ValueError(
            f"SWMM_model ({self.SWMM_model}) {_why}; it must use CMS, because the toolkit reads its flows as "
            "m3/s without conversion."
        )
