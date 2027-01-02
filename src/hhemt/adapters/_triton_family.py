"""The TRITON family: the raster decoder two adapters share, and what they declare.

DR-3's family helper module for the TRITON side of the seam. ``triton`` and ``tritonswmm``
read the SAME per-reporting-step rasters (``MH``, ``H``, ``QX``, ``QY``), so the decoder that
turns one of those files into an xarray dataset lives here, once, instead of being spelled
twice; and the two canonical name tables are defined beside it, because the decoder is what
gives them their meaning. What differs between the two adapters is data -- the raw directory
they write, the per-scenario store and summary attributes, the ``_write_output`` mode -- and
that data is declared here as well.

``hhemt.process_simulation`` re-exports the moved names, so an importer of that module keeps
its import and a test that patches one of them keeps patching the same object; the
DEFINITION moved, the name did not.

Nothing here reads an adapter key: a caller resolves the key through
:func:`hhemt.adapters.registry` and then asks this module what that adapter declares, so a
third TRITON-family adapter needs no edit outside its own module and ``tests/``.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from hhemt.adapters import registry
from hhemt.cf_conventions import timeseries_variable_attrs
from hhemt.exceptions import ConfigurationError
from hhemt.model_defects import SHA_TRITON_CUSTOM_OPTION_KEYS_PIN

#: The renderer kind a TRITON-writing adapter declares in ``Descriptor.consolidated_groups``
#: for the peak-flood-depth arm it writes. It is how a caller asks "does this adapter read,
#: and therefore write, a TRITON model?" without naming a key.
PEAK_DEPTH_RENDERER = "peak_flood_depth"

#: The full TRITON commit SHAs at which the Rivanna confirmation test (``tests/test_triton_rain_on_grid_rivanna.py``)
#: passed with a real zone map: TRITON read ``runoff_map`` and ``runoff_filename``, and rain fell by zone (DR-8).
#: A SHA is added here by the confirmation run that passed at it, never by hand; ``preflight_validate`` refuses a
#: ``rain_on_grid`` analysis of a TRITON-family adapter whose ``TRITONSWMM_branch_key`` is not a member (DR-9).
CONFIRMED_RAIN_ON_GRID_COMMITS: frozenset[str] = frozenset(
    {
        "deefa6e6fcb26184a60eb8242dc82dcc3cab9618",
        # The confirmation test passed at this commit for triton and tritonswmm in Rivanna SLURM job 25033591.
        SHA_TRITON_CUSTOM_OPTION_KEYS_PIN,
    }
)

#: Public processing-status vocabulary, not adapter identity.
STATUS_KEY = "triton"

#: The footprint treatment kinds both TRITON-family adapters declare (DR-10): ``remove`` needs a solver that
#: honours a nodata cell, which TRITON does not (``realizes_masked_cells`` is False).
FOOTPRINT_TREATMENTS = frozenset({"raise_by_height", "raise_to_elevation"})

#: The products a TRITON-family adapter takes from a prebuilt model directory (DR-15): the ESRI-ASCII DEM and
#: Manning's files, in TRITON's own form.
PREBUILT_CONTENTS = frozenset({"surface_products"})

#: The folder, under a scenario's ``sim_folder``, that receives the copied prebuilt surface files.
PREBUILT_SURFACE_DIR = "prebuilt_surface"


def resource_evidence(analysis, scen, event_iloc: int, key: str) -> dict:
    """Expected resources and the observed TRITON header / GPU binding for one run (G28)."""
    from hhemt.gpu_bind_guard import (
        classify_from_signature,
        find_runner_command_line,
        read_gpu_bind_artifact,
    )
    from hhemt.run_simulation import model_logfile_for
    from hhemt.utils import parse_triton_log_file

    cfg = analysis.cfg_analysis
    row = {
        "run_mode": cfg.run_mode,
        "n_mpi_procs": cfg.n_mpi_procs or 1,
        "n_omp_threads": cfg.n_omp_threads or 1,
        "n_gpus": (cfg.n_gpus or 0) if cfg.run_mode == "gpu" else 0,
        "backend_used": scen.log.triton_backend_used.get(),
        "n_nodes": cfg.n_nodes or 1,
    }
    output = getattr(scen.scen_paths, registry.descriptor(key).output_dir) or scen.scen_paths.sim_folder
    data = parse_triton_log_file(output / "log.out")
    for column, source in (
        ("actual_nTasks", "nTasks"),
        ("actual_omp_threads", "omp_threads_per_task"),
        ("actual_gpus", "gpus_per_task"),
        ("actual_total_gpus", "total_gpus"),
        ("actual_gpu_backend", "gpu_backend"),
        ("actual_build_type", "build_type"),
        ("actual_cpu", "cpu"),
        ("actual_gpu", "gpu"),
    ):
        row[column] = data[source]
    binding = read_gpu_bind_artifact(scen.scen_paths.sim_folder, key)
    if binding is not None:
        row["actual_distinct_gpus"] = binding.get("distinct_devices")
        row["gpu_binding_verdict"] = binding.get("verdict")
    elif row["run_mode"] == "gpu" and row["n_gpus"] >= 2:
        model_log = model_logfile_for(analysis, event_iloc, key)
        command = find_runner_command_line(
            model_log.parent, model_type=key, analysis_id=cfg.analysis_id, event_id=scen.event_id
        )
        row["actual_distinct_gpus"] = None
        row["gpu_binding_verdict"] = classify_from_signature(
            model_log, launch_form_is_per_task=bool(command) and "--gpus-per-task=1" in command
        )
    else:
        row["actual_distinct_gpus"] = None
        row["gpu_binding_verdict"] = None
    return row


#: Raw-file glob PREFIX -> canonical variable name, in the order ``return_fpath_wlevels``
#: builds the four per-variable Series. This is the single definition of that mapping:
#: ``return_fpath_wlevels`` iterates it to build the frame and ``triton_raw_frame_or_raise``
#: inverts it to name a short variable by its PREFIX in the ragged message, so the two
#: cannot disagree about which name goes with which file.
#:
#: It lives here rather than in ``eda/raw_byte_identity.py`` because that module imports
#: FROM the toolkit's processing surface and defines nothing this module needs; the
#: direction is the reason.
TRITON_RAW_VAR_BY_PREFIX: dict[str, str] = {
    "MH": "max_flood_depth",
    "H": "flood_depth",
    "QX": "unit_discharge_x",
    "QY": "unit_discharge_y",
}

#: The four canonical variable names, in frame-column order. The required set for the
#: processing path: ``triton_raw_frame_or_raise`` refuses a frame missing any of them.
CANONICAL_TRITON_VARS: tuple[str, ...] = tuple(TRITON_RAW_VAR_BY_PREFIX.values())


@dataclass(frozen=True, slots=True)
class TritonFamily:
    """What one TRITON-reading adapter declares to the shared TRITON readers.

    ``raw_out_dir_attr``: the ``ScenarioPaths`` attribute of the raw TRITON output folder.
    ``series_attr`` / ``summary_attr``: the per-scenario gridded series store and the
        summary store this model writes, as ``ScenarioPaths`` attribute names.
    ``summary_path_name``: the attribute name quoted in the "path is None" refusal.
    ``performance_attr``: the performance time-series store, or ``None`` when the model
        writes none.
    ``performance_summary_attr``: the performance summary store, or ``None``.
    ``mode``: the ``_write_output`` mode its summary is stamped with.
    ``export_method``: the per-scenario reader method that exports this model's raw TRITON
        outputs, looked up on ``TRITONSWMM_sim_post_processing`` by name.
    ``performance_method``: the per-scenario reader method that exports its performance
        series.
    ``performance_summary_method``: the per-scenario reader method that summarizes them.
    ``summary_note``: how the reader names this model's summary in its progress line.
    ``series_attrs``: every per-scenario time-series store it writes, which is the reclaim
        drop set (the paired complement of ``summary_paths``' summary stems).
    """

    key: str
    raw_out_dir_attr: str
    series_attr: str
    summary_attr: str
    summary_path_name: str
    performance_attr: str | None
    mode: str
    export_method: str
    performance_method: str
    performance_summary_method: str
    summary_note: str
    series_attrs: tuple[str, ...]
    performance_summary_attr: str | None = None
    summary_stems: tuple[str, ...] = ()


_FAMILIES: dict[str, TritonFamily] = {}


def rain_on_grid_cfg_settings(scenario) -> dict:
    """The three runoff placeholders of the TRITON cfg for ``scenario``, or ``{}`` unless it selects ``rain_on_grid``.

    ``RUNOFF_ZONES`` is the zone count (every rain gauge of ``subcatchment_raingage_mapping`` plus the outside zone),
    ``RUNOFF_RATE_FILE`` and ``RUNOFF_ZONE_MAP`` the two files ``runoff.RainOnGridRunoff`` wrote. The cfg writer
    renders them as one unit (``triton_cfg.render_triton_cfg``); under ``swmm_hydrographs`` the result is empty and the
    cfg carries ``num_runoffs=0`` and neither file key.
    """
    from hhemt import runoff

    if runoff.selected_runoff_source(scenario._analysis.cfg_analysis) != "rain_on_grid":
        return {}
    paths = runoff.rain_on_grid_paths(scenario)
    return {
        "RUNOFF_ZONES": runoff.outside_zone_id(scenario._system.cfg_system) + 1,
        "RUNOFF_RATE_FILE": paths.rate_file,
        "RUNOFF_ZONE_MAP": paths.zone_raster,
    }


def register(family: TritonFamily) -> str:
    """Register ``family``, refusing a malformed key and a second declaration of one key."""
    key = registry.validate_key(family.key)
    existing = _FAMILIES.get(key)
    if existing is not None and existing != family:
        raise ValueError(f"TRITON family {key!r} is already declared; refused {family!r}")
    _FAMILIES[key] = family
    return key


def family_for(key: str) -> TritonFamily:
    """The declaration of the adapter registered under ``key``.

    The registry resolves ``key`` first, so this accepts exactly the keys the seam knows
    (an adapter module is imported, and its declaration registered, by that lookup) and
    refuses an unregistered key with the registry's own message.
    """
    if not registry.is_registered(key):
        raise ValueError(f"family {key!r} is not a registered adapter key; registered keys are {list(registry.keys())}")
    try:
        return _FAMILIES[key]
    except KeyError:
        raise ValueError(
            f"adapter {key!r} reads no TRITON model, so it declares no TRITON family; "
            f"declared TRITON families are {sorted(_FAMILIES)}"
        ) from None


def declares(key: str) -> bool:
    """Whether ``key``'s adapter declared a TRITON family here.

    The non-raising membership test the per-model tables build with: an adapter may WRITE a
    peak-flood-depth group (its descriptor says so) without having declared the stores, the
    summary or the readers this family carries -- the seam's test double does -- and
    :func:`family_for` is entitled to refuse it. A table asks ``declares`` first.
    """
    if not registry.is_registered(key):
        return False
    registry.descriptor(key)  # imports the adapter module, which registers its declaration
    return key in _FAMILIES


def families() -> Mapping[str, TritonFamily]:
    """Every declared family, keyed by adapter key, in the order its module registered."""
    for key in registry.keys():
        # The descriptor lookup is what makes a declaration reachable at all: it imports the
        # adapter module, whose import registers the family.
        registry.descriptor(key)
    return dict(_FAMILIES)


def writes_triton_outputs(key: str) -> bool:
    """Whether the adapter registered under ``key`` reads a TRITON model.

    Read from its descriptor's declared groups: a TRITON-reading adapter writes the peak
    flood depth summary, and an adapter that reads no TRITON declares no such group.
    """
    return PEAK_DEPTH_RENDERER in registry.descriptor(key).consolidated_groups


def load_triton_output_w_xarray(rds_dem, f_triton_output, varname, raw_out_type):
    """
    Load one TRITON binary/ASCII output file into an xarray Dataset holding one (y, x) variable.

    The array is built from numpy directly, without an intermediate pandas DataFrame.

    Parameters
    ----------
    rds_dem : xr.DataArray
        DEM raster with x and y coordinates
    f_triton_output : Path
        Path to TRITON output file (binary or ASCII)
    varname : str
        Name for the output variable
    raw_out_type : str
        Output format ("bin" or "asc")

    Returns
    -------
    xr.Dataset
        Dataset with single variable (varname) indexed by (y, x)

    """
    if raw_out_type == "asc":
        # ASCII format: space-separated values
        data_values = np.loadtxt(f_triton_output, dtype=np.float64)
    elif raw_out_type == "bin":
        # Binary format: first two values are dimensions, rest is data
        data = np.fromfile(f_triton_output, dtype=np.float64)
        y_dim = int(data[0])
        x_dim = int(data[1])
        data_values = data[2:]

        # Validate data size
        expected_size = y_dim * x_dim
        if len(data_values) != expected_size:
            raise ValueError(
                f"Data size mismatch in {f_triton_output}: "
                f"expected {expected_size} values (dimensions {y_dim}×{x_dim}), "
                f"but found {len(data_values)} values"
            )

        # Reshape to 2D grid
        data_values = data_values.reshape((y_dim, x_dim))
    else:
        raise ValueError(f"Unknown TRITON raw output type: '{raw_out_type}'. Expected 'bin' or 'asc'.")

    # Direct numpy-to-xarray conversion (no pandas overhead)
    ds_triton_output = xr.DataArray(
        data_values,
        dims=["y", "x"],
        coords={
            "y": rds_dem.y.values,
            "x": rds_dem.x.values,
        },
        name=varname,
        attrs={
            # `units` first: the timeseries is written by `_streaming_chunked_zarr_write`, which does not call
            # `apply_cf_attributes`, so this is the only place a timeseries variable gains its unit.
            **timeseries_variable_attrs(varname),
            "source_file": str(f_triton_output),
            "format": raw_out_type,
        },
    ).to_dataset()

    return ds_triton_output


#: Decimal places of every value the grid writer formats.
_DECIMAL_PLACES = 5

#: Row-streaming block size of the ASCII grid writer.
_ROW_BLOCK_SIZE = 1024


def triton_grid_header(raster) -> dict:
    """The TRITON grid header of ``raster``: ``ncols``, ``nrows``, ``xllcorner``, ``yllcorner``, ``cellsize``.

    The lower-left corner is the lowest cell CENTRE less half a cell, because TRITON's header
    names the corner, not the centre. The cell size is the geometric mean of the two cell dimensions.
    """
    res_xy = raster.rio.resolution()
    cellsize = np.sqrt(abs(res_xy[0]) * abs(res_xy[1]))
    return {
        "ncols": raster.x.shape[0],
        "nrows": raster.y.shape[0],
        "xllcorner": raster.x.values.min() - cellsize / 2,
        "yllcorner": raster.y.values.min() - cellsize / 2,
        "cellsize": cellsize,
    }


def write_triton_ascii_grid(fpath_raster, arr, raster_metadata=None) -> None:
    """Stream-write a 2-D array, north row first, as the ESRI ASCII text TRITON reads.

    TRITON reads its grids with a reader that takes no header: the column count is the number of single-space
    tokens on the first line and the row count is the number of lines, and a token with no decimal point is read
    as an integer. So every value is written fixed-point with a decimal point, single spaces between values and a
    newline after each row. `write_triton_grid` (the DEM and the Manning's raster) and the initial-condition rasters
    of `triton_cfg` both call this function, so the files cannot drift into different forms.

    Row-streamed: formats each block of rows via string formatting and appends it to the file handle, which
    keeps the peak memory at one block of rows. The file is written to a temporary name in the same directory
    and moved over the target, so two jobs writing one DEM cannot interleave rows.

    Output format:
      - 6 header lines (when raster_metadata provided) of "key value\n"
      - nrows data rows, each ncols space-separated fixed-point floats
      - 5 decimal places; field width = len(str(int(max_abs))) + 5 + 1, cells right-padded with "0"
      - line terminator = single "\n"; no trailing blank line

    `arr` is already ordered north to south and west to east. Values are written to five decimal places, so a
    finer value is rounded. A NaN cell is the caller's error and is written as the non-numeric token ``nan``, which
    TRITON reads as zero; `write_triton_grid` refuses a NaN cell before it reaches this function.
    """
    nrows, ncols = arr.shape
    # The widest magnitude among the real values; NaN cells are the fill's, and a bound over the grid needs no copy.
    max_abs = 0.0
    if arr.size and not np.isnan(arr).all():
        max_abs = float(max(abs(np.nanmax(arr)), abs(np.nanmin(arr))))
    longest_num = len(str(int(max_abs))) + _DECIMAL_PLACES + 1
    fpath_raster = Path(fpath_raster)
    fpath_raster.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=fpath_raster.parent, suffix=".dem.tmp")
    try:
        with open(tmp_fd, "w") as f:
            if raster_metadata is not None:
                for key in raster_metadata:
                    f.write(key + str(raster_metadata[key]) + "\n")
            for start in range(0, nrows, _ROW_BLOCK_SIZE):
                block = arr[start : min(start + _ROW_BLOCK_SIZE, nrows)]
                lines = [" ".join(f"{v:.{_DECIMAL_PLACES}f}".ljust(longest_num, "0") for v in row) for row in block]
                f.write("\n".join(lines) + "\n")
        Path(tmp_path_str).replace(fpath_raster)
    except Exception:
        # EXEMPT-DU: system-dir
        Path(tmp_path_str).unlink(missing_ok=True)
        raise


def write_triton_grid(raster, path, *, nodata_header=-9999, header: bool = False) -> None:
    """Write a product raster as the ESRI-ASCII text TRITON reads; reads no system object.

    Orders the rows north to south and the columns west to east, then hands the array to
    `write_triton_ascii_grid`. ``header=True`` prefixes the six-line header the DEM takes; the
    Manning's grid takes none. ``nodata_header`` is only the value the header declares as ``NODATA_value``:
    no cell is filled with it. A NaN cell, which is how a masked cell reads, is refused, naming the file and the
    cell count, because the ASCII writer would render it as a non-numeric token that TRITON reads as zero. Every
    missing value must be resolved by an explicit setting before the raster is written.
    """
    arr = np.asarray(raster.values[0] if raster.ndim == 3 else raster.values)
    missing = 0
    for start in range(0, arr.shape[0], _ROW_BLOCK_SIZE):
        missing += int(np.count_nonzero(np.isnan(arr[start : start + _ROW_BLOCK_SIZE])))
    if missing:
        raise ConfigurationError(
            field="surface_preparation",
            message=(
                f"{missing} NaN cell(s) in the raster written to {path}. TRITON reads the non-numeric "
                "token an unresolved cell becomes as zero, so every missing value must be resolved by an explicit "
                "setting (the surface_preparation missing_values and roughness_unsupported fields) first."
            ),
        )
    row_order = np.argsort(np.asarray(raster.y.values))[::-1]
    col_order = np.argsort(np.asarray(raster.x.values))
    # Reorder only when the raster is not already north-to-south and west-to-east: a copy of a whole grid is the
    # largest allocation this writer would otherwise make.
    if not np.array_equal(row_order, np.arange(row_order.size)):
        arr = arr[row_order]
    if not np.array_equal(col_order, np.arange(col_order.size)):
        arr = arr[:, col_order]
    metadata = None
    if header:
        grid = triton_grid_header(raster)
        metadata = {
            "ncols         ": grid["ncols"],
            "nrows         ": grid["nrows"],
            "xllcorner     ": grid["xllcorner"],
            "yllcorner     ": grid["yllcorner"],
            "cellsize      ": grid["cellsize"],
            "NODATA_value  ": nodata_header,
        }
    write_triton_ascii_grid(path, arr, metadata)


def read_triton_grid_header(fpath_raster) -> dict:
    """The grid header of a processed TRITON DEM on disk, keyed as `triton_grid_header` keys it.

    Reads the first five header lines the DEM writer writes (``ncols``, ``nrows``,
    ``xllcorner``, ``yllcorner``, ``cellsize``), case-insensitively, so a processed DEM can be
    judged without rasterizing it again.
    """
    header: dict = {}
    with open(fpath_raster) as f:
        for _ in range(6):
            key, _, value = f.readline().strip().partition(" ")
            header[key.lower()] = value.strip()
    return {
        "ncols": int(header["ncols"]),
        "nrows": int(header["nrows"]),
        "xllcorner": float(header["xllcorner"]),
        "yllcorner": float(header["yllcorner"]),
        "cellsize": float(header["cellsize"]),
    }


def prebuilt_entry_for(analysis, key: str | None):
    """The analysis's prebuilt model entry for adapter ``key`` when it covers the surface products, else ``None``.

    An entry covers them only when the adapter's descriptor declares ``surface_products`` among its
    ``prebuilt_contents``; preflight refuses an entry for an adapter that declares none.
    """
    entries = getattr(getattr(analysis, "cfg_analysis", None), "prebuilt_model_directories", None) or {}
    if key is None or key not in entries or not registry.is_registered(key):
        return None
    if "surface_products" not in registry.descriptor(key).prebuilt_contents:
        return None
    return entries[key]


def prebuilt_surface_files(system, entry) -> tuple[Path, Path | None]:
    """The prebuilt DEM file, and the Manning's file unless Manning's is constant, named like the system's own."""
    directory = Path(entry.path)
    wanted = [Path(system.sys_paths.dem_processed).name]
    if not system.cfg_system.toggle_use_constant_mannings:
        wanted.append(Path(system.sys_paths.mannings_processed).name)
    missing = [name for name in wanted if not (directory / name).is_file()]
    if missing:
        raise ConfigurationError(
            field="analysis.prebuilt_model_directories",
            message=f"The prebuilt model directory {directory} holds no {', '.join(missing)}",
            fix_hint="Place TRITON's ASCII elevation_{res}.dem and mannings_{res}.dem in the directory",
        )
    return directory / wanted[0], (directory / wanted[1] if len(wanted) > 1 else None)


def stage_prebuilt_surface(scenario, key: str) -> list[Path]:
    """Copy the prebuilt surface files into ``scenario``'s sim folder and point its cfg at the copies (DR-15).

    Nothing happens unless the analysis names a prebuilt entry covering the surface products for ``key``. The
    cfg the adapter wrote just before is rewritten on its active ``dem_filename`` and ``n_infile`` lines only.
    Returns the copied files.
    """
    entry = prebuilt_entry_for(scenario._analysis, key)
    cfg = getattr(scenario.scen_paths, "triton_cfg", None)
    if entry is None or cfg is None or not Path(cfg).exists():
        return []
    dem, mannings = prebuilt_surface_files(scenario._system, entry)
    target = Path(cfg).parent / PREBUILT_SURFACE_DIR
    target.mkdir(parents=True, exist_ok=True)
    copied = [Path(shutil.copy2(source, target / source.name)) for source in (dem, mannings) if source is not None]
    text = Path(cfg).read_text()
    text = re.sub(r'^(\s*dem_filename\s*=\s*)".*"', lambda m: f'{m.group(1)}"{copied[0]}"', text, flags=re.MULTILINE)
    if mannings is not None:
        text = re.sub(r'^(\s*n_infile\s*=\s*)".*"', lambda m: f'{m.group(1)}"{copied[1]}"', text, flags=re.MULTILINE)
    Path(cfg).write_text(text)
    return copied


def footprint_treatment_for(analysis, key: str | None):
    """The analysis's footprint treatment when the adapter ``key`` applies its kind, else ``None``.

    Both TRITON-family adapters declare ``FOOTPRINT_TREATMENTS``. A kind outside it (``remove``) is refused at
    preflight for a listed adapter and never reaches a write. An adapter that takes its surface products from a
    prebuilt model directory applies no treatment, because it builds no DEM of its own (DR-15).
    """
    treatment = getattr(getattr(analysis, "cfg_analysis", None), "footprint_treatment", None)
    if key is None or treatment is None or treatment.kind not in FOOTPRINT_TREATMENTS:
        return None
    if prebuilt_entry_for(analysis, key) is not None:
        return None
    return treatment


def triton_dem_path(system, analysis=None, key=None) -> Path:
    """The ESRI-ASCII DEM file TRITON loads for adapter ``key``.

    The system DEM is storage-filled when configured for an adapter whose network model holds the storage, and
    otherwise unfilled.
    If ``analysis`` sets a footprint treatment ``key`` applies, the adapter-owned file under
    ``{analysis_dir}/adapter_inputs/{key}/`` carries the same name as its corresponding system file.
    """
    system_file = Path(system.sys_paths.dem_processed)
    if key is not None:
        from hhemt.surface.locator import SurfaceProducts

        descriptor = registry.descriptor(key)
        if SurfaceProducts.uses_storage_fill(system.cfg_system, descriptor):
            system_file = Path(system.sys_paths.dem_storage_filled_processed)
    if analysis is None or key is None or footprint_treatment_for(analysis, key) is None:
        return system_file
    return Path(analysis.analysis_paths.analysis_dir) / "adapter_inputs" / key / system_file.name


def triton_mannings_path(system, analysis=None, key=None) -> Path:
    """The ESRI-ASCII Manning's file TRITON loads for ``system``; the footprint treatment never changes it."""
    return Path(system.sys_paths.mannings_processed)


def _write_system_dem(source: Path, path: Path, *, overwrite: bool) -> None:
    """Refresh an ASCII DEM when its source changed, retaining the structural integrity check."""
    from hhemt.exceptions import ProcessingError
    from hhemt.surface.aggregate import read_product
    from hhemt.surface.runner import checksum
    from hhemt.system import _assert_dem_integrity

    digest = checksum(source)
    sidecar = path.with_suffix(path.suffix + ".source.sha256")
    if not overwrite and path.is_file():
        try:
            saved_digest = sidecar.read_text().strip()
        except FileNotFoundError:
            saved_digest = None
        if saved_digest == digest:
            try:
                _assert_dem_integrity(path)
            except ProcessingError as exc:
                print(f"[Setup] DEM integrity check failed on existing file ({path}): {exc.reason}. Regenerating.")
            else:
                return
    # EXEMPT-DU: system-dir
    sidecar.unlink(missing_ok=True)
    write_triton_grid(read_product(source), path, header=True)
    _assert_dem_integrity(path)
    sidecar.write_text(f"{digest}\n")


def write_system_grids(system, analysis, *, overwrite: bool = False, prepared_dems: set[Path]) -> None:
    """Write the unfilled system ASCII DEM and, where an enabled model reads it, the Manning's file, once per setup.

    The grid and background readers need the DEM for every system, whatever adapters are enabled; the Manning's file
    is written only when ``mannings_unneeded_reason`` is ``None`` (a TRITON-family model reads it and n is not
    constant), so a SWMM-only setup draws none. No
    storage-filled DEM and no footprint-treated DEM is written here; those belong to an enabled adapter.
    ``prepared_dems`` is the setup's shared record: the first call into an empty record also writes Manning's where
    an enabled model reads it.
    """
    from hhemt.surface.aggregate import read_product
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.system import mannings_unneeded_reason

    products = SurfaceProducts.for_system(system.cfg_system)
    first = not prepared_dems
    unfilled = Path(system.sys_paths.dem_processed)
    if unfilled not in prepared_dems:
        _write_system_dem(products.dem, unfilled, overwrite=overwrite)
        prepared_dems.add(unfilled)
    if first and mannings_unneeded_reason(system) is None:
        mannings_path = triton_mannings_path(system, analysis)
        if overwrite or not mannings_path.exists():
            write_triton_grid(read_product(products.roughness), mannings_path)


def write_triton_inputs(
    system, analysis, key: str, *, overwrite: bool = False, prepared_dems: set[Path] | None = None
) -> None:
    """Write one adapter's inputs, sharing DEMs and Manning's across adapters in the same setup."""
    from hhemt.surface.locator import SurfaceProducts

    products = SurfaceProducts.for_system(system.cfg_system)
    if prepared_dems is None:
        prepared_dems = set()
    write_system_grids(system, analysis, overwrite=overwrite, prepared_dems=prepared_dems)
    source = products.dem_for(registry.descriptor(key))
    if source != products.dem:
        filled = Path(system.sys_paths.dem_storage_filled_processed)
        if filled not in prepared_dems:
            _write_system_dem(source, filled, overwrite=overwrite)
            prepared_dems.add(filled)
    treated = write_treated_dem(system, analysis, key)
    if treated is None and analysis is not None and prebuilt_entry_for(analysis, key) is None:
        # The comparison reader takes depth against the terrain this adapter read, so the file is named and hashed.
        from hhemt.comparison import write_terrain_record

        write_terrain_record(analysis.analysis_paths.analysis_dir, key, triton_dem_path(system, analysis, key))


def nodes_in_covered_cells(nodes, header: dict, covered: np.ndarray) -> list[tuple[str, str, str]]:
    """The ``(name, x, y)`` entries of ``nodes`` whose target cell is covered by a footprint.

    ``covered`` is the north-up boolean grid of the DEM ``header`` describes (row 0 is the north row). The cell is
    the one TRITON-SWMM places a node in, by the predicate of ``scenario.nodes_outside_triton_grid``
    (``col = ceil((x - xllcorner) / cellsize + 1e-16) - 1`` and
    ``row = ceil((nrows - (y - yllcorner) / cellsize) + 1e-16) - 1``). A node outside the grid is that function's
    refusal and is not listed here.
    """
    import math

    xll, yll, cell = float(header["xllcorner"]), float(header["yllcorner"]), float(header["cellsize"])
    ncols, nrows = int(header["ncols"]), int(header["nrows"])
    listed = []
    for name, x, y in nodes:
        col = math.ceil((float(x) - xll) / cell + 1e-16) - 1
        row = math.ceil((nrows - (float(y) - yll) / cell) + 1e-16) - 1
        if 0 <= col < ncols and 0 <= row < nrows and covered[row, col]:
            listed.append((name, x, y))
    return listed


def treated_dem_values(dem: xr.DataArray, fraction: xr.DataArray, treatment) -> xr.DataArray:
    """``dem`` with every covered cell treated: fraction at or above the threshold.

    ``raise_by_height`` adds ``height_m`` to a covered cell and ``raise_to_elevation`` sets it to
    ``elevation_m``; every other cell, and a cell with no value, keeps its value.
    """
    if dem.shape != fraction.shape:
        raise ConfigurationError(
            field="surface_preparation.footprints",
            message=f"The footprint fraction raster {fraction.shape} is not on the DEM's grid {dem.shape}",
            fix_hint="Re-run the system-level setup with overwrite so both products are rebuilt together",
        )
    covered = (fraction.values >= treatment.area_fraction_threshold) & np.isfinite(dem.values)
    if treatment.kind == "raise_by_height":
        treated = dem.values + treatment.height_m
    elif treatment.kind == "raise_to_elevation":
        treated = np.full(dem.shape, treatment.elevation_m, dtype=dem.dtype)
    else:
        raise ConfigurationError(
            field="footprint_treatment",
            message=f"The TRITON family does not apply the footprint treatment {treatment.kind!r}",
            fix_hint="Choose raise_by_height or raise_to_elevation",
        )
    return dem.copy(data=np.where(covered, treated, dem.values))


def write_treated_dem(system, analysis, key: str) -> Path | None:
    """Write the adapter-owned treated DEM once for ``analysis``, and the analysis's coverage figures.

    Nothing is written when the analysis configures no treatment ``key`` applies. The treated file is rebuilt
    on every setup, because the treatment is the analysis's and may change between runs that share an
    analysis directory. The processed ``dem.tif`` and the system DEM file are never modified.
    The treated file is the terrain ``key`` reads, so it is the file ``terrain.json`` names.
    """
    from hhemt.comparison import write_terrain_record
    from hhemt.surface import footprints
    from hhemt.surface.aggregate import read_product
    from hhemt.surface.locator import SurfaceProducts
    from hhemt.system import _assert_dem_integrity

    treatment = footprint_treatment_for(analysis, key)
    if treatment is None:
        return None
    products = SurfaceProducts.for_system(system.cfg_system)
    footprints.coverage(products, treatment, analysis.analysis_paths.analysis_dir)
    path = triton_dem_path(system, analysis, key)
    source = products.dem_for(registry.descriptor(key))
    treated = treated_dem_values(read_product(source), read_product(products.footprint_fraction), treatment)
    write_triton_grid(treated, path, header=True)
    _assert_dem_integrity(path)
    write_terrain_record(analysis.analysis_paths.analysis_dir, key, path)
    return path
