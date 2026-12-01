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

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr

from hhemt.adapters import registry
from hhemt.cf_conventions import timeseries_variable_attrs

#: The renderer kind a TRITON-writing adapter declares in ``Descriptor.consolidated_groups``
#: for the peak-flood-depth arm it writes. It is how a caller asks "does this adapter read,
#: and therefore write, a TRITON model?" without naming a key.
PEAK_DEPTH_RENDERER = "peak_flood_depth"

#: Public processing-status vocabulary, not adapter identity.
STATUS_KEY = "triton"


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
