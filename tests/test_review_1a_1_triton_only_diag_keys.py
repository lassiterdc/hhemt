"""Reviewer tests for chunk 1a.1: the TRITON-only surface diagnostic keys and their ingestion.

Property under test: with ``toggle_coupling_diagnostics`` on, a TRITON-only scenario is rendered the three surface
keys, expects and ingests the three surface captures into a store of its own, and everything else (toggle off,
coupled cfg, the other cfg lines) is exactly what the chunk base produced.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import hhemt.coupling_diagnostics as cd
from hhemt.exceptions import ProcessingError
from hhemt.process_simulation import (
    TRITONSWMM_sim_post_processing,
    coupling_capture_store_path,
    expected_coupling_captures,
)
from hhemt.utils import write_zarr
from tests.test_triton_cfg_render import MAPPING, ONLY

REPO = Path(__file__).resolve().parents[1]
CHUNK_BASE = "929ef51d222218a911b1b4771c53bdfa271b28d0"  # its triton_cfg.py writes no TRITON-only capture keys


def _base_triton_cfg_module() -> types.ModuleType:
    """triton_cfg.py exactly as the chunk base had it, executed as its own module."""
    source = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{CHUNK_BASE}:src/hhemt/triton_cfg.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    module = types.ModuleType("triton_cfg_at_chunk_base")
    sys.modules[module.__name__] = module  # a dataclass in the source resolves its module through sys.modules
    exec(compile(source, "triton_cfg_at_chunk_base", "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"DIAG_NODE_PATH3": 1},
        {"DIAG_LINKS": "ALL"},
        {"COUPLING_INTERVAL": 4, "COUPLING_LAG": 1},
    ],
    ids=["none", "path3", "links", "interval-lag"],
)
def test_a_cfg_without_the_capture_toggle_is_byte_identical_to_the_chunk_base(coupled, extra) -> None:
    """Property: whatever other diagnostic key is set, a mapping without ``DIAG_CAPTURES`` renders the bytes the
    chunk base rendered, TRITON-only and coupled.

    Class: REGRESSION of the toggle-off state. Plausible wrong implementation: moving the other lines out of the
    ``if coupled`` block, or reordering lines, which no line-presence test would see.
    """
    base = _base_triton_cfg_module()
    from hhemt.triton_cfg import render_triton_cfg

    mapping = {**(MAPPING if coupled else ONLY), **extra}
    assert render_triton_cfg(mapping, coupled=coupled) == base.render_triton_cfg(mapping, coupled=coupled)


@pytest.mark.parametrize("extra", [{}, {"DIAG_NODE_PATH3": 1, "DIAG_LINKS": "ALL", "COUPLING_INTERVAL": 4}])
def test_the_toggle_on_changes_a_cfg_by_exactly_the_documented_lines(extra) -> None:
    """Property: against the chunk base, toggle on leaves the coupled cfg byte-identical and appends exactly the
    three surface lines (in the solver-key order, after the lines the base wrote) to the TRITON-only cfg."""
    base = _base_triton_cfg_module()
    from hhemt.triton_cfg import render_triton_cfg

    coupled_map = {**MAPPING, "DIAG_CAPTURES": 1, **extra}
    assert render_triton_cfg(coupled_map, coupled=True) == base.render_triton_cfg(coupled_map, coupled=True)

    only_map = {**ONLY, "DIAG_CAPTURES": 1, **extra}
    new = render_triton_cfg(only_map, coupled=False)
    old = base.render_triton_cfg(only_map, coupled=False)
    assert new.startswith(old.rstrip("\n"))
    assert [ln for ln in new[len(old.rstrip("\n")) :].split("\n") if ln] == [
        "diag_domain_balance=1",
        "diag_wet_cells=1",
        "diag_dt_limiter=1",
    ]


# ---------------------------------------------------------------------------------------------
# the TRITON-only ingestion
# ---------------------------------------------------------------------------------------------


def _header(magic: int) -> bytes:
    return np.array([magic, 1, 8, 0], dtype="<i4").tobytes()


def _write_surface_files(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lim = np.zeros(3, dtype=cd._DT_LIMITER_DTYPE)
    lim["simtime"], lim["dt"], lim["grow"], lim["gcol"], lim["h"], lim["celerity"] = (
        [1.0, 2.0, 3.0],
        1.0,
        3,
        4,
        0.1,
        3.0,
    )
    (root / "dt_limiter.bin").write_bytes(_header(cd.MAGIC_DT_LIMITER) + lim.tobytes())
    (root / "wet_cells.csv").write_text(
        "%print_id, simtime, rank, wet_mean, wet_at_print\n1, 1.5, 0, 10.5, 11\n2, 3.0, 0, 12, 12\n"
    )
    lines = ["%" + ", ".join(cd._DOMAIN_BALANCE_COLUMNS)]
    lines.append(", ".join(["10.0"] + ["0.0"] * (len(cd._DOMAIN_BALANCE_COLUMNS) - 1)))
    (root / "domain_balance.csv").write_text("\n".join(lines) + "\n")


class _Log:
    def __init__(self):
        self.processing_log = SimpleNamespace(outputs={})

    def add_sim_processing_entry(self, f_out, size, elapsed, success, notes=None):
        self.processing_log.outputs[Path(f_out).name] = SimpleNamespace(success=success)


def _triton_only_proc(tmp_path: Path, *, coupled_too: bool = False) -> TRITONSWMM_sim_post_processing:
    proc = TRITONSWMM_sim_post_processing.__new__(TRITONSWMM_sim_post_processing)
    proc._current_model_type = "triton"  # read on the capture path; __new__ skips the __init__ that sets it
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    proc.scen_paths = SimpleNamespace(
        out_triton=tmp_path / "out_triton",
        out_tritonswmm=tmp_path / "out_tritonswmm",
        output_triton_only_timeseries=processed / "TRITON_only_tseries.zarr",
        output_tritonswmm_node_time_series=processed / "TRITONSWMM_SWMM_node_tseries.zarr" if coupled_too else None,
    )
    proc._analysis = SimpleNamespace(
        cfg_analysis=SimpleNamespace(
            toggle_coupling_diagnostics=True,
            swmm_diagnostic_links=None,
            target_processed_output_type="zarr",
        )
    )
    proc.log = _Log()
    proc._written = []

    def write_output(ds, f_out, compression_level, verbose, mode):
        proc._written.append(Path(f_out))
        write_zarr(ds, f_out)

    proc._write_output = write_output
    return proc


def test_a_triton_only_scenario_ingests_its_three_surface_captures_into_a_store_the_coupled_model_does_not_use(
    tmp_path,
) -> None:
    """Property: with the toggle on and only the three surface files in ``out_triton``, the TRITON-only ingestion
    writes exactly three stores, each holding the records of its own file, and writes nothing in the folder the
    coupled model's stores take."""
    proc = _triton_only_proc(tmp_path, coupled_too=True)
    _write_surface_files(tmp_path / "out_triton" / "diag")

    proc._export_coupling_diagnostics(coupled=False)

    assert sorted(p.stem for p in proc._written) == ["domain_balance", "dt_limiter", "wet_cells"]
    assert not (tmp_path / "processed" / "coupling_diagnostics").exists()
    wet_path = coupling_capture_store_path(proc.scen_paths, "wet_cells", "zarr", coupled=False)
    wet = xr.open_zarr(wet_path, consolidated=False, chunks=None)
    assert wet.sizes["timestep"] == 2
    assert float(wet["wet_cells_mean"].max()) == 12.0
    dt = xr.open_zarr(
        coupling_capture_store_path(proc.scen_paths, "dt_limiter", "zarr", coupled=False),
        consolidated=False,
        chunks=None,
    )
    assert dt.sizes["step"] == 3


def test_a_triton_only_scenario_whose_run_wrote_no_surface_file_is_refused(tmp_path) -> None:
    """Property: the toggle on and a missing surface file refuses ingestion, as it does for a coupled scenario
    (rule 1 of the capture design), naming the missing capture file."""
    proc = _triton_only_proc(tmp_path)
    _write_surface_files(tmp_path / "out_triton" / "diag")
    (tmp_path / "out_triton" / "diag" / "wet_cells.csv").unlink()
    with pytest.raises(ProcessingError, match="wet_cells.csv"):
        proc._export_coupling_diagnostics(coupled=False)


def test_a_triton_only_scenario_never_looks_for_the_swmm_files_even_when_links_are_requested(tmp_path) -> None:
    """Property: ``swmm_diagnostic_links`` adds no expectation and no raw-only requirement for a TRITON-only
    scenario, so its ingestion succeeds on the three surface files alone."""
    proc = _triton_only_proc(tmp_path)
    proc._analysis.cfg_analysis.swmm_diagnostic_links = "ALL"
    proc._analysis.cfg_analysis.swmm_diagnostic_node_path3_per_step = True
    _write_surface_files(tmp_path / "out_triton" / "diag")
    proc._export_coupling_diagnostics(coupled=False)
    assert len(proc._written) == 3
    assert [c.name for c in expected_coupling_captures(proc._analysis.cfg_analysis, coupled=False)] == [
        "domain_balance",
        "wet_cells",
        "dt_limiter",
    ]


def test_the_triton_only_capture_store_of_a_name_differs_from_the_coupled_store_of_that_name(tmp_path) -> None:
    """Property: a scenario running both models keeps two stores per shared capture name."""
    paths = SimpleNamespace(
        output_triton_only_timeseries=tmp_path / "processed" / "T.zarr",
        output_tritonswmm_node_time_series=tmp_path / "processed" / "N.zarr",
    )
    only = coupling_capture_store_path(paths, "wet_cells", "zarr", coupled=False)
    coupled = coupling_capture_store_path(paths, "wet_cells", "zarr")
    assert only != coupled
    with pytest.raises(ProcessingError):
        coupling_capture_store_path(
            SimpleNamespace(output_triton_only_timeseries=None), "wet_cells", "zarr", coupled=False
        )
