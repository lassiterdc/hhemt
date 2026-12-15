"""A coupling capture's name list is found by its name under the output folder when it is not beside the raw file.

Population: every coupling capture that names a sidecar. Defect predicate: the raw file in one sub-folder and its
name list in another folder under the output folder is refused.
"""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhemt.coupling_diagnostics import MAGIC_SWMM_NODE_VOLUME
from hhemt.exceptions import ProcessingError
from hhemt.process_simulation import COUPLING_CAPTURES, COUPLING_RAW_ONLY_CAPTURES
from tests.test_coupling_diagnostics_ingest import _proc


def _cfg(**over):
    return SimpleNamespace(
        **{
            "toggle_coupling_diagnostics": False,
            "swmm_diagnostic_links": None,
            "swmm_diagnostic_node_path3_per_step": False,
            "swmm_diagnostic_node_volume": True,
            "swmm_stock_ponding": False,
            "swmm_coupling_interval": 1,
            "swmm_coupling_lag": 0,
            "target_processed_output_type": "zarr",
            **over,
        }
    )


def _write_raw(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "swmm_node_volume.bin").write_bytes(struct.pack("<4i", MAGIC_SWMM_NODE_VOLUME, 1, 8, 1))


def test_a_name_list_in_another_folder_is_found_for_every_capture_that_names_one(tmp_path: Path) -> None:
    """Property: for each capture naming a sidecar, the name list is resolved when the raw file sits in ``swmm/``
    and the list in ``out_tritonswmm`` itself; absent everywhere gives None; beside the raw file wins.

    Class: BUG FIX. Plausible wrong implementation: resolving only beside the raw file.
    """
    sidecars = {c.sidecar for c in (*COUPLING_CAPTURES, *COUPLING_RAW_ONLY_CAPTURES) if c.sidecar is not None}
    assert sidecars
    for i, name in enumerate(sorted(sidecars)):
        proc = _proc(tmp_path / f"c{i}", _cfg())
        out = tmp_path / f"c{i}" / "out_tritonswmm"
        raw = out / "swmm" / "x.bin"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b"")
        assert proc._find_capture_sidecar(raw, name) is None
        (out / name).write_text("J1\n")
        assert proc._find_capture_sidecar(raw, name) == out / name
        (raw.parent / name).write_text("J1\n")
        assert proc._find_capture_sidecar(raw, name) == raw.parent / name


def test_export_accepts_raw_in_swmm_and_name_list_elsewhere_and_refuses_absent_or_duplicate(tmp_path: Path) -> None:
    """Property: the ingest check passes the name-list lookup with ``swmm/swmm_node_volume.bin`` and
    ``out_tritonswmm/swmm_node_volume.nodes``; absent everywhere it is refused as before; present in two other
    folders it is refused naming both.

    Class: BUG FIX. The refusal wording is the existing one for the absent case.
    """
    absent = _proc(tmp_path / "absent", _cfg())
    _write_raw(tmp_path / "absent" / "out_tritonswmm" / "swmm")
    with pytest.raises(ProcessingError, match=r"swmm_node_volume\.nodes.*absent beside it"):
        absent._export_coupling_diagnostics()

    # Found elsewhere: the lookup passes, so any refusal now comes from the reader on the stub header, never
    # from the absent-name-list wording.
    ok = _proc(tmp_path / "ok", _cfg())
    _write_raw(tmp_path / "ok" / "out_tritonswmm" / "swmm")
    (tmp_path / "ok" / "out_tritonswmm" / "swmm_node_volume.nodes").write_text("J1\n")
    try:
        ok._export_coupling_diagnostics()
    except ProcessingError as exc:
        assert "absent beside it" not in str(exc)

    twice = _proc(tmp_path / "twice", _cfg())
    out = tmp_path / "twice" / "out_tritonswmm"
    _write_raw(out / "swmm")
    for folder in ("a", "b"):
        (out / folder).mkdir()
        (out / folder / "swmm_node_volume.nodes").write_text("J1\n")
    with pytest.raises(ProcessingError) as exc:
        twice._export_coupling_diagnostics()
    assert "a/swmm_node_volume.nodes" in str(exc.value)
    assert "b/swmm_node_volume.nodes" in str(exc.value)
