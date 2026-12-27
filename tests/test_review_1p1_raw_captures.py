"""An optional name list is still read when the run wrote one.

``exchange_hold`` is accepted without ``outfall_stage.nodes``. A model with driven outfalls writes the list, and the
solver puts it in its capture folder, which need not be the folder of ``exchange_hold.bin``.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from hhemt.coupling_diagnostics import MAGIC_EXCHANGE_HOLD
from tests.test_coupling_diagnostics_ingest import _cfg, _proc


@pytest.mark.contract("coupling-raw-captures")
def test_exchange_hold_with_driven_outfalls_is_accepted_with_the_list_in_another_folder(tmp_path: Path) -> None:
    """Property: a file whose header counts two outfalls is accepted when ``outfall_stage.nodes`` names two, in a
    folder other than the one holding ``exchange_hold.bin``.

    Class: regression guard of a working use. Plausible wrong implementation: passing None to the reader for every
    capture whose list is optional, or looking for an optional list only beside the raw file.
    """
    cfg = _cfg()
    cfg.swmm_diagnostic_exchange_hold = True
    proc = _proc(tmp_path, cfg)
    out = tmp_path / "out_tritonswmm"
    swmm_dir = out / "swmm"
    proc.scen_paths.swmm_hydraulics_inp = swmm_dir / "hydraulics.inp"
    (swmm_dir / "coupling_nodes.txt").write_text("n1\nn2\n")
    n_values = 2 + 3 * 2 + 2  # simtime, dt, three per-node blocks, one value per outfall
    (swmm_dir / "exchange_hold.bin").write_bytes(
        struct.pack("<iiiii", MAGIC_EXCHANGE_HOLD, 1, 8, 2, 2)
        + struct.pack("<ii", 4, 7)
        + struct.pack(f"<{n_values}d", *range(1, n_values + 1))
    )
    (out / "outfall_stage.nodes").write_text("o1\no2\n")

    proc._export_coupling_diagnostics()
