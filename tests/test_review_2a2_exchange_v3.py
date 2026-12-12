"""The toolkit's two exchange side-file readers accept the fork's V3 header (V2 plus a ``coupling_flags`` word).

The V3 header is 16 bytes (magic ``SWM3``, num_nodes, value_width, coupling_flags) and the records after it are
unchanged, so a reader that accepted the magic but kept a 12-byte offset would decode the flags word as the first
``dt``. Literals are used for the magics so a change to a module constant is a red test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import hhemt.coupling_exchange as ce
from hhemt.exceptions import ProcessingError
from hhemt.run_simulation import exchange_replay_coverage_s

pytestmark = pytest.mark.contract("exchange-v3-header")

_V2 = 0x53574D32
_V3 = 0x53574D33


def _write(path: Path, magic: int, dt: np.ndarray, q: np.ndarray, *, width: int = 8, flags: int = 1) -> Path:
    header = [magic, q.shape[1], width] + ([flags] if magic == _V3 else [])
    records = np.column_stack([dt, q]).astype(f"<f{width}")
    path.write_bytes(np.array(header, dtype="<i4").tobytes() + records.tobytes())
    return path


_DT = np.array([10.0, 20.0, 30.0])
_Q = np.array([[3.0, 0.5], [-2.0, 4.0], [5.0, 0.25]])


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("flags", [1, 0])
def test_v3_decodes_to_the_same_series_as_v2(tmp_path, width, flags):
    """Property: a V3 file and a V2 file holding the same records decode to identical series."""
    nodes = tmp_path / "n.txt"
    nodes.write_text("A\nB\n")
    v2 = ce.read_exchange_sidefile(_write(tmp_path / "v2.bin", _V2, _DT, _Q, width=width), nodes)
    v3 = ce.read_exchange_sidefile(_write(tmp_path / "v3.bin", _V3, _DT, _Q, width=width, flags=flags), nodes)

    assert v3.n_steps == v2.n_steps == 3
    for b2, b3 in zip(v2.iter_blocks(), v3.iter_blocks(), strict=True):
        np.testing.assert_array_equal(b3.dt_s, b2.dt_s)
        np.testing.assert_array_equal(b3.exchange_cms, b2.exchange_cms)
    np.testing.assert_array_equal(next(v3.iter_blocks()).dt_s, _DT)


def test_a_v3_file_shorter_than_its_16_byte_header_is_refused(tmp_path):
    """Property: 12 to 15 bytes of V3 header is a truncated header, not a file of zero-length records."""
    nodes = tmp_path / "n.txt"
    nodes.write_text("A\nB\n")
    side = tmp_path / "short.bin"
    side.write_bytes(np.array([_V3, 2, 8], dtype="<i4").tobytes())
    with pytest.raises(ProcessingError) as err:
        ce.read_exchange_sidefile(side, nodes)
    assert err.value.filepath == side


@pytest.mark.parametrize("width", [4, 8])
def test_coverage_of_a_v3_file_equals_that_of_the_v2_file_with_the_same_records(tmp_path, width):
    """Property: the coverage sums the records' dt and not the flags word read as a dt."""
    v2 = _write(tmp_path / "v2.bin", _V2, _DT, _Q, width=width)
    v3 = _write(tmp_path / "v3.bin", _V3, _DT, _Q, width=width, flags=1)

    assert exchange_replay_coverage_s(v3) == exchange_replay_coverage_s(v2) == 60.0


def test_coverage_of_a_truncated_v3_header_is_unknown(tmp_path):
    """Property: a V3 file cut inside its 16-byte header reports no coverage, as any unknown layout does."""
    side = tmp_path / "short.bin"
    side.write_bytes(np.array([_V3, 2, 8], dtype="<i4").tobytes())
    assert exchange_replay_coverage_s(side) is None
