"""Reviewer's checks of chunk B1: the SLOT refusal in preflight and writer, and shaft water from a real trace file."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from hhemt import validation
from hhemt.coupling_diagnostics import MAGIC_SWMM_NODE_TRACE, read_swmm_node_trace
from hhemt.coupling_exchange import FT3_TO_M3_FACTOR
from hhemt.exceptions import ConfigurationError
from hhemt.swmm_utils import resolved_coupled_surcharge_method
from hhemt.verification.ledger import shaft_water_by_node
from tests.test_coupling_diagnostics_config import _real_defaults


def _preflight(tmp_path, model_text: str, **over):
    model = tmp_path / "model.inp"
    model.write_text(model_text)
    cfg = SimpleNamespace(**{**_real_defaults(), "adapter_keys": ["tritonswmm"], **over})
    result = validation.ValidationResult(context="review")
    validation._validate_coupling_diagnostics(SimpleNamespace(SWMM_model=model), cfg, result)
    return result


@pytest.mark.contract("swmm-surcharge-method-refusal")
@pytest.mark.parametrize("interval", [1, 4])
def test_preflight_returns_a_result_for_a_model_swmm_would_refuse(tmp_path, interval) -> None:
    """A mistyped section header is an ERROR row of ``swmm_model_problems``, so this check must not raise on it."""
    result = _preflight(tmp_path, "[OPTIONS]\nFLOW_UNITS CMS\n[CONDUTS]\n", swmm_coupling_interval=interval)
    assert isinstance(result, validation.ValidationResult)


@pytest.mark.contract("swmm-surcharge-method-refusal")
@pytest.mark.parametrize(
    "options",
    [
        "[OPTIONS]\nsurcharge_method slot ; chosen by hand\n",
        "[OPTIONS]\nSURCHARGE_METHOD EXTRAN\n[OPTIONS]\nSURCHARGE_METHOD SLOT\n",
    ],
)
def test_preflight_and_resolver_read_slot_the_way_swmm_does(tmp_path, options) -> None:
    cfg = SimpleNamespace(swmm_surcharge_method="auto", swmm_coupling_interval=4)
    with pytest.raises(ConfigurationError):
        resolved_coupled_surcharge_method(cfg, options)
    result = _preflight(tmp_path, options, swmm_coupling_interval=4)
    assert [e.field for e in result.errors] == ["analysis.swmm_surcharge_method"]


@pytest.mark.contract("swmm-shaft-water-balance")
def test_shaft_water_of_a_decoded_trace_file_uses_the_used_area_minus_the_new_area(tmp_path) -> None:
    """The reader's own field names and record layout, so a renamed or shifted trace field cannot pass."""

    def node(branch, flags, depth_old, depth_new, area, new_area):
        values = [0.0] * 18
        values[3], values[6], values[7], values[8] = depth_old, depth_new, area, new_area
        return struct.pack("<ii18d", branch, flags, *values)

    steps = [
        (node(0, 0x01, 1.0, 1.5, 12.0, 2.0), node(1, 0x00, 1.0, 9.0, 12.0, 2.0)),
        (node(0, 0x04, 1.5, 1.25, 12.0, 4.0), node(0, 0x02, 1.0, 9.0, 12.0, 2.0)),
    ]
    binary = tmp_path / "swmm_node_trace.bin"
    binary.write_bytes(
        struct.pack("<iiii", MAGIC_SWMM_NODE_TRACE, 1, 8, 2)
        + b"".join(struct.pack("<ddii", float(k), 1.0, 1, 0) + a + b for k, (a, b) in enumerate(steps))
    )
    names = tmp_path / "swmm_node_trace.nodes"
    names.write_text("J1\nJ2\n")

    node_ids, shaft = shaft_water_by_node(read_swmm_node_trace(binary, names))

    assert node_ids == ("J1", "J2")
    # J1: 10 ft2 * 0.5 ft + 8 ft2 * -0.25 ft. J2: one full-pipe step and one ponded step, so nothing.
    np.testing.assert_allclose(shaft, [3.0 * FT3_TO_M3_FACTOR, 0.0])
