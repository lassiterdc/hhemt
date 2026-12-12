"""Reviewer test: a DSP2 step-diag Dataset must clear the consolidation vocabulary gate.

Consolidation refuses any data variable a group's vocabulary does not name (``_refuse_unknown_variables``); the
vocabulary of ``tritonswmm/coupling_diagnostics/*`` is the CF tables plus the tritonswmm adapter's extension. A
``swmm_substep=1`` run writes DSP2, whose three added variables must therefore be in that extension, or the
analysis consolidation raises ProcessingError after the solver has spent its allocation.
"""

from __future__ import annotations

import struct

from hhemt.adapters import registry
from hhemt.cf_conventions import known_variable_names
from hhemt.coupling_diagnostics import read_swmm_step_diag


def test_every_variable_a_dsp2_file_decodes_is_in_the_group_vocabulary(tmp_path):
    path = tmp_path / "swmm_step_diag.bin"
    record = struct.pack("<ddiidddiid", 10.0, 0.5, 6, 0, 1.0, -1.0, 7.0, 3, 0, 10.0)
    path.write_bytes(struct.pack("<iiii", 0x44535032, 1, 8, 0) + record)
    ds = read_swmm_step_diag(path)
    owner = registry.owner_of_group("tritonswmm/coupling_diagnostics/swmm_step")
    assert owner is not None
    unknown = sorted(str(n) for n in ds.data_vars if str(n) not in known_variable_names(owner))
    assert unknown == []
