"""Review test of the solver pin: a container run at the pinned commit is admitted by every guard of the cfg writer.

LOCAL-WORKSTATION-SAFE: nothing here compiles or runs a solver.
"""

from __future__ import annotations

import pytest

from hhemt.triton_cfg import SOLVER_OPTIONS
from tests.fixtures._triton_source_cache import TRITON_PIN
from tests.test_solver_option_keys import _VALUES, _scenario

pytestmark = pytest.mark.contract("solver-pin-registration")


def test_a_container_run_at_the_pin_passes_every_cfg_guard_with_each_readable_option_set(tmp_path, monkeypatch):
    """Property: the coupled cfg of a container run at the pin is written, with no guard stubbed.

    Plausible wrong implementation: the pin listed for the option keys and left out of the coupling-node set, so the
    later guard of the same writer refuses the run.
    """
    readable = [o for o in SOLVER_OPTIONS if TRITON_PIN in o.container_shas]
    build = {"environment": "container", "branch_key": TRITON_PIN, "recorded_sha": TRITON_PIN}
    scen, cfg = _scenario(tmp_path, monkeypatch, readable[0].field, **build)
    for option in readable[1:]:
        setattr(scen._analysis.cfg_analysis, option.field, _VALUES.get(option.field, True))
    scen._generate_TRITON_SWMM_cfg()
    text = cfg.read_text()
    assert [o.key for o in readable if f"{o.key}=" not in text] == []
