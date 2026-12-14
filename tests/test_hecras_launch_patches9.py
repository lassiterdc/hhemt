"""Ninth set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the confluence junction made for
an outfall that receives several conduits takes a fixed base area, because a larger one makes the solver stop with
"Pipe Flow Solution went unstable" at the first time step.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from hhemt.adapters import _hecras_pipe as hp
from tests.test_hecras_launch_patches6 import _two_into_one_outfall


@pytest.mark.parametrize("other_area", [0.5, 2.0, 50.0])
def test_the_confluence_junction_takes_the_constant_whatever_the_other_nodes_areas_are(other_area):
    network = _two_into_one_outfall()
    network = replace(network, nodes=tuple(replace(n, base_area_m2=other_area) for n in network.nodes))
    split = hp._split_outfall_confluences(network)
    assert split.node("O_confl").base_area_m2 == hp.OUTFALL_CONFLUENCE_BASE_AREA_M2 == 1.167
    # Every other node keeps its own area.
    assert {n.base_area_m2 for n in split.nodes if n.name != "O_confl"} == {other_area}
