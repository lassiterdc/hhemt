"""Fourth set of Rivanna launch patches of the Norfolk HEC-RAS ensemble, upstreamed: the measured pipe-node boundary
location form and the memory floor of a HEC-RAS simulation job.

Every check runs on stand-ins; no Wine, image or solver runs.
"""

from __future__ import annotations

import re

from hhemt.adapters.hecras2dpipe import _pipe_node_location
from hhemt.workflow import HECRAS_MIN_SIM_MEM_MB

_GEN_KWARGS = dict(process_system_level_inputs=True, prepare_scenarios=True, process_timeseries=True)


def test_a_pipe_node_location_is_the_measured_form():
    line = _pipe_node_location("Davis", "O13-SDS03")
    fields = line.removeprefix("Boundary Location=").split(",")
    assert [len(f) for f in fields] == [16, 16, 8, 8, 16, 16, 16, 32, 32]
    assert all(not f.strip() for f in fields[:8])  # seven blank leading fields and the blank BC Line field
    assert fields[8] == f"{'Davis [O13-SDS03]':32}"


def test_a_one_thread_hecras_rule_requests_at_least_the_memory_floor(synth_multi_sim_builder, monkeypatch):
    analysis = synth_multi_sim_builder
    cfg = analysis.cfg_analysis
    monkeypatch.setattr(cfg, "adapter_keys", ["hecras2d"])
    monkeypatch.setattr(cfg, "hecras_threads", 1)
    monkeypatch.setattr(cfg, "mem_gb_per_cpu", 2)
    sf = analysis._workflow_builder.generate_snakefile_content(**_GEN_KWARGS)
    header = re.search(r"^rule run_hecras2d:", sf, flags=re.MULTILINE)
    assert header
    block = sf[header.end() :]
    nxt = re.search(r"^rule ", block, flags=re.MULTILINE)
    block = block[: nxt.start()] if nxt else block
    (mem,) = re.findall(r"mem_mb\s*=\s*(\d+)", block)
    assert int(mem) >= HECRAS_MIN_SIM_MEM_MB
