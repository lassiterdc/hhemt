"""Reviewer gap for chunk 1k.1: the flattened master (ensemble/sensitivity) Snakefile is the second HEC-RAS resource
site; the coder's test pins only the single-analysis rule."""

from __future__ import annotations

import re

from hhemt.workflow import HECRAS_MIN_SIM_MEM_MB

_GEN_KWARGS = dict(process_system_level_inputs=True, prepare_scenarios=True, process_timeseries=True)


def test_a_master_snakefile_hecras_member_rule_requests_at_least_the_memory_floor(
    synth_sensitivity_builder, monkeypatch
):
    sensitivity = synth_sensitivity_builder.sensitivity
    for member in sensitivity.members.values():
        monkeypatch.setattr(member.cfg_analysis, "adapter_keys", ["hecras2d"])
        monkeypatch.setattr(member.cfg_analysis, "hecras_threads", 1)
        monkeypatch.setattr(member.cfg_analysis, "mem_gb_per_cpu", 2)
    monkeypatch.setattr(type(sensitivity.class_table), "head_keys", lambda self, member_id: ("hecras2d",))
    sf = sensitivity._workflow_builder.generate_master_snakefile_content(**_GEN_KWARGS)
    blocks = re.findall(r"^rule simulation_hecras2d_member_\w+:.*?(?=^rule )", sf, flags=re.MULTILINE | re.DOTALL)
    assert blocks
    for block in blocks:
        (mem,) = re.findall(r"mem_mb\s*=\s*(\d+)", block)
        assert int(mem) >= HECRAS_MIN_SIM_MEM_MB, block
