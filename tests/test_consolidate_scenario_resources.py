"""The ``consolidate_scenario`` rule takes its memory and time from the analysis config (DR-9, AC-D1-1).

With ``toggle_consolidate_timeseries`` on, the per-scenario rule writes its own event's region of every
series group, and the request it was submitted with was two hardcoded literals (16384 MB, 120 min).
Both are now analysis-config fields whose defaults reproduce the literals. The resource block is the real
``SnakemakeWorkflowBuilder._build_resource_block`` on a builder made without ``__init__``, so the asserted
``runtime=`` and ``mem_mb=`` are the numbers a job would be submitted with. No analysis is built and no
Snakemake process starts.
"""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from hhemt.config.analysis import analysis_config
from hhemt.workflow import SnakemakeWorkflowBuilder

_MEM = "hpc_mem_allocation_for_scenario_consolidation_mb"
_RUNTIME = "hpc_runtime_min_for_scenario_consolidation"


def _resources(**overrides) -> tuple[int, int, int]:
    """(runtime, mem_mb, cpus) the real builder emits for ``consolidate_scenario`` under ``overrides``."""
    builder = object.__new__(SnakemakeWorkflowBuilder)
    builder.cfg_hpc_system = None
    builder.cfg_analysis = analysis_config.model_construct(
        multi_sim_run_method="local",
        hpc_setup_and_analysis_processing_partition="a-partition",
        **overrides,
    )
    block = builder._consolidate_scenario_resources()
    runtime = int(re.search(r"runtime=(\d+)", block).group(1))
    mem = int(re.search(r"mem_mb=(\d+)", block).group(1))
    cpus = int(re.search(r"cpus_per_task=(\d+)", block).group(1))
    return runtime, mem, cpus


def test_configured_values_reach_the_rule_when_timeseries_consolidation_is_on():
    assert _resources(toggle_consolidate_timeseries=True, **{_MEM: 24576, _RUNTIME: 180}) == (180, 24576, 4)


def test_unset_fields_reproduce_the_old_literals():
    assert _resources(toggle_consolidate_timeseries=True) == (120, 16384, 4)


def test_off_branch_ignores_the_fields():
    assert _resources(toggle_consolidate_timeseries=False, **{_MEM: 24576, _RUNTIME: 180}) == (10, 2048, 1)


@pytest.mark.parametrize("field", [_MEM, _RUNTIME])
def test_non_positive_values_are_refused(field):
    with pytest.raises(ValidationError):
        analysis_config.model_validate({field: 0})
