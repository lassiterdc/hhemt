"""Chunk 2a.2 review probes (DR-7): ``RainOnGridRunoff`` is the source the ``rain_on_grid`` selection reaches."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

from hhemt import runoff


def _scenario(enabled):
    return SimpleNamespace(
        _system=SimpleNamespace(
            cfg_system=SimpleNamespace(toggle_use_swmm_for_hydrology=False), enabled_adapter_keys=enabled
        ),
        _analysis=SimpleNamespace(cfg_analysis=SimpleNamespace(runoff_source="rain_on_grid")),
    )


def test_triton_and_tritonswmm_under_rain_on_grid_run_one_rain_on_grid_source_even_with_swmm_hydrology_off() -> None:
    sources = runoff.runoff_sources_for(_scenario(("triton", "tritonswmm")))
    assert [type(source) for source in sources] == [runoff.RainOnGridRunoff]


def test_the_source_runs_no_model_and_satisfies_the_runoff_source_protocol() -> None:
    source = runoff.RainOnGridRunoff(_scenario(("triton",)))
    assert isinstance(source, runoff.RunoffSource)
    # Inspected, not called: the source's run stage holds no statement but its docstring, so no model can run.
    body = inspect.getsource(runoff.RainOnGridRunoff.__dict__["run"])
    tree = ast.parse(textwrap.dedent(body)).body[0]
    assert [type(node) for node in tree.body] == [ast.Expr]
    assert isinstance(tree.body[0].value, ast.Constant)
