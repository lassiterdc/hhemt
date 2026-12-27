"""The edges of the incomplete-solve reason: which stages and adapters give one, and what the solver text says."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhemt.adapters import registry
from hhemt.adapters.base import incomplete_reason_of

pytestmark = pytest.mark.contract("hecras-published-result")

KEY = "hecras2d"


def _run(tmp_path):
    return SimpleNamespace(
        _scenario=SimpleNamespace(scen_paths=SimpleNamespace(sim_folder=tmp_path / "sim")),
        _analysis_level_model_logfile=lambda key: tmp_path / "model.log",
    )


def test_the_preparation_stage_and_adapters_without_the_read_give_no_reason(tmp_path):
    run = _run(tmp_path)

    assert incomplete_reason_of(registry.get(KEY), run, 0) is None
    assert incomplete_reason_of(object(), run, 1) is None


def test_the_last_instability_line_of_an_appended_log_is_quoted(tmp_path):
    (tmp_path / "model.log").write_text(
        "Pipe Flow Solution went unstable in system: First\n2D Solution went unstable in system: Second\n"
    )

    reason = incomplete_reason_of(registry.get(KEY), _run(tmp_path), 1).text

    assert "Second" in reason
    assert "First" not in reason


def test_a_finish_line_with_nothing_published_is_reported_as_a_non_zero_exit(tmp_path):
    (tmp_path / "model.log").write_text("Finished Unsteady Flow Simulation\n")

    assert "exited non-zero" in incomplete_reason_of(registry.get(KEY), _run(tmp_path), 1).text
