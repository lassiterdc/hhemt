"""Plot/export/render rules declare walltime as the `runtime` resource.

snakemake-executor-plugin-slurm reads ONLY `runtime` to build `sbatch -t`; a rule
declaring `time_min=` is submitted with `-t 1` and times out. Four Rivanna plot jobs
did exactly that. These tests pin the declaration on every registry template, the
bundle render rule, and every plot/export/render rule block of the generator-pinned
golden Snakefiles (byte-identity tests keep those goldens equal to real emission).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hhemt.bundle.snakefile_generator import _RENDER_REPORT_RESOURCES_YAML
from hhemt.report_renderers._reporting_sets import REPORTING_SETS

_GOLDENS = sorted((Path(__file__).parent / "fixtures").glob("**/*.Snakefile*"))
_RULE_RE = re.compile(r"^rule (\w+):\n(.*?)(?=^rule |\Z)", re.M | re.S)
_TARGET_PREFIXES = ("plot_", "export_", "render_")


def _registry_resources() -> list[tuple[str, str]]:
    return [
        (f"{set_name}/{tpl.rule_name}", tpl.resources_yaml)
        for set_name, rs in REPORTING_SETS.items()
        for sel in rs.renderer_selection
        for tpl in sel.rule_spec_template
    ]


@pytest.mark.parametrize("label,resources", _registry_resources())
def test_registry_template_declares_runtime_not_time_min(label, resources):
    assert re.search(r"\bruntime=\d+", resources), f"{label}: no runtime= in {resources!r}"
    assert not re.search(r"\btime_min\b", resources), f"{label}: bare time_min in {resources!r}"


def test_bundle_render_rule_declares_runtime_not_time_min():
    assert re.search(r"\bruntime=\d+", _RENDER_REPORT_RESOURCES_YAML)
    assert not re.search(r"\btime_min\b", _RENDER_REPORT_RESOURCES_YAML)


def test_golden_fixture_set_is_nonempty():
    assert _GOLDENS, "no golden Snakefiles found; the block scan below would be vacuous"


@pytest.mark.parametrize("path", _GOLDENS, ids=lambda p: p.name)
def test_every_plot_export_render_rule_block_carries_runtime(path):
    blocks = [(n, b) for n, b in _RULE_RE.findall(path.read_text()) if n.startswith(_TARGET_PREFIXES)]
    for name, body in blocks:
        assert re.search(r"\bruntime=\d+", body), f"{path.name}:{name} has no runtime= resource"
        assert not re.search(r"\btime_min\b", body), f"{path.name}:{name} declares bare time_min"
