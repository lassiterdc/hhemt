"""Chunk 2a.1 review probes (DR-6, DR-9): the cutover off ``runoff_source_name`` and the selection reader."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from hhemt import runoff

SRC = Path(__file__).resolve().parent.parent / "src" / "hhemt"


def test_neither_the_module_attribute_nor_the_name_reader_survives_under_src() -> None:
    assert not hasattr(runoff, "runoff_source_name")
    pattern = re.compile(r"\bRUNOFF_SOURCE\b|\brunoff_source_name\b")
    offenders = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_a_config_stating_no_selection_reads_as_swmm_hydrographs_and_a_stated_one_wins() -> None:
    assert runoff.selected_runoff_source(SimpleNamespace()) == "swmm_hydrographs"
    assert runoff.selected_runoff_source(SimpleNamespace(runoff_source="rain_on_grid")) == "rain_on_grid"
