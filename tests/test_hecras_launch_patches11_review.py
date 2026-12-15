"""Reviewer check of the pipe base-area ratio rule on the Norfolk numbers (S1 lowered, others kept)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from hhemt.adapters import _hecras_pipe as hp

ROOT = Path(__file__).resolve().parents[1]


def _net(areas, pairs):
    nodes = tuple(hp.PipeNode(n, "S", "junction", "Junction", "None", 1, 1, 0.0, a, 0.0, 0.0) for n, a in areas.items())
    conduits = tuple(
        hp.PipeConduit(
            f"c{i}", "S", u, d, "Normal", 5.6, 5.6, "Ellipse", 1.0, 1.5, 0.013, 0, 0, 0, 0, 0, 0, 0, 0, False
        )
        for i, (u, d) in enumerate(pairs)
    )
    return hp.PipeNetwork(nodes=nodes, conduits=conduits)


def test_norfolk_numbers_lower_only_s1():
    small = 3.344509
    areas = {"S1": 10143.68, "A": small, "F134155": 1041.0, "B": 1041.0 / 311, "T66": 868.0, "C": 868.0 / 259}
    out = hp._cap_base_area_ratio(_net(areas, [("S1", "A"), ("F134155", "B"), ("T66", "C")]))
    got = {n.name: n.base_area_m2 for n in out.nodes}
    assert got["S1"] == pytest.approx(300.0, rel=0.01)
    assert {k: got[k] for k in areas if k != "S1"} == {k: v for k, v in areas.items() if k != "S1"}
    assert 311 < hp.PIPE_BASE_AREA_RATIO_LIMIT and 259 < hp.PIPE_BASE_AREA_RATIO_LIMIT < 10143.68 / small


def test_measurement_record_digest_matches_prepare_script():
    rec = json.loads((ROOT / "tests/fixtures/hecras/pipe_measurement_record.json").read_text())["preparation_script"]
    assert hashlib.sha256((ROOT / rec["path"]).read_bytes()).hexdigest() == rec["sha256"]
