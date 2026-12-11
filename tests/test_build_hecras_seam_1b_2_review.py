"""Chunk 1b.2: the stage-tuple compose-launch act and the stage-indexed judge-completion act (DR-1, DR-12)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hhemt.adapters import base

SRC = Path(__file__).resolve().parents[1] / "src" / "hhemt"


def _stage(name: str) -> base.LaunchStage:
    return base.LaunchStage(name=name, executable="x")


def test_launch_description_is_gone_from_the_source_tree() -> None:
    """DR-1's clean cutover: the type, its export and every mention are deleted, with no alias."""
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if re.search(r"LaunchDescription", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
    assert not hasattr(base, "LaunchDescription")


@pytest.mark.parametrize(
    "chain",
    [(), [_stage("a")], (_stage("a"), "b"), (_stage("a"), _stage("a"))],
    ids=["empty", "list", "non-stage-member", "repeated-name"],
)
def test_validate_stage_chain_refuses_a_malformed_chain(chain) -> None:
    with pytest.raises(ValueError, match="launch chain"):
        base.validate_stage_chain(chain)


def test_the_protocol_signatures_carry_the_stage_tuple_and_the_stage_index() -> None:
    hints = base.SolverAdapter.compose_launch.__annotations__
    assert hints["return"] == "tuple[LaunchStage, ...]"
    assert tuple(base.SolverAdapter.judge_completion.__annotations__) == ("run", "stage", "return")
