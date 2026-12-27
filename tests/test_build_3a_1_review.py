"""Reviewer instruments for chunk 3a.1 (the golden tier, DR-10 tier 1, AC-2.4).

The coder's module proves the comparison fails on ONE perturbed tree cell. These instruments ask what the
comparison could still be comparing the wrong object of: a base side that is not the measurement commit, a
per-scenario tier it never perturbs, a dropped store or node, a changed coordinate or dtype, and a population
that shrank. They reuse the coder's module-scoped ``golden_tier`` fixture (one driver process per tree), so
no solver is compiled or run.
"""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.test_golden_tier_equality import PRODUCING_COORDS, _differences, _producing_stamp, golden_tier  # noqa: F401
from tests.test_launch_command_check_roles import BASE_COMMIT

pytestmark = pytest.mark.contract("golden-tier-comparison-sensitivity")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _first_numeric(payload: dict, tier: str) -> tuple[str, str]:
    """The first (key, variable) of ``tier`` holding a finite numeric array."""
    for key in sorted(payload[tier]):
        dataset = payload[tier][key]
        for name in sorted(dataset.data_vars):
            values = dataset[name].values
            if np.issubdtype(values.dtype, np.number) and np.isfinite(values.astype("float64")).any():
                return key, name
    raise AssertionError(f"no numeric array in the {tier} tier")


def test_the_two_sides_are_the_measurement_commit_and_this_tree(golden_tier):  # noqa: F811
    """The base side must be the 76e0fe3f tree and the head side this chunk tree, and they must differ.

    The coder's test checks each side's stamp against that side's OWN reported sha only, so a base worktree that
    materialized the head (or any other commit) would agree with itself and pass.
    """
    base, head, _ = golden_tier
    head_sha = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert base["sha"] == BASE_COMMIT, (base["sha"], BASE_COMMIT)
    assert head["sha"] == head_sha, (head["sha"], head_sha)
    assert base["sha"] != head["sha"]
    base_stamp, _ = _producing_stamp(base)
    head_stamp, _ = _producing_stamp(head)
    assert base_stamp != head_stamp
    assert BASE_COMMIT.startswith(base_stamp)
    assert head_sha.startswith(head_stamp)


def test_the_population_is_the_measured_one_on_both_sides(golden_tier):  # noqa: F811
    """A shrunken population would let the equality pass over less; pin what the coder measured."""
    base, head, event_ids = golden_tier
    for side in (base, head):
        assert len(side["stores"]) == 51
        assert len(side["tree"]) == 22
        total = sum(len(ds.data_vars) + len(ds.coords) for tier in ("stores", "tree") for ds in side[tier].values())
        assert total >= 2482
        for prefix, expected in (("TRITONSWMM_", 8), ("SWMM_only_", 5), ("TRITON_only_", 4)):
            for event_id in event_ids:
                found = [k for k in side["stores"] if f"sims/{event_id}/processed/{prefix}" in k]
                assert len(found) == expected, (event_id, prefix, sorted(found))


def test_a_perturbed_per_scenario_array_is_detected(golden_tier):  # noqa: F811
    """The coder perturbed a TREE cell only; the per-scenario tier must be equally sensitive."""
    base, head, _ = golden_tier
    perturbed = copy.deepcopy(head)
    key, name = _first_numeric(perturbed, "stores")
    values = perturbed["stores"][key][name].values
    values.flat[np.flatnonzero(np.isfinite(values.astype("float64")).ravel())[0]] += 1
    problems = _differences(base, perturbed)
    assert len(problems) == 1, problems
    assert key in problems[0] and name in problems[0]


def test_a_dropped_store_and_a_dropped_node_are_detected(golden_tier):  # noqa: F811
    """An arm that wrote nothing at one side is a difference, not an agreement."""
    base, head, _ = golden_tier
    for tier in ("stores", "tree"):
        dropped = copy.deepcopy(head)
        key = sorted(dropped[tier])[0]
        del dropped[tier][key]
        problems = _differences(base, dropped)
        assert any(key in p and "exists at the base and not at the head" in p for p in problems), problems


def test_a_changed_coordinate_and_a_changed_dtype_are_detected(golden_tier):  # noqa: F811
    """The comparison must read coordinates and dtypes, not only the values of data variables."""
    base, head, _ = golden_tier
    key, name = _first_numeric(head, "stores")

    retyped = copy.deepcopy(head)
    retyped["stores"][key][name] = retyped["stores"][key][name].astype("float32")
    problems = _differences(base, retyped)
    assert any(key in p and name in p and "dtype_match=False" in p for p in problems), problems

    shifted = copy.deepcopy(head)
    dataset = shifted["stores"][key]
    dim = next(d for d in dataset[name].dims if d in dataset.coords and np.issubdtype(dataset[d].dtype, np.number))
    shifted["stores"][key] = dataset.assign_coords({dim: dataset[dim] + 1})
    problems = _differences(base, shifted)
    assert any(key in p and "coord_match=False" in p for p in problems), problems


def test_only_the_two_producing_coordinates_are_excluded(golden_tier):  # noqa: F811
    """Changing any OTHER coordinate-free scalar must show; changing a producing coordinate must not."""
    base, head, _ = golden_tier
    assert PRODUCING_COORDS == ("hhemt_producing_sha", "hhemt_producing_version")
    renamed = copy.deepcopy(head)
    touched = 0
    for tier in ("stores", "tree"):
        for key, dataset in renamed[tier].items():
            for coord in PRODUCING_COORDS:
                if coord in dataset.coords:
                    changed = np.char.add(dataset[coord].values.astype(str), "x")
                    dataset = dataset.assign_coords({coord: dataset[coord].copy(data=changed)})
                    touched += 1
            renamed[tier][key] = dataset
    assert touched, "no producing coordinate to alter"
    assert _differences(base, renamed) == _differences(base, head)
