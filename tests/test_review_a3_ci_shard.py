"""The shard option partitions the fast tier and records the bare ids the unsharded collection prints.

Problem this file pins. `tests/jobs.yml`'s fast command runs the fast tier across slices, each selecting the test
files whose stable hash falls in its residue class (`--ci-shard K/N`, `tests/conftest.py`). Two failures are silent:
a shard key that differs between processes leaves some file in no shard, and a recorded id carrying an xdist group
suffix disagrees with `pytest --collect-only -q` output, which has none. Nothing red names either, so both are pinned
by running the option over a toy tree in subprocess mode. No solver runs.
"""

from __future__ import annotations

import itertools
import os
import re
import textwrap
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.contract("ci-shard-partition")

_REPO = Path(__file__).resolve().parents[1]

_FILE_COUNT = 24
_SHARD_COUNT = 3

_TOY_FILE = textwrap.dedent(
    """
    import pytest


    def test_plain():
        pass


    @pytest.mark.parametrize("value", [1, 2])
    def test_param(value):
        pass


    @pytest.mark.xdist_group("toy_group")
    def test_grouped():
        pass
    """
)

# The toy conftest takes the REAL hooks from tests/conftest.py, so what runs here is the production option.
_TOY_CONFTEST = "from tests.conftest import pytest_addoption, pytest_configure  # noqa: F401\n"

_NODE_ID = re.compile(r"^\S+\.py::.*$")


@pytest.fixture
def toy(pytester, monkeypatch):
    """A toy tree of 24 files (residue split 4, 7, 13 for N = 3, so no shard is empty) under the production hooks."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(_REPO), str(_REPO / "src")]))
    monkeypatch.delenv("HHEMT_COMPILE_VENUE", raising=False)
    pytester.makeconftest(_TOY_CONFTEST)
    for index in range(_FILE_COUNT):
        pytester.makepyfile(**{f"test_toy_{index}": _TOY_FILE})
    return pytester


def _collect(toy, monkeypatch, *args, seed: str = "0") -> list[str]:
    """Node ids printed by `--collect-only -q` under PYTHONHASHSEED=seed."""
    monkeypatch.setenv("PYTHONHASHSEED", seed)
    result = toy.runpytest_subprocess("--collect-only", "-q", "-p", "no:cacheprovider", *args)
    assert result.ret == 0, "\n".join(result.outlines + result.errlines)
    return [line for line in result.outlines if _NODE_ID.match(line)]


def _recorded(toy, monkeypatch, shard: str, seed: str, *extra: str) -> list[str]:
    path = toy.path / f"record_{shard.replace('/', '_')}_{seed}.txt"
    monkeypatch.setenv("PYTHONHASHSEED", seed)
    result = toy.runpytest_subprocess(
        "--collect-only", "-q", "-p", "no:cacheprovider", "--ci-shard", shard, f"--ci-shard-record={path}", *extra
    )
    assert result.ret == 0, "\n".join(result.outlines + result.errlines)
    return path.read_text(encoding="utf-8").splitlines()


def test_every_shard_selection_partitions_the_unsharded_collection_under_different_hash_seeds(toy, monkeypatch):
    """Property: running `--ci-shard K/N` for K = 1..N, EACH under a different PYTHONHASHSEED, yields pairwise-disjoint
    selections whose union is the unsharded collection, every file lying wholly in one shard, no shard empty.

    Class: NEW CAPABILITY. Plausible wrong implementation: the built-in `hash(file)` for the key. It is stable inside
    one process and differs between processes, so shards started under different seeds disagree about which files are
    theirs and the partition fails (red under it: seeds 0, 1, 2 give three unrelated residue maps).
    Input class: a toy tree of 24 files x 4 test ids (plain, two parametrized, one xdist_group), N = 3.
    Why required: the shards run as separate processes; a key that is not process-independent puts some file in no
    shard, and every shard is green.
    What kills it: replacing `hashlib.sha256` in `_ci_shard_residue` by `hash()`; or `K` instead of `K % N` as the
    residue (K = N then selects nothing).
    Second correct implementation: `zlib.crc32` or `hashlib.md5` of the path, or LPT assignment by measured duration
    held as a deterministic table; every one is a partition independent of the process, and none is read here.
    The hash seeds are three distinct values, so a mutated key would have to land every file in exactly one shard by
    chance three independent times.
    """
    unsharded = _collect(toy, monkeypatch)
    assert len(unsharded) == _FILE_COUNT * 4, unsharded
    seeds = {1: "11", 2: "222", 3: "3333"}
    shards = {k: _recorded(toy, monkeypatch, f"{k}/{_SHARD_COUNT}", seeds[k]) for k in range(1, _SHARD_COUNT + 1)}
    flat = [i for ids in shards.values() for i in ids]
    assert len(flat) == len(set(flat)), "a node id is in more than one shard"
    assert sorted(flat) == sorted(unsharded), "the union of the shards is not the unsharded collection"
    # Must-fire control for the partition equality: a shard selection that is the whole tree would also satisfy a
    # union check, so the property that varies here is that the work is actually divided.
    assert all(shards.values()), {k: len(v) for k, v in shards.items()}
    assert all(len(ids) < len(unsharded) for ids in shards.values())
    files_by_shard = {k: {i.partition("::")[0] for i in ids} for k, ids in shards.items()}
    for first, second in itertools.combinations(files_by_shard, 2):
        assert not files_by_shard[first] & files_by_shard[second], f"a file is split across shards {first} and {second}"


def test_a_shard_selection_does_not_depend_on_the_hash_seed(toy, monkeypatch):
    """Property: one `--ci-shard K/N` selects the same ids under two different PYTHONHASHSEED values.

    Class: NEW CAPABILITY. Plausible wrong implementation: built-in `hash()` (red under it: the two runs select
    different files). This is the same property as the partition test seen from one shard, so a failure here
    localises the cause to the key.
    Input class: K = 2 of 3, seeds 5 and 6.
    Second correct implementation: any process-independent digest.
    """
    first = _recorded(toy, monkeypatch, f"2/{_SHARD_COUNT}", "5")
    second = _recorded(toy, monkeypatch, f"2/{_SHARD_COUNT}", "6")
    assert first and first == second


def test_one_shard_of_one_selects_everything_and_the_option_alone_records_without_deselecting(toy, monkeypatch):
    """Property: `--ci-shard 1/1` selects the whole collection (K = N owns residue 0 and N = 1 has one residue), and
    `--ci-shard-record` without `--ci-shard` records the whole collection and deselects nothing.

    Class: NEW CAPABILITY. Plausible wrong implementation: residue `K` instead of `K % N`, which selects nothing for
    `1/1` (residue 1 of a modulus 1 never occurs) and for `N/N` in general.
    Input class: the two degenerate configurations, differently positioned from the 3-way split.
    Why required: the label scheme is 1..N, so `N/N` is the label the off-by-one drops; the check command's partition
    check would report its files missing, but only after a full run.
    Second correct implementation: 0-based labels would change the CLI contract and are not second-correct here.
    """
    unsharded = _collect(toy, monkeypatch)
    assert sorted(_recorded(toy, monkeypatch, "1/1", "0")) == sorted(unsharded)
    path = toy.path / "record_only.txt"
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    result = toy.runpytest_subprocess("--collect-only", "-q", "-p", "no:cacheprovider", f"--ci-shard-record={path}")
    assert result.ret == 0
    assert sorted(path.read_text(encoding="utf-8").splitlines()) == sorted(unsharded)


@pytest.mark.parametrize("value", ["0/3", "4/3", "a/b", "3", "1/0", "1/2/3", "-1/3", ""])
def test_a_malformed_shard_value_is_a_usage_error(toy, monkeypatch, value):
    """Property: every `--ci-shard` value outside `K/N` with integers and 1 <= K <= N exits with pytest's usage code 4
    and selects and runs nothing.

    Class: NEW CAPABILITY. Plausible wrong implementation: a parser that accepts `0/3` or `4/3` (residue arithmetic
    then wraps the value into a valid shard and the run silently covers the wrong files), or raises a raw ValueError
    (exit 1, indistinguishable from a test failure).
    Input class: out-of-range, non-numeric, missing-slash, zero-denominator, extra-slash, negative and empty values.
    Why required: the check command passes the value from its slice loop; a typo there must fail the shard, not skew it.
    What kills it: relaxing the range check or the digit check in `_parse_ci_shard`.
    Second correct implementation: argparse `choices`, or a click-style callback; the exit code is the contract.
    """
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    result = toy.runpytest_subprocess("--collect-only", "-q", "-p", "no:cacheprovider", f"--ci-shard={value}")
    assert result.ret == 4, (value, result.ret, result.errlines)


def test_under_xdist_loadgroup_the_recorded_ids_are_the_bare_ids_the_unsharded_collection_prints(toy, monkeypatch):
    """Property: with `-n 2 --dist loadgroup` and an `xdist_group` marker, the recorded ids of a shard equal that
    shard's ids from a non-xdist collection, none carrying an `@group` suffix.

    Class: REGRESSION against the coder's measured first version, which keyed a dict by the item and recorded
    `test_f5.py::test_a@grp1` (pytest-xdist rewrites the node id after the hook that recorded it). Plausible wrong
    implementation: reading `item.nodeid` in `pytest_collection_finish` without capturing it earlier; red under it.
    Input class: a tree with grouped tests run under real xdist workers (differently positioned from the
    single-process partition test: the id is rewritten by a second plugin between the two hooks).
    Why required: the check command compares recorded ids with `pytest --collect-only -q` output, which has no suffix;
    a suffix makes every grouped test missing and extra at once.
    What kills it: removing the `tryfirst` marker or the `item.stash` capture in `_CiShardPlugin`.
    Second correct implementation: recording in a `tryfirst` `pytest_collection_modifyitems` instead of
    `pytest_collection_finish`; only the recorded file is read. Under pytest 9.2 xdist no longer writes a suffix at
    all (see the knowledge doc on the 9.2.0 node id), and this test passes there for the stronger reason.
    """
    pytest.importorskip("xdist")
    expected = sorted(_recorded(toy, monkeypatch, f"2/{_SHARD_COUNT}", "0"))
    assert expected
    path = toy.path / "record_xdist.txt"
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    result = toy.runpytest_subprocess(
        "-p",
        "no:cacheprovider",
        "-n",
        "2",
        "--dist",
        "loadgroup",
        "--ci-shard",
        f"2/{_SHARD_COUNT}",
        f"--ci-shard-record={path}",
    )
    assert result.ret == 0, "\n".join(result.outlines + result.errlines)
    recorded = path.read_text(encoding="utf-8").splitlines()
    assert not [i for i in recorded if "@" in i], [i for i in recorded if "@" in i]
    assert sorted(recorded) == expected
