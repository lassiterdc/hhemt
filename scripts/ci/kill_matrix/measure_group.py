"""Measure one new group of simulation-list nodes for the survivor rule (run on a cluster node, no solver involved).

A node added to tests/simulation_list.txt needs a survivor verdict. This measures a group of such nodes against each
other with the reading of the committed record: the call-phase reach of each listed test body (every src/hhemt file the
body calls), at most 10 mutants per file, no type gate, uniform seconds. The mutants of one group are never run against
another group's nodes. Steps, each a subcommand, over a clean checkout ROOT with NODES holding one node id per line:

    reach   ROOT NODES WORK              footprints of the unmutated nodes (a kill-matrix run with no mutant)
    mutants ROOT WORK SHARDS             mutants of the call-phase reach, split into SHARDS files
    run     ROOT NODES WORK SHARD        kill-matrix over one shard
    fold    WORK KEY TREE OUT            the group's result, for build_survivor_record.py --add-group

``reach``, ``run`` and ``fold`` need pytest-admission; ``mutants`` also needs mutmut and libcst.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CAP_PER_FILE = 10


def _nodes(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _matrix(root: Path, nodes: list[str], mutants: list[dict], work: Path, name: str) -> None:
    from pytest_admission.killmatrix import Mutant, run_matrix

    result = run_matrix(
        root,
        [Mutant(**m) for m in mutants],
        package="hhemt",
        type_check=["true"],
        attributed_seconds=dict.fromkeys(nodes, 1.0),
        cache_path=work / f"pairs_{name}.sqlite",
        selectors=nodes,
    )
    (work / f"matrix_{name}.json").write_text(json.dumps(result), encoding="utf-8")


def reach(args: argparse.Namespace) -> None:
    _matrix(args.root, _nodes(args.nodes), [], args.work, "reach")


def mutants(args: argparse.Namespace) -> None:
    from gen_mutants import mutants_for

    footprints = json.loads((args.work / "matrix_reach.json").read_text())["footprints"]
    called: dict[str, set[int]] = {}
    for phases in footprints.values():
        for path, lines in phases.get("call", {}).items():
            called.setdefault(path, set()).update(lines)
    out: list[dict] = []
    stats = {}
    for path in sorted(called):
        kept, skipped = mutants_for(args.root, path, None, CAP_PER_FILE, called[path])
        out += kept
        stats[path] = {"kept": len(kept), "skipped_not_witnessable": skipped}
    for shard in range(args.shards):
        (args.work / f"mutants_{shard}.json").write_text(json.dumps(out[shard :: args.shards]), encoding="utf-8")
    (args.work / "mutant_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"{len(out)} mutants in {len(called)} files, {args.shards} shards")


def run(args: argparse.Namespace) -> None:
    shard = json.loads((args.work / f"mutants_{args.shard}.json").read_text())
    _matrix(args.root, _nodes(args.nodes), shard, args.work, str(args.shard))


def removable_nodes(kills: dict[str, list[str]]) -> list[str]:
    """The survivor rule over one group: in ascending node id order, a node that is not a parametrized case, kills a
    mutant, and whose every kill another standing node also makes is removed, and the rule continues without it."""
    alive = {node: set(ids) for node, ids in kills.items()}
    removed = []
    for node in sorted(node for node in kills if "[" not in node):
        others = set().union(*(ids for other, ids in alive.items() if other != node))
        if alive[node] and alive[node] <= others:
            removed.append(node)
            del alive[node]
    return removed


def fold_group(key: str, tree: str, footprints: dict, pairs: list[dict], mutant_count: int) -> dict[str, object]:
    """One group in the shape build_survivor_record.py reads, from the measured footprints and pairs."""
    nodes = sorted(footprints)
    kills: dict[str, list[str]] = {node: [] for node in nodes}
    paired: Counter[str] = Counter()
    incomplete: Counter[str] = Counter()
    for pair in pairs:
        paired[pair["nodeid"]] += 1
        if pair["validity"] == "incomplete":
            incomplete[pair["nodeid"]] += 1
        if pair["validity"] == "observed" and pair["outcome"] == "kill":
            kills[pair["nodeid"]].append(f"g{key}:{pair['mutant']}")
    ungradable = {}
    for node in nodes:
        if kills[node]:
            continue
        if not footprints[node].get("call"):
            ungradable[node] = "instrument_blind"
        else:
            ungradable[node] = "no_kill_observed" if paired[node] else "no_reaching_mutant"
    removable = removable_nodes(kills)
    return {
        "measured_tree": tree,
        "kills": {node: sorted(ids) for node, ids in kills.items()},
        "removable": removable,
        "incomplete_pairs": {node: incomplete[node] for node in removable},
        "keep": [node for node in nodes if kills[node] and node not in removable],
        "ungradable": ungradable,
        "nodes": len(nodes),
        "mutants": mutant_count,
        "pairs_measured": len(pairs),
        "pair_validity": dict(Counter(f"{p['validity']}/{p['outcome']}" for p in pairs)),
    }


def fold(args: argparse.Namespace) -> None:
    footprints = json.loads((args.work / "matrix_reach.json").read_text())["footprints"]
    shards = sorted(args.work.glob("mutants_*.json"))
    pairs: list[dict] = []
    mutant_count = 0
    for path in shards:
        matrix = path.with_name(path.name.replace("mutants_", "matrix_"))
        pairs += json.loads(matrix.read_text())["pairs"]
        mutant_count += len(json.loads(path.read_text()))
    group = fold_group(args.key, args.tree, footprints, pairs, mutant_count)
    args.out.write_text(json.dumps({"groups": {args.key: group}}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print({k: group[k] for k in ("nodes", "mutants", "pairs_measured", "pair_validity", "removable")})


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function, positionals in (
        ("reach", reach, ("root", "nodes", "work")),
        ("mutants", mutants, ("root", "work", "shards")),
        ("run", run, ("root", "nodes", "work", "shard")),
        ("fold", fold, ("work", "key", "tree", "out")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        for positional in positionals:
            kind = int if positional in ("shards", "shard") else str if positional in ("key", "tree") else Path
            command.add_argument(positional, type=kind)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
