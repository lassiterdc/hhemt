"""Build tests/kill_matrix_report.json from a kill-matrix output (run on Rivanna scratch, no solver involved).

Usage: build_report.py MATRIX MUTANTS SECONDS MUTANT_STATS JOB_ID OUT [--commit SHA --lock SHA]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

TEST_OF_TEST_FILE = "tests/test_review_1j3_memory_budget_review.py"
DR14 = {
    "test_the_member_count_test_fails_on_a_verification_that_holds_more_than_one_span": [
        "hand:every_span_across_calls",
        "hand:whole_slice_per_call",
    ],
    "test_the_span_growth_bound_of_the_linear_work_test_fails_on_a_verification_holding_two_spans": [
        "hand:previous_span",
    ],
}
OD17_FILE = "tests/test_version_migration_golden.py"
MEMORY_FILES = (
    TEST_OF_TEST_FILE,
    "tests/test_consolidation_linear_work_review.py",
    "tests/test_experiment_consolidation_memory_review.py",
)


def function_of(node):
    return node.split("[", 1)[0]


def removal(kills, held, seconds, candidates, protected):
    """The survivor rule over ``candidates`` only: ``protected`` nodes keep their kills as co-detectors."""
    counts = defaultdict(int)
    for mutants in kills.values():
        for mutant in mutants:
            counts[mutant] += 1
    order = sorted(
        (n for n in candidates if n in kills and n not in held and n not in protected),
        key=lambda n: (-seconds.get(n, 0.0), n),
    )
    removed = []
    for node in order:
        if all(counts[m] > 1 for m in kills[node]):
            removed.append(node)
            for m in kills[node]:
                counts[m] -= 1
    return removed


def summary(nodes, seconds):
    return {"nodes": sorted(nodes), "size": len(nodes), "seconds": round(sum(seconds.get(n, 0.0) for n in nodes), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path, help="directory holding matrix_*.json shards")
    parser.add_argument("mutants", type=Path)
    parser.add_argument("seconds", type=Path)
    parser.add_argument("stats", type=Path)
    parser.add_argument("job_id")
    parser.add_argument("out", type=Path)
    parser.add_argument("--commit", default="")
    parser.add_argument("--lock", default="")
    parser.add_argument("--selectors", nargs="+", default=[])
    args = parser.parse_args()

    matrix = {"pairs": [], "excluded": [], "footprints": {}}
    for part in sorted(args.matrix.glob("matrix_*.json")):
        data = json.loads(part.read_text())
        matrix["pairs"] += data["pairs"]
        matrix["excluded"] += data["excluded"]
        matrix["footprints"].update(data["footprints"])
    mutants = json.loads(args.mutants.read_text())
    seconds = json.loads(args.seconds.read_text())
    stats = json.loads(args.stats.read_text())
    nodes = sorted(matrix["footprints"])
    excluded = set(matrix["excluded"])

    kills = {n: set() for n in nodes}
    held = set()
    pair_counts = defaultdict(int)
    for pair in matrix["pairs"]:
        pair_counts[f"{pair['validity']}/{pair['outcome']}"] += 1
        if pair["validity"] != "observed":
            held.add(pair["nodeid"])
        elif pair["outcome"] == "kill":
            kills[pair["nodeid"]].add(pair["mutant"])
    kills = {n: sorted(m) for n, m in kills.items()}
    reached = {n for n in nodes if any(files for files in matrix["footprints"][n].values())}

    blind = sorted(n for n in nodes if not matrix["footprints"][n].get("call"))
    kill_sets = {n: kills[n] for n in nodes if n.split("::", 1)[0] in MEMORY_FILES}

    od17 = []
    golden = [n for n in nodes if n.startswith(OD17_FILE + "::")]
    by_function = defaultdict(list)
    for node in golden:
        by_function[function_of(node)].append(node)
    for function, cases in sorted(by_function.items()):
        if len(cases) < 2:
            continue
        others = set(nodes) - set(cases)
        own = removal(kills, held, seconds, cases, protected=others)
        rest = removal(kills, held, seconds, others, protected=set(cases))
        od17.append(
            {
                "function": function,
                "cases": len(cases),
                "cases_removable_keeping_function": summary(own, seconds),
                "other_tests_removable_keeping_function_whole": summary(rest, seconds),
            }
        )

    killers = {m["id"]: sorted(n for n in nodes if m["id"] in kills[n]) for m in mutants if m["id"].startswith("hand:")}
    removed_functions, dr14 = [], {}
    for function, hand in DR14.items():
        cases = [n for n in nodes if function_of(n) == f"{TEST_OF_TEST_FILE}::{function}"]
        outside = set(nodes) - set(cases) - {n for n in nodes if function_of(n).rsplit("::", 1)[-1] in DR14}
        covered = all(any(k in outside for k in killers.get(m, ())) for m in hand)
        clean = bool(cases) and not any(n in held for n in cases)
        dr14[function] = {
            "cases": cases,
            "hand_mutants": hand,
            "killed_by_outside_tests": {m: [k for k in killers.get(m, ()) if k in outside] for m in hand},
            "all_hand_mutants_killed_outside": covered,
            "no_invalid_or_incomplete_pair": clean,
            "removable": bool(covered and clean),
        }
        if covered and clean:
            removed_functions.append(function)
    removed = sorted(
        n
        for n in nodes
        if function_of(n).rsplit("::", 1)[-1] in removed_functions and n.startswith(TEST_OF_TEST_FILE + "::")
    )

    report = {
        "schema": 1,
        "measured": {
            "commit": args.commit,
            "lock": args.lock,
            "venue": f"Rivanna scratch, slurm job {args.job_id}",
            "tool": "pytest-admission 0.5.0 kill-matrix with mutmut 3.8.1 mutation operators",
            "selectors": args.selectors,
        },
        "scope": (
            "Mutants cover only the named functions and migration files below, not the whole corpus; every other "
            "test of the corpus is unmeasured. A mutation is kept only when it is an expression that a witness line "
            "can follow, so statement and assignment-target mutations are counted as not witnessable and excluded."
        ),
        "definitions": {
            "cases_removable_keeping_function": (
                "cases of one parametrized function the survivor rule removes, every test outside the function kept"
            ),
            "other_tests_removable_keeping_function_whole": (
                "tests outside the function the survivor rule removes, every case of the function kept"
            ),
        },
        "nodes": nodes,
        "reached_nodes": len(reached),
        "mutants": {"total": len(mutants), "per_file": stats, "pair_counts": dict(sorted(pair_counts.items()))},
        "type_gate": {
            "mutants": len(mutants),
            "refused": len(excluded & {m["id"] for m in mutants}),
            "refusal_share": round(len(excluded & {m["id"] for m in mutants}) / len(mutants), 4) if mutants else 0.0,
        },
        "od_17": {"file": OD17_FILE, "differential": od17},
        "od_12": {"instrument_blind": blind},
        "od_21": {"kill_sets": kill_sets},
        "dr_14": {"tests": dr14, "removed_functions": removed_functions, "removed": removed},
        "held_nodes": sorted(held),
    }
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("type_gate", "dr_14")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
