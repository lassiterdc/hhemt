"""Build the ``survivor_rule`` section of tests/kill_matrix_report.json from the RC-B aggregator's result.

The survivor rule's run over the simulation list is measured on Rivanna in three groups of nodes (a group's
mutants were only ever run against that group's nodes). ``aggregate_rcb.py`` folds the pair caches into
``rcb_result.json``: per group, each node's kill set (mutant ids prefixed ``g{group}:``), the nodes the rule removes
(with ``incomplete_pairs``: how many of each removable node's pairs ended incomplete), the nodes it keeps and the nodes
it cannot grade, with a reason. This script reads that file and
``tests/simulation_list.txt`` and writes the section, deterministically (no clock, sorted keys), so the committed
record is reproducible and final numbers drop in with one command:

    python scripts/ci/kill_matrix/build_survivor_record.py RCB_RESULT.json [--final]

Without ``--final`` the section is marked ``"status": "draft"``; ``--final`` marks it ``"measured"``. The nodes of
the list that no group measured are named in ``NOT_MEASURED`` with the ground. It runs with the repository's python and
needs no cluster.

A node added to the list later is measured in a group of its own by ``measure_group.py``, and ``--add`` folds that
result into the committed record, whose earlier groups are read back from the record itself:

    python scripts/ci/kill_matrix/build_survivor_record.py GROUP_RESULT.json --add --final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REPORT = REPO / "tests" / "kill_matrix_report.json"
SIMULATION_LIST = REPO / "tests" / "simulation_list.txt"

MEASURED_TREE = "02431527efa88e05a0ca69e37418de60ea8d22d5"
READING = "call-phase reach: every src/hhemt file a listed test body calls; mutants capped at 10 per file"
CAP_PER_FILE = 10
TYPE_GATE = "omitted (the type-check command was `true`)"
GROUP_LABELS = {
    "5": "open-water-outfall",
    "6": "main",
    "7": "compile-models",
    "8": "reporting-split-oracles",
    "9": "image-stage-hpc-config",
    "10": "local-runner-launch",
}

#: List nodes no group measured, and why. The ground vocabulary is the validator's (tests/test_kill_matrix_report.py).
_GPU = "tests/test_native_gpu_link_rivanna.py::test_"
_RAIN = "tests/test_triton_rain_on_grid_rivanna.py::test_solver_reads_the_zone_map_completes_with_non_zero_depth"
_SINGLE = "tests/test_synth_01_singlesim.py::test_"
NOT_MEASURED = {
    _GPU + "the_launchers_ld_library_path_resolves_mpi_to_the_modules_and_libstdcpp_to_conda": "gpu_needs_a100",
    _GPU + "the_rendered_a100_script_builds_triton_exe": "gpu_needs_a100",
    "tests/test_synth_footprint_apply.py::test_a_triton_run_reads_the_adapter_owned_treated_dem": (
        "red_at_baseline_and_base"
    ),
    _RAIN + "[triton]": "red_at_baseline_and_base",
    _RAIN + "[tritonswmm]": "red_at_baseline_and_base",
    _SINGLE + "observation_series_consolidate_into_the_one_analysis_store": "order_dependent_alone",
    _SINGLE + "process_sim": "order_dependent_alone",
    _SINGLE + "swmm_cross_model_consistency": "order_dependent_alone",
}

#: The removable nodes that stay in the repository although the rule removes them, and the dependant that blocks each
#: deletion. Every other removable node was deleted from the repository under ruling G29 Q1 (history keeps it).
KEPT_REASON = {
    "tests/test_synth_01_singlesim.py::test_prepare_all_scenarios": (
        "tests/test_synth_folded_inputs_review.py calls it as a step of its cached-tree re-entry test"
    ),
    "tests/test_synth_04_multisim_with_snakemake.py::test_snakemake_workflow_concurrency_and_process_monitoring": (
        "tests/test_admission_sink_table.py::"
        "test_process_concurrency_monitoring_is_enabled_but_deselected_outside_rivanna "
        "parses it and asserts its --deselect step in compile-tests.yml"
    ),
    "tests/test_synth_reclaim_capture_and_arms.py::test_per_node_capture_is_bit_identical_to_the_written_hydrograph": (
        "tests/test_review_1e1_hydrology_groups.py reads its source with inspect.getsource and executes its "
        "statements in two tests"
    ),
}

NOT_MEASURED_TEXT = {
    "gpu_needs_a100": "needs an A100, which the standard partition lacks",
    "red_at_baseline_and_base": "red at the matrix baseline and at the pre-change base, so no mutant can be judged",
    "order_dependent_alone": "order-dependent: the matrix measures each pair in isolation and the node fails alone",
}

SCOPE = (
    "The survivor rule was run over the final simulation list on the call-phase reach of each listed test body: every "
    "src/hhemt file the body calls, with at most 10 mutants per file, the type gate omitted. The nodes fall in six "
    "measured groups (a group added after the first three records its own measured_tree) "
    "plus eight nodes that were not measured (node_group names the group of each measured node; "
    "not_measured_reason names the ground of each of the others). Kill sets are only comparable within a group: the "
    "mutants of one group were never run against another group's nodes, so a node is judged for removal only against "
    "the tests of its same group, which is conservative. Each pair was measured once per (mutant, node) identity. "
    "Seconds were uniform (1.0), so the sequential removal "
    "broke ties by ascending node id and recomputed after each removal; the removable nodes are the sequential "
    "result of that rule and are recorded in removable. "
    "A parametrized case is never removable (OD-17, S2), "
    "and a "
    "node with no recorded kill (instrument-blind, no reaching mutant, no kill observed) or not measured is ungradable "
    "and is never removed (OD-12). A pair that ended incomplete (its worker did not complete all phases; this includes "
    "the pairs a cluster-side reaper ended after the worker slept more than five minutes with no child process and "
    "under 3% CPU) is never a kill and never a removal ground; group pair_validity counts them, and "
    "removable_detail names, per removable node, how many of its pairs ended incomplete (incomplete_pairs), so the "
    "reader sees how much unobserved ground each removal rests on. A removable node that has left the list is "
    "recorded in removable and removable_detail, in node_group and kills (the rule is evaluated over the full kill "
    "sets), and has no verdict, because verdicts name the nodes that stay on the list. A removal is a proposal until "
    "the DR-8 close (list lines, census rows, admission count) has been made. Under ruling G29 Q1 the removable "
    "nodes were then deleted from the repository (removed_from_repository true in removable_detail; they remain in "
    "git history at 730f864de0), except the nodes whose deletion another test blocks: those carry "
    "removed_from_repository false and a kept_reason naming the dependant, and stay on the list and in the census."
)


def build_section(rcb: dict, list_text: str, *, final: bool) -> dict:
    """The ``survivor_rule`` section for the aggregator result ``rcb`` over the list ``list_text``."""
    nodes = [line for line in list_text.split("\n") if line.strip()]
    listed = set(nodes)
    node_group: dict[str, str] = {}
    kills: dict[str, list[str]] = {}
    verdicts: dict[str, str] = {}
    groups: dict[str, dict] = {}
    removable: list[str] = []
    incomplete: dict[str, int] = {}
    for key in sorted(rcb["groups"]):
        group = rcb["groups"][key]
        for node, ids in group["kills"].items():
            node_group[node] = key
            kills[node] = sorted(ids)
        for node in group["removable"]:
            verdicts[node] = "removable"
            removable.append(node)
            incomplete[node] = group["incomplete_pairs"][node]
        for node in group["keep"]:
            verdicts[node] = "keep"
        for node, reason in group["ungradable"].items():
            verdicts[node] = f"ungradable:{reason}"
        groups[key] = {
            "label": GROUP_LABELS.get(key, f"group-{key}"),
            "nodes": group["nodes"],
            "mutants": group["mutants"],
            "pairs_measured": group["pairs_measured"],
            "pair_validity": dict(sorted(group["pair_validity"].items())),
            **({"measured_tree": group["measured_tree"]} if "measured_tree" in group else {}),
        }
    for node in NOT_MEASURED:
        verdicts[node] = "ungradable:not_measured"
    section = {
        "schema": 1,
        "status": "measured" if final else "draft",
        "measured_tree": MEASURED_TREE,
        "list_length": len(nodes),
        "reading": READING,
        "cap_per_file": CAP_PER_FILE,
        "type_gate": TYPE_GATE,
        "groups": groups,
        "node_group": dict(sorted(node_group.items())),
        "verdicts": {node: verdicts[node] for node in sorted(verdicts) if node in listed},
        "not_measured_reason": dict(sorted(NOT_MEASURED.items())),
        "not_measured_text": dict(sorted(NOT_MEASURED_TEXT.items())),
        "removable": sorted(removable),
        "removable_detail": {
            node: {
                "incomplete_pairs": incomplete[node],
                "removed_from_repository": node not in KEPT_REASON,
                **({"kept_reason": KEPT_REASON[node]} if node in KEPT_REASON else {}),
            }
            for node in sorted(removable)
        },
        "kills": dict(sorted(kills.items())),
        "scope": SCOPE,
    }
    return section


def rcb_from_section(section: dict) -> dict:
    """The aggregator result a committed ``survivor_rule`` section was built from, one entry per measured group."""
    groups = {}
    for key, group in section["groups"].items():
        kills = {node: ids for node, ids in section["kills"].items() if section["node_group"][node] == key}
        removable = [node for node in section["removable"] if node in kills]
        # A removed node has no verdict, so the keepers and the ungradable nodes are exactly the other verdicts.
        verdicts = {node: section["verdicts"][node] for node in kills if node not in removable}
        groups[key] = {
            **{field: value for field, value in group.items() if field != "label"},
            "kills": kills,
            "removable": removable,
            "incomplete_pairs": {node: section["removable_detail"][node]["incomplete_pairs"] for node in removable},
            "keep": [node for node, verdict in verdicts.items() if verdict == "keep"],
            "ungradable": {node: verdict.partition(":")[2] for node, verdict in verdicts.items() if verdict != "keep"},
        }
    return {"groups": groups}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("rcb_result", type=Path, help="the aggregator's rcb_result.json")
    parser.add_argument("--final", action="store_true", help='mark the section "measured" instead of "draft"')
    parser.add_argument("--add", action="store_true", help="add the file's groups to the committed record's groups")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--list", type=Path, default=SIMULATION_LIST, dest="list_path")
    args = parser.parse_args(argv)
    rcb = json.loads(args.rcb_result.read_text(encoding="utf-8"))
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.add:
        rcb = {"groups": {**rcb_from_section(report["survivor_rule"])["groups"], **rcb["groups"]}}
    section = build_section(rcb, args.list_path.read_text(encoding="utf-8"), final=args.final)
    report["survivor_rule"] = section
    args.report.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for verdict in section["verdicts"].values():
        counts[verdict] = counts.get(verdict, 0) + 1
    print(f"survivor_rule status={section['status']} list_length={section['list_length']} verdicts={counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
