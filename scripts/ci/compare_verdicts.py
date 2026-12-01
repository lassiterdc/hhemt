#!/usr/bin/env python3
"""Compare junit outcomes across reruns and print isolation entries for triage."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def outcomes(directory: Path) -> dict[str, str]:
    result = {}
    files = sorted(directory.rglob("*.xml"))
    if not files:
        raise ValueError(f"no junit reports in {directory}")
    for path in files:
        for case in ET.parse(path).getroot().iter("testcase"):
            classname = case.get("classname", "")
            file = case.get("file") or classname.split(".Test", 1)[0].replace(".", "/") + ".py"
            classes = classname.split(".Test", 1)
            prefix = "::Test" + classes[1].replace(".", "::") if len(classes) == 2 else ""
            name = case.get("name", "")
            before, at, _ = name.rpartition("@")
            if at and before.count("[") == before.count("]"):
                name = before
            node = file + prefix + "::" + name
            outcome = next((tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed")
            if node in result:
                raise ValueError(f"duplicate node {node} in {directory}")
            result[node] = outcome
    return result


def compare(runs: dict[str, dict[str, str]], evidence: str) -> bool:
    varying = False
    print("runs: " + ", ".join(runs))
    for node in sorted(set().union(*(set(run) for run in runs.values()))):
        values = {label: run.get(node, "missing") for label, run in runs.items()}
        if len(set(values.values())) == 1:
            continue
        varying = True
        print(node + ": " + ", ".join(f"{label}={value}" for label, value in values.items()))
        print(
            f'[[node]]\nid = {json.dumps(node)}\ngroup = "nonrequired"\n'
            f'reason = "varies"\nevidence = {json.dumps(evidence)}'
        )
    if not varying:
        print("no varying nodes")
    return varying


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=DIRECTORY")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--expected-runs", type=int)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args(argv)
    runs = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        runs[label] = outcomes(Path(path))
    if args.artifacts:
        for directory in sorted(args.artifacts.iterdir()):
            match = re.match(r"(run-\d+)-", directory.name)
            if not match or not list(directory.rglob("*.xml")):
                continue
            label = match[1]
            current = runs.setdefault(label, {})
            incoming = outcomes(directory)
            if current.keys() & incoming.keys():
                raise ValueError(f"duplicate nodes across artifacts of {label}")
            current.update(incoming)
    if args.expected_runs is not None and set(runs) != {f"run-{i}" for i in range(1, args.expected_runs + 1)}:
        parser.error(f"incomplete repetitions: expected {args.expected_runs}, found {sorted(runs)}")
    if len(runs) < 2:
        parser.error("comparison requires at least two runs with junit reports")
    return int(compare(runs, args.evidence))


if __name__ == "__main__":
    sys.exit(main())
