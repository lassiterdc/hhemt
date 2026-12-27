"""Review probe for chunk 1c.2 (DR-8): the `cluster_only` marker selects exactly the cluster list at collection."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract("cluster-only-collection-marker")

REPO = Path(__file__).resolve().parent.parent
CLUSTER_IDS = {
    row["id"] for row in tomllib.loads((REPO / "tests" / "cluster_only_nodes.toml").read_text(encoding="utf-8"))["node"]
}


def _listed(node: str, ids: set[str]) -> bool:
    cuts = [i for i in range(len(node)) if node[i] == "[" or node.startswith("::", i)]
    return node in ids or any(node[:i] in ids for i in cuts)


def test_the_cluster_only_marker_selects_exactly_the_cluster_list_at_collection():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "--collect-only",
            "-q",
            "-m",
            "cluster_only",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    selected = {line for line in result.stdout.splitlines() if re.match(r"^tests/\S+::", line)}
    assert selected, result.stdout[-500:] + result.stderr[-500:]
    assert all(_listed(n, CLUSTER_IDS) for n in selected)
    assert CLUSTER_IDS <= {re.split(r"\[", n)[0] for n in selected} | selected
