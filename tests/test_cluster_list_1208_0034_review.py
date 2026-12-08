"""Reviewer controls for change 1208-0034 (uncommitted)."""

from __future__ import annotations

import subprocess

from tests import _cluster_membership as cm
from tests.test_build_request_census import _collect_in_child
from tests.test_cluster_membership import _members_whose_cluster_sites_are_all_exempt

NODE = (
    "tests/test_synth_04_multisim_with_snakemake.py"
    "::test_export_scenario_status_is_read_only_against_a_removed_analysis"
)


def test_old_catalogue_row_is_flagged_on_the_real_tree(tmp_path):
    report = _collect_in_child(tmp_path / "census.json")
    old = subprocess.run(
        ["git", "show", f"6c60e12f:{cm.CATALOGUE_PATH}"], cwd=cm.ROOT, capture_output=True, text=True, check=True
    ).stdout
    catalogue = cm.read_catalogue(old, cm.ROOT)
    evidence = cm.read_evidence((cm.ROOT / cm.EVIDENCE_PATH).read_text(encoding="utf-8"))
    assert NODE in {r["id"] for r in catalogue}
    assert _members_whose_cluster_sites_are_all_exempt(report, evidence, catalogue, cm.ROOT) == [NODE]
