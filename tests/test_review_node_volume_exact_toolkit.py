"""Reviewer's tests of the toolkit side of the exact node update (DR-10, AC-T1-1)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hhemt import coupling_exchange as ce
from tests.test_coupling_diagnostics_config import _real_defaults, _result
from tests.test_coupling_exchange import _write_nodes, _write_sidefile

pytestmark = pytest.mark.contract("swmm-node-volume-exact-field")


@pytest.mark.parametrize(
    "other", ["swmm_stock_ponding", "swmm_test_ponded_state_consistent", "swmm_test_store_drop_booked"]
)
def test_preflight_refuses_the_node_update_with_each_setting_the_solver_refuses(other) -> None:
    """DR-3: the node update refuses stock ponding and the ponding test switches that have an analysis field.

    The solver's `node_volume_exact_cfg_error` aborts on each of these, so a preflight that passes one spends an
    allocation on a run that stops at start-up.
    """
    from hhemt import validation

    result = _result()
    cfg: Any = SimpleNamespace(
        **{**_real_defaults(), "adapter_keys": ["tritonswmm"], "swmm_node_volume_exact": 1, other: True}
    )
    system: Any = SimpleNamespace()
    validation._validate_coupling_diagnostics(system, cfg, result)
    assert [error.field for error in result.errors] == ["analysis.swmm_node_volume_exact"]
    assert other in result.errors[0].message


@pytest.mark.parametrize("block_records", [1, 3, 7, 64, 10_000])
def test_the_peak_net_volume_equals_the_running_sum_over_the_whole_series(tmp_path, block_records) -> None:
    """DR-10: the statistic is max(0, max_n -sum_(k<=n) q_k dt_k), whatever the block seams."""
    rng = np.random.default_rng(0)
    dt = rng.uniform(0.1, 2.0, 101)
    q = rng.normal(-0.5, 5.0, (101, 3))
    side = _write_sidefile(tmp_path / "x_exchange_replay.bin", dt, q)
    nodes = _write_nodes(tmp_path / "coupling_nodes.txt", ["a", "b", "c"])
    series = ce.read_exchange_sidefile(side, nodes)
    got = ce.exchange_statistics(series, block_records=block_records).coupling_exchange_volume_to_surface_peak_net
    running = np.cumsum(q * dt[:, None], axis=0)
    expected = np.maximum(0.0, (-running).max(axis=0)) * 0.3048**3
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_the_ungraded_status_survives_into_the_sensitivity_master(tmp_path) -> None:
    """DR-11: a member run above interval 1 carries its status into the consolidated sensitivity store.

    With clearing on, the member tree is moved into the master and removed, so a status that stays on the member's
    root is removed by the toolkit and the master's numbers read as graded.
    """
    import pandas as pd
    import xarray as xr

    from hhemt import sensitivity_analysis as sa
    from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing as pp
    from hhemt.swmm_utils import UNGRADED_COUPLING_INTERVAL_STATUS

    tree_path = tmp_path / "member.zarr"
    summary = xr.Dataset({"v": (("event_iloc",), [1.0])}, coords={"event_iloc": [0]})
    xr.DataTree.from_dict(
        {
            "/": xr.Dataset(attrs={"coupling_interval_status": UNGRADED_COUPLING_INTERVAL_STATUS}),
            "/tritonswmm/swmm_node/summary": summary,
        }
    ).to_zarr(tree_path, consolidated=True)
    member = SimpleNamespace(
        _refresh_log=lambda: None,
        analysis_paths=SimpleNamespace(analysis_datatree_zarr=tree_path),
        process=SimpleNamespace(
            open_datatree=lambda: xr.open_datatree(tree_path, engine="zarr", consolidated=True),
            assert_summary_branch_layout=pp.assert_summary_branch_layout,
        ),
    )
    master = SimpleNamespace(
        member_prefix="member_",
        members={"0": member},
        df_setup=pd.DataFrame({"analysis.swmm_coupling_interval": [4]}, index=pd.Index(["0"], name="member_id")),
        experiment=SimpleNamespace(cfg_analysis=SimpleNamespace(analysis_id="exp")),
        analysis_paths=SimpleNamespace(experiment_datatree_zarr=None),
    )
    tree, _sources = sa._build_master_tree(master)
    carried = [node.attrs.get("coupling_interval_status") for node in (tree, tree["member_0"])]
    assert UNGRADED_COUPLING_INTERVAL_STATUS in carried


def test_a_member_rerun_as_graded_drops_the_ungraded_status_from_the_sensitivity_master(tmp_path) -> None:
    """DR-11: the status belongs to the results of an ungraded run, not to the master store's path.

    The in-place write merges attributes, so a status written once stays on the member node and the root after the
    member's results are replaced by an interval 1 run, and the graded numbers read as ungraded.
    """
    from hhemt.swmm_utils import COUPLING_INTERVAL_STATUS_ATTR as KEY
    from hhemt.swmm_utils import UNGRADED_COUPLING_INTERVAL_STATUS as STATUS
    from hhemt.utils import update_zarr_root_attrs, zarr_root_attrs
    from tests.test_sensitivity_store_no_redundancy import _build

    master = _build(tmp_path, clearing=False)
    member_tree = master.members["0"].tree
    update_zarr_root_attrs(member_tree, {KEY: STATUS})
    master.run()
    assert zarr_root_attrs(master.store / "member_0")[KEY] == STATUS

    update_zarr_root_attrs(member_tree, remove=(KEY,))
    master.run()
    assert KEY not in zarr_root_attrs(master.store / "member_0")
    assert KEY not in zarr_root_attrs(master.store)
