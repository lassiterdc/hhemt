"""Unit tests for sensitivity DataTree assembly (Phase 3).

Validates that ``build_sensitivity_datatree()`` produces an ``xr.DataTree`` with:
- ``parameters`` Dataset at the root, indexed by ``member_id``
- Per-member child nodes named ``member_{member_id}`` carrying sensitivity
  parameters as ``.attrs``
- Each member subtree reproduces the per-analysis tree structure
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

from hhemt.processing_analysis import TRITONSWMM_analysis_post_processing


class _FakeProcess:
    def __init__(self, tree: xr.DataTree):
        self._tree = tree

    def open_datatree(self) -> xr.DataTree:
        return self._tree

    # The member's real layout check, so the stand-in refuses a layout-30 tree exactly as a member does.
    assert_summary_branch_layout = staticmethod(TRITONSWMM_analysis_post_processing.assert_summary_branch_layout)


def _leaf_ds() -> xr.Dataset:
    return xr.Dataset(
        data_vars={"max_flood_depth": (("event_iloc", "y", "x"), np.zeros((1, 2, 2)))},
        coords={
            "event_iloc": [0],
            "y": [0.0, 1.0],
            "x": [0.0, 1.0],
        },
    )


def _build_fake_sub_tree() -> xr.DataTree:
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(attrs={"analysis_id": "sub"}),
            "tritonswmm/surface/summary": _leaf_ds(),
        }
    )


def test_build_sensitivity_datatree_structure(tmp_path):
    from hhemt.sensitivity_analysis import (
        TRITONSWMM_sensitivity_analysis,
    )

    df_setup = pd.DataFrame(
        {"run_mode": ["gpu", "mpi"], "n_mpi_procs": [1, 2]},
        index=pd.Index(["0", "1"], name="sa_id"),
    )

    # `_refresh_log` is a read-only observer call the cross-analysis datatree read
    # site makes on each sub (added by the log-write-race-fix compute-on-read change);
    # the stub provides a no-op so the structural test does not depend on a real log.
    analyses = {
        "0": SimpleNamespace(
            process=_FakeProcess(_build_fake_sub_tree()),
            _refresh_log=lambda: None,
            analysis_paths=SimpleNamespace(analysis_datatree_zarr=None),
        ),
        "1": SimpleNamespace(
            process=_FakeProcess(_build_fake_sub_tree()),
            _refresh_log=lambda: None,
            analysis_paths=SimpleNamespace(analysis_datatree_zarr=None),
        ),
    }

    master = SimpleNamespace(
        cfg_analysis=SimpleNamespace(analysis_id="master_a"),
    )

    sens = TRITONSWMM_sensitivity_analysis.__new__(TRITONSWMM_sensitivity_analysis)
    sens.experiment = master
    sens.members = analyses
    sens.df_setup = df_setup
    sens.member_prefix = "member_"

    tree = sens.build_sensitivity_datatree()

    assert "parameters" in tree
    assert "member_0" in tree
    assert "member_1" in tree
    assert tree["member_0/tritonswmm/surface/summary"].dataset["max_flood_depth"].shape == (1, 2, 2)
    assert tree["member_0"].attrs["run_mode"] == "gpu"
    assert tree["member_1"].attrs["n_mpi_procs"] == 2
    df = tree["parameters"].dataset.to_dataframe()
    assert list(df.index) == ["0", "1"]
    assert df.loc["0", "run_mode"] == "gpu"
