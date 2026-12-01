"""Unit tests for the sensitivity_benchmarking renderer's speedup + efficiency math.

Per user-locked design constraint (Phase 6 iter-5): "design tests to make sure you
get your math right" before wiring the helpers into the renderer.

Formulas under test (from HPC benchmarking literature; user-supplied references):

- Strong scaling speedup: S(N) = t(1) / t(N) where t(N) is wallclock at N devices on
  a fixed problem. Ideal: S(N) = N.
- Strong scaling efficiency: E_s(N) = S(N) / N = t(1) / (N × t(N)). Ideal: 1.0.
- Weak scaling efficiency: E_w(N) = t(1) / t(N) where the per-device problem is
  fixed (total problem grows with N). Ideal: 1.0. Numerically equal to speedup for
  the same (t, N) inputs but interpreted differently (weak benchmark holds per-device
  workload constant; strong holds total workload constant).

Edge cases under test:

- N=1 baseline missing for a group → group is excluded from speedup/efficiency
  output (no normalization anchor).
- Multiple member rows at the same N within a group → MIN-y (best wallclock) wins,
  matching the line-drawing rule from iter-1.
- Single member per group → renders the one available point (S=1, E=1 if it's the
  N=1 baseline; otherwise excluded for lack of baseline).
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from hhemt.analysis import PERF_VARS
from hhemt.report_renderers import sensitivity_benchmarking as sb
from hhemt.report_renderers.sensitivity_benchmarking import (
    _collect_rows,
    _compute_efficiency_per_group,
    _compute_scaling_series,
    _compute_speedup_per_group,
    _find_perf_node,
    resolve_axis_groups,
)


def _df(rows):
    """Helper to build the wallclock-input dataframe shape the helpers expect."""
    return pd.DataFrame(rows, columns=["sa_id", "group", "n_devices", "wallclock_s"])


def test_n_devices_cpu_derivation_excludes_node_factor():
    """`n_devices` on a CPU row is ranks x threads-per-rank, with NO n_nodes factor.

    `n_mpi_procs` is TOTAL ranks per simulation (config/analysis.py:292; the emitted
    `srun -N {n_nodes} --ntasks={n_mpi_procs}` makes --ntasks the total), so a node
    factor double-counts. Pinned at n_nodes=2 because every compute-config fixture in
    the tree carries n_nodes=1 -- the multiplicative identity -- so no existing row
    can discriminate the two forms. The GPU row is included to hold the other branch
    fixed: it must stay n_gpus regardless.
    """
    from hhemt.report_renderers.sensitivity_benchmarking import _ensure_n_devices_column

    df = pd.DataFrame(
        [
            {"sa_id": "h1", "run_mode": "hybrid", "n_mpi_procs": 4, "n_omp_threads": 2, "n_gpus": 0, "n_nodes": 2},
            {"sa_id": "m1", "run_mode": "mpi", "n_mpi_procs": 8, "n_omp_threads": 1, "n_gpus": 0, "n_nodes": 2},
            {"sa_id": "g1", "run_mode": "gpu", "n_mpi_procs": 2, "n_omp_threads": 1, "n_gpus": 2, "n_nodes": 2},
        ]
    )
    out = _ensure_n_devices_column(df, "n_devices")
    got = dict(zip(out["sa_id"], out["n_devices"].astype(int), strict=True))
    assert got == {"h1": 8, "m1": 8, "g1": 2}, (
        f"n_devices at n_nodes=2 is {got}; expected h1=8 (4 ranks x 2 threads), "
        f"m1=8 (8 ranks x 1 thread), g1=2 (GPUs, not a CPU product). A value of 16 "
        f"for h1/m1 is the retired n_nodes double-count."
    )


def _xy(points):
    """Strip production 3-tuple (n, value, member_id) provenance triples to (n, value).

    The speedup/efficiency helpers return (n, value, member_id); the member_id third element
    is load-bearing (hover customdata + hybrid annotations, F2/F3 in
    sensitivity_benchmarking.py). These tests assert the numeric (n, value) contract;
    the member_id provenance is asserted separately (test_min_y_at_duplicate_n and
    test_global_anchor_picks_min_t_when_multiple_at_min_N).
    """
    return [(p[0], p[1]) for p in points]


# ── Strong speedup: S(N) = t(1) / t(N) ─────────────────────────────────────


class TestComputeSpeedup:
    def test_perfect_speedup_doubling(self):
        """t halves each time N doubles → S = N exactly."""
        df = _df(
            [
                ("a", "mpi", 1, 100.0),
                ("b", "mpi", 2, 50.0),
                ("c", "mpi", 4, 25.0),
                ("d", "mpi", 8, 12.5),
            ]
        )
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        assert "mpi" in result
        pts = sorted(result["mpi"], key=lambda r: r[0])
        ns = [p[0] for p in pts]
        speedups = [p[1] for p in pts]
        assert ns == [1, 2, 4, 8]
        assert speedups == pytest.approx([1.0, 2.0, 4.0, 8.0])

    def test_imperfect_speedup(self):
        """Realistic numbers: S(2)=1.8, S(4)=3.5 (sub-linear)."""
        df = _df(
            [
                ("a", "mpi", 1, 10.0),
                ("b", "mpi", 2, 10.0 / 1.8),  # ≈5.555
                ("c", "mpi", 4, 10.0 / 3.5),  # ≈2.857
            ]
        )
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        ns = [p[0] for p in sorted(result["mpi"], key=lambda r: r[0])]
        ss = [p[1] for p in sorted(result["mpi"], key=lambda r: r[0])]
        assert ns == [1, 2, 4]
        assert ss == pytest.approx([1.0, 1.8, 3.5])

    def test_missing_n1_baseline_excludes_group(self):
        """Group without N=1 has no anchor; entire group dropped from speedup output."""
        df = _df(
            [
                ("a", "openmp", 2, 5.0),
                ("b", "openmp", 4, 2.5),
            ]
        )
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        assert "openmp" not in result

    def test_min_y_at_duplicate_n(self):
        """Multiple member rows at same N within a group → use MIN wallclock (fastest config wins)."""
        df = _df(
            [
                ("a", "hybrid", 1, 10.0),
                ("b", "hybrid", 4, 4.0),  # slower
                ("c", "hybrid", 4, 2.0),  # faster — should win
            ]
        )
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        pts = sorted(result["hybrid"], key=lambda r: r[0])
        # Anchor: t(1)=10. At N=4 use min wallclock 2.0 → S = 10/2 = 5.0.
        assert _xy(pts) == [(1, pytest.approx(1.0)), (4, pytest.approx(5.0))]
        # D2 provenance lock: the N=4 winner is the min-wallclock row, member_id "c" (t=2.0 < 4.0).
        assert pts[1][2] == "c"

    def test_multiple_groups_independent(self):
        """Each run_mode is anchored to its own t(1); cross-group leakage is forbidden."""
        df = _df(
            [
                ("a", "mpi", 1, 10.0),
                ("b", "mpi", 4, 2.5),
                ("c", "openmp", 1, 20.0),  # different baseline
                ("d", "openmp", 4, 5.0),
            ]
        )
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        # mpi: S(4) = 10/2.5 = 4
        # openmp: S(4) = 20/5 = 4
        # The fact that both end up at 4 is coincidence; the load-bearing assertion is
        # that openmp uses ITS OWN t(1)=20, not mpi's t(1)=10.
        mpi_pts = dict(_xy(result["mpi"]))
        openmp_pts = dict(_xy(result["openmp"]))
        assert mpi_pts[1] == pytest.approx(1.0)
        assert mpi_pts[4] == pytest.approx(4.0)
        assert openmp_pts[1] == pytest.approx(1.0)
        assert openmp_pts[4] == pytest.approx(4.0)

    def test_only_n1_point_speedup_is_unity(self):
        """Group with only the N=1 baseline → S(1) = 1.0."""
        df = _df([("a", "serial", 1, 5.0)])
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        assert _xy(result["serial"]) == [(1, pytest.approx(1.0))]

    def test_empty_dataframe(self):
        df = _df([])
        result = _compute_speedup_per_group(df, t_col="wallclock_s", indep_col="n_devices", group_col="group")
        assert result == {}


# ── Strong/weak efficiency ─────────────────────────────────────────────────


class TestComputeEfficiency:
    def test_strong_efficiency_perfect(self):
        """Perfect speedup S=N → E_strong = S/N = 1.0 at every N."""
        df = _df(
            [
                ("a", "mpi", 1, 8.0),
                ("b", "mpi", 2, 4.0),
                ("c", "mpi", 4, 2.0),
                ("d", "mpi", 8, 1.0),
            ]
        )
        result = _compute_efficiency_per_group(
            df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode="strong"
        )
        for n, e in _xy(result["mpi"]):
            assert e == pytest.approx(1.0), f"strong E({n}) expected 1.0, got {e}"

    def test_strong_efficiency_imperfect(self):
        """S(N)=1.8 at N=2 → E = 0.9. S(N)=3.5 at N=4 → E = 0.875."""
        df = _df(
            [
                ("a", "mpi", 1, 10.0),
                ("b", "mpi", 2, 10.0 / 1.8),
                ("c", "mpi", 4, 10.0 / 3.5),
            ]
        )
        result = _compute_efficiency_per_group(
            df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode="strong"
        )
        eff = dict(_xy(result["mpi"]))
        assert eff[1] == pytest.approx(1.0)
        assert eff[2] == pytest.approx(1.8 / 2.0)  # 0.9
        assert eff[4] == pytest.approx(3.5 / 4.0)  # 0.875

    def test_weak_efficiency_equals_speedup_numerically(self):
        """E_weak(N) = t(1)/t(N), same number as speedup but different interpretation."""
        df = _df(
            [
                ("a", "mpi", 1, 10.0),
                ("b", "mpi", 2, 11.0),  # weak: per-device problem fixed; t grew slightly with N
                ("c", "mpi", 4, 12.5),
            ]
        )
        weak = dict(
            _xy(
                _compute_efficiency_per_group(
                    df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode="weak"
                )["mpi"]
            )
        )
        assert weak[1] == pytest.approx(1.0)
        assert weak[2] == pytest.approx(10.0 / 11.0)
        assert weak[4] == pytest.approx(10.0 / 12.5)  # 0.8

    def test_weak_efficiency_min_y_at_duplicate_n(self):
        df = _df(
            [
                ("a", "hybrid", 1, 10.0),
                ("b", "hybrid", 4, 14.0),
                ("c", "hybrid", 4, 12.0),  # min wins
            ]
        )
        result = dict(
            _xy(
                _compute_efficiency_per_group(
                    df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode="weak"
                )["hybrid"]
            )
        )
        assert result[4] == pytest.approx(10.0 / 12.0)

    def test_efficiency_invalid_mode_raises(self):
        df = _df([("a", "mpi", 1, 10.0)])
        with pytest.raises(ValueError, match="mode must be 'strong' or 'weak'"):
            _compute_efficiency_per_group(
                df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode="invalid"
            )

    def test_efficiency_missing_n1_excludes_group(self):
        df = _df(
            [
                ("a", "openmp", 2, 5.0),
                ("b", "openmp", 4, 3.0),
            ]
        )
        for mode in ("strong", "weak"):
            result = _compute_efficiency_per_group(
                df, t_col="wallclock_s", indep_col="n_devices", group_col="group", mode=mode
            )
            assert "openmp" not in result, f"mode={mode}: group without N=1 baseline must be excluded"


# ── Global-baseline anchor (cross-group t_min at smallest N) ───────────────


class TestGlobalBaselineSpeedup:
    def test_global_anchor_uses_min_t_at_min_N_across_groups(self):
        """Global baseline = min t at smallest N across all groups (typically the
        serial baseline). Each group's points normalize against that anchor.
        """
        df = _df(
            [
                ("a", "serial", 1, 4.0),  # global min t at N=1 → anchor
                ("b", "mpi", 2, 2.0),
                ("c", "openmp", 2, 3.0),
                ("d", "hybrid", 4, 1.0),
            ]
        )
        result = _compute_speedup_per_group(
            df,
            t_col="wallclock_s",
            indep_col="n_devices",
            group_col="group",
            baseline_mode="global",
        )
        # All four groups should appear (no per-group N=1 anchor required).
        assert set(result.keys()) == {"serial", "mpi", "openmp", "hybrid"}
        assert dict(_xy(result["serial"])) == {1: pytest.approx(1.0)}
        assert dict(_xy(result["mpi"])) == {2: pytest.approx(4.0 / 2.0)}  # 2.0
        assert dict(_xy(result["openmp"])) == {2: pytest.approx(4.0 / 3.0)}  # ≈1.333
        assert dict(_xy(result["hybrid"])) == {4: pytest.approx(4.0 / 1.0)}  # 4.0

    def test_global_anchor_picks_min_t_when_multiple_at_min_N(self):
        """If multiple groups have N=1 entries, the smallest wallclock among them
        is the global anchor.
        """
        df = _df(
            [
                ("a", "serial", 1, 5.0),
                ("b", "openmp1", 1, 4.0),  # min at N=1 → global anchor
                ("c", "openmp1", 2, 2.0),
            ]
        )
        result = _compute_speedup_per_group(
            df,
            t_col="wallclock_s",
            indep_col="n_devices",
            group_col="group",
            baseline_mode="global",
        )
        # Anchor = 4.0. serial @ N=1: 4.0/5.0 = 0.8 (slower than baseline).
        # openmp1 @ N=2: 4.0/2.0 = 2.0.
        assert dict(_xy(result["serial"])) == {1: pytest.approx(0.8)}
        assert dict(_xy(result["openmp1"])) == {1: pytest.approx(1.0), 2: pytest.approx(2.0)}
        # D2 provenance lock: openmp1's N=1 point is the global-anchor row, member_id "b" (t=4.0).
        assert {p[0]: p[2] for p in result["openmp1"]}[1] == "b"

    def test_global_anchor_includes_groups_without_n1(self):
        """Per-group mode would exclude these; global mode includes them."""
        df = _df(
            [
                ("a", "serial", 1, 10.0),
                ("b", "mpi", 2, 5.0),  # no N=1 entry in mpi group
                ("c", "openmp", 4, 4.0),  # no N=1 entry in openmp group
            ]
        )
        result = _compute_speedup_per_group(
            df,
            t_col="wallclock_s",
            indep_col="n_devices",
            group_col="group",
            baseline_mode="global",
        )
        assert "mpi" in result
        assert "openmp" in result
        assert dict(_xy(result["mpi"])) == {2: pytest.approx(2.0)}
        assert dict(_xy(result["openmp"])) == {4: pytest.approx(2.5)}

    def test_global_efficiency_strong_normalizes_by_N(self):
        """Strong efficiency: anchor / (N × t(N))."""
        df = _df(
            [
                ("a", "serial", 1, 4.0),
                ("b", "mpi", 2, 2.0),
            ]
        )
        result = _compute_efficiency_per_group(
            df,
            t_col="wallclock_s",
            indep_col="n_devices",
            group_col="group",
            mode="strong",
            baseline_mode="global",
        )
        # Anchor = 4.0. mpi @ N=2: E = 4.0 / (2 × 2.0) = 1.0 (perfect efficiency).
        assert dict(_xy(result["mpi"])) == {2: pytest.approx(1.0)}

    def test_global_efficiency_weak_does_not_normalize_by_N(self):
        df = _df(
            [
                ("a", "serial", 1, 4.0),
                ("b", "mpi", 2, 2.0),
            ]
        )
        result = _compute_efficiency_per_group(
            df,
            t_col="wallclock_s",
            indep_col="n_devices",
            group_col="group",
            mode="weak",
            baseline_mode="global",
        )
        # Anchor = 4.0. mpi @ N=2: E_weak = 4.0 / 2.0 = 2.0.
        assert dict(_xy(result["mpi"])) == {2: pytest.approx(2.0)}

    def test_global_baseline_invalid_baseline_mode_raises(self):
        df = _df([("a", "serial", 1, 5.0)])
        with pytest.raises(ValueError, match="baseline_mode"):
            _compute_speedup_per_group(
                df,
                t_col="wallclock_s",
                indep_col="n_devices",
                group_col="group",
                baseline_mode="invalid",
            )


# ── _find_perf_node datatree-group resolution ──────────────────────────────


class TestFindPerfNode:
    """A pure-TRITON member consolidates under ``triton_only/performance``;
    the pre-fix reader only tried ``triton/performance`` (a spelling nothing
    writes), so it returned None and the sub contributed zero rows -> the
    ``RuntimeError('No data for benchmarking ...')`` smoke crash (2026-07-26).
    """

    def _tree(self, group: str):
        import xarray as xr

        perf = xr.Dataset({"Total": ("event_iloc", [12.5])}, coords={"event_iloc": [0]})
        return xr.DataTree.from_dict({f"/member_serial_0_r1/{group}": perf})

    def test_triton_only_performance_node_is_found(self):
        """Pre-fix: returns None (looked in triton/performance)."""
        tree = self._tree("triton_only/performance/summary")
        node = _find_perf_node(tree, "serial_0_r1", "triton")
        assert node is not None
        assert "Total" in node.data_vars

    def test_coupled_tritonswmm_performance_still_found(self):
        """Regression: the coupled path is unchanged."""
        tree = self._tree("tritonswmm/performance/summary")
        node = _find_perf_node(tree, "serial_0_r1", "tritonswmm")
        assert node is not None
        assert "Total" in node.data_vars

    def test_absent_node_returns_none(self):
        """A sub with no performance node still returns None (no raise)."""
        tree = self._tree("swmm_only/swmm_link")
        assert _find_perf_node(tree, "serial_0_r1", "swmm") is None


# ── Phase 6 change (2): model-arm marker-fill / line-dash encoding ──────────


class TestModelArmEncoding:
    """Assert the single-arm model encoding is actually emitted onto the traces.

    Phase 6 change (2): coupled (tritonswmm) => FILLED markers + SOLID connector;
    uncoupled (triton_only) => OPEN markers (``-open`` symbol variant layered on
    the group-type base symbol) + DASHED connector; model_arm=None => the
    pre-change filled/dashed default (protects swmm-only masters). The math suite
    above asserts numeric correctness; this class closes the silent-visual-defect
    gap by inspecting the emitted ``go.Figure`` traces. Passing ``model_arm=`` is
    itself the fail-against-pre-change reachability guard: the pre-change panel
    builders take no ``model_arm`` kwarg, so these calls raise ``TypeError`` there.
    """

    @staticmethod
    def _sens_cfg():
        from hhemt.config.report import SensitivityReportConfig

        return SensitivityReportConfig(independent_vars=["n_devices"])

    @staticmethod
    def _connector_lines(fig):
        # Data-connector lines only; the ideal-reference line (legendgroup="ideal")
        # is not an arm connector and is excluded.
        return [t for t in fig.data if t.mode == "lines" and getattr(t, "legendgroup", None) != "ideal"]

    @staticmethod
    def _marker_traces(fig):
        return [t for t in fig.data if t.mode and "markers" in t.mode]

    def _panel12_fig(self, model_arm):
        from plotly.subplots import make_subplots

        from hhemt.report_renderers._provenance import ProvenanceLog
        from hhemt.report_renderers.sensitivity_benchmarking import (
            _plotly_metric_panel,
        )

        # gpu group, 2 points at distinct indep_value => multi-point, non-serial,
        # so the connector LINE trace is emitted and the base symbol is triangle-up.
        df = pd.DataFrame(
            {
                "group_value": ["gpu", "gpu"],
                "indep_value": [1, 2],
                "wallclock_disp": [10.0, 5.0],
            }
        )
        fig = make_subplots(rows=1, cols=1)
        _plotly_metric_panel(
            fig,
            df,
            y_col="wallclock_disp",
            row=1,
            panel_id="p",
            group_by_var="run_mode",
            sens_cfg=self._sens_cfg(),
            prov=ProvenanceLog(),
            show_in_legend=True,
            model_arm=model_arm,
        )
        return fig

    def _panel34_fig(self, model_arm):
        from plotly.subplots import make_subplots

        from hhemt.report_renderers._provenance import ProvenanceLog
        from hhemt.report_renderers.sensitivity_benchmarking import (
            _plotly_metric_panel_precomputed,
        )

        per_group = {"gpu": [(1.0, 1.0, "member_gpu_0"), (2.0, 2.0, "member_gpu_1")]}
        df_for_groups = pd.DataFrame({"group_value": ["gpu", "gpu"], "sa_id": ["member_gpu_0", "member_gpu_1"]})
        fig = make_subplots(rows=1, cols=1)
        _plotly_metric_panel_precomputed(
            fig,
            per_group,
            df_for_groups=df_for_groups,
            row=1,
            panel_id="p",
            ideal_kind="linear",
            x_max=2.0,
            ideal_label="ideal",
            sens_cfg=self._sens_cfg(),
            prov=ProvenanceLog(),
            show_in_legend=True,
            model_arm=model_arm,
        )
        return fig

    # Iteration 4: these tests previously asserted the Phase-6 arm-conditioned encoding
    # (marker FILL and connector DASH keyed on model_arm). That encoding made the two
    # arms' symbology DISJOINT by construction, which violates the standing requirement
    # that benchmarking symbology be IDENTICAL across models. The requirement was
    # verified once, then silently regressed when the encoding landed, and nothing in
    # the suite caught it -- because the suite asserted the encoding rather than the
    # requirement. These tests now assert the REQUIREMENT, so the regression class
    # cannot recur silently.

    _ARMS = ("coupled", "uncoupled", None)

    @staticmethod
    def _encoding(fig):
        """The figure's symbology as a comparable value: sorted marker symbols + dashes."""
        markers = TestModelArmEncoding._marker_traces(fig)
        lines = TestModelArmEncoding._connector_lines(fig)
        return (
            tuple(sorted(str(t.marker.symbol) for t in markers)),
            tuple(sorted(str(t.line.dash) for t in lines)),
        )

    def test_panel12_symbology_identical_across_every_arm(self):
        # THE requirement: same figure, different arm -> byte-identical symbology.
        encodings = {arm: self._encoding(self._panel12_fig(arm)) for arm in self._ARMS}
        distinct = {enc for enc in encodings.values()}
        assert len(distinct) == 1, "benchmarking symbology must be identical across model arms; got " + repr(encodings)

    def test_panel34_symbology_identical_across_every_arm(self):
        encodings = {arm: self._encoding(self._panel34_fig(arm)) for arm in self._ARMS}
        assert len({enc for enc in encodings.values()}) == 1, (
            "benchmarking symbology must be identical across model arms; got " + repr(encodings)
        )

    def test_no_arm_conditioned_fill_or_dash_survives(self):
        # The specific mechanism that regressed the requirement: an `-open` fill variant
        # keyed on the arm, and a non-constant connector dash. Assert on the MECHANISM as
        # well as the parity, so a future change that breaks parity some OTHER way still
        # fails the test above while this one names the known cause.
        for arm in self._ARMS:
            for fig in (self._panel12_fig(arm), self._panel34_fig(arm)):
                markers = self._marker_traces(fig)
                assert markers, "expected at least one marker trace"
                assert not any(str(t.marker.symbol).endswith("-open") for t in markers), (
                    f"arm-conditioned open-fill survived for model_arm={arm!r}"
                )
                lines = self._connector_lines(fig)
                assert lines, "expected a connector line for the multi-point group"
                assert all(t.line.dash == "solid" for t in lines), (
                    f"connector dash is not the constant single-arm style for {arm!r}"
                )


def _stub_analysis(tmp_path, *, write_csv=True, ledger_value=900.0, perf_total=200.0):
    """Build a stub analysis whose CSV ledger DISAGREES with its datatree, on purpose.

    `ledger_value` (900.0) and `perf_total` (200.0) are deliberately different, and
    `wall_clock_ledger_s` is written into scenario_status.csv even though the renderer
    no longer reads it. That is NOT leftover scaffolding -- it is a DECOY, and it is what
    makes the single-source assertions falsifiable. `_collect_rows` once preferred the
    ledger for `Total`; it now reads every column from the consolidated datatree. With
    the decoy present, asserting 200.0 proves the CSV lost. Remove the decoy and the
    same assertion degenerates to "the datatree value came from the datatree", which no
    bug could ever fail.

    If you change `ledger_value` and observe no effect on any result: that is the
    contract holding, not a broken renderer.
    """
    tree_path = tmp_path / "sensitivity_datatree.zarr"
    ds = xr.Dataset(
        {"Total": ("event_iloc", [perf_total])},
        coords={"event_iloc": [0]},
    )
    xr.DataTree.from_dict({"/member_serial_6_r1/tritonswmm/performance/summary": ds}).to_zarr(
        tree_path, consolidated=False
    )
    if write_csv:
        pd.DataFrame(
            {
                "sa_id": ["serial_6_r1"],
                "event_iloc": [0],
                "wall_clock_ledger_s": [ledger_value],
                "perf_Total": [perf_total],
            }
        ).to_csv(tmp_path / "scenario_status.csv", index=False)
    sub = SimpleNamespace(
        df_sims=pd.DataFrame(index=[0]),
        _get_enabled_model_types=lambda: {"tritonswmm"},
        cfg_analysis=SimpleNamespace(adapter_keys=["tritonswmm"]),
    )
    return SimpleNamespace(
        sensitivity=SimpleNamespace(members={"serial_6_r1": sub}),
        analysis_paths=SimpleNamespace(
            experiment_datatree_zarr=tree_path,
            analysis_dir=tmp_path,
        ),
    )


def test_collect_rows_reads_total_from_datatree_despite_a_conflicting_ledger_csv(tmp_path):
    """SINGLE-SOURCE arm. `Total` comes from the consolidated datatree, NOT from
    scenario_status.csv -- and the CSV present in this fixture carries a CONFLICTING
    wall_clock_ledger_s (900.0 vs the datatree's 200.0) precisely so this can fail.

    Inverted from the retired substitution contract. `_collect_rows` used to prefer the
    ledger for `Total` because the datatree value was wrong on a resumed sim -- a missed
    reset boundary subtracted a whole segment. That defect is fixed at its cause by the
    ledger-driven `resume_steps` join in process_simulation._aggregate_perf_tseries, so
    the rescue is retired and every plotted column now has one source.

    A 900.0 here means the substitution has been reintroduced.
    """
    analysis = _stub_analysis(tmp_path)
    rows, source_paths = _collect_rows(analysis, "performance.Total")
    assert len(rows) == 1
    assert rows[0]["value"] == pytest.approx(200.0), (
        f"expected the datatree value (200.0), got {rows[0]['value']!r} -- the renderer "
        "is sourcing wall_clock_ledger_s again, which mixes a whole-process wall into a "
        "per-category decomposition and plots Total ABOVE Simulation from incommensurable "
        "sources"
    )
    assert not any(p.name == "scenario_status.csv" for p in source_paths), (
        "scenario_status.csv must NOT be a declared source: the renderer no longer reads "
        "it, and declaring an unread file overstates the figure's provenance (ADR-6)"
    )


def test_collect_rows_result_is_unchanged_when_the_ledger_csv_is_absent(tmp_path):
    """SINGLE-SOURCE arm, contrapositive. Removing the CSV entirely must change NOTHING.

    Retargeted from a fallback test. There is no fallback any more, so "degrades to
    performance.Total" is not a property the design has. What IS a property -- and what
    this now pins -- is that the CSV's presence is irrelevant to the result. Paired with
    the test above, the two bracket the contract from both sides: with a conflicting CSV
    and without any CSV, the answer is identically the datatree value.
    """
    with_csv, _ = _collect_rows(_stub_analysis(tmp_path / "a"), "performance.Total")
    without_csv, _ = _collect_rows(_stub_analysis(tmp_path / "b", write_csv=False), "performance.Total")
    assert with_csv[0]["value"] == pytest.approx(200.0)
    assert without_csv[0]["value"] == pytest.approx(with_csv[0]["value"]), (
        "the presence of scenario_status.csv must not influence any plotted value"
    )


def test_collect_rows_reads_simulation_from_datatree_like_every_other_column(tmp_path):
    """SINGLE-SOURCE arm, generalization. `Simulation` is read from the datatree, and
    so is every other column -- no column is special-cased.

    Retargeted. This used to be the NON-OVER-FIRE guard proving the ledger substitution
    was confined to `Total`; with the substitution gone that claim is vacuously true and
    could never fail. What it pins now is the property that replaced it: uniform sourcing.
    The inlined CSV below carries the same conflicting 900.0 decoy as _stub_analysis, so
    a 900.0 result would still catch a reintroduced substitution -- this time one that
    had spread BEYOND `Total`, which is the more damaging direction because it would
    silently zero out `Total - Simulation`.
    """
    tree_path = tmp_path / "sensitivity_datatree.zarr"
    ds = xr.Dataset(
        {"Total": ("event_iloc", [200.0]), "Simulation": ("event_iloc", [150.0])},
        coords={"event_iloc": [0]},
    )
    xr.DataTree.from_dict({"/member_serial_6_r1/tritonswmm/performance/summary": ds}).to_zarr(
        tree_path, consolidated=False
    )
    pd.DataFrame({"sa_id": ["serial_6_r1"], "event_iloc": [0], "wall_clock_ledger_s": [900.0]}).to_csv(
        tmp_path / "scenario_status.csv", index=False
    )
    sub = SimpleNamespace(
        df_sims=pd.DataFrame(index=[0]),
        _get_enabled_model_types=lambda: {"tritonswmm"},
        cfg_analysis=SimpleNamespace(adapter_keys=["tritonswmm"]),
    )
    analysis = SimpleNamespace(
        sensitivity=SimpleNamespace(members={"serial_6_r1": sub}),
        analysis_paths=SimpleNamespace(experiment_datatree_zarr=tree_path, analysis_dir=tmp_path),
    )
    rows, _ = _collect_rows(analysis, "performance.Simulation")
    assert rows[0]["value"] == pytest.approx(150.0)


# ── Axis-group resolution: a label can never describe a column it did not plot ──
#
# THE BLIND SPOT THESE TESTS EXIST TO CLOSE. The shipped defect was a single label,
# derived from `independent_var`, applied under `sharex=True` / `shared_xaxes=True` to
# a four-panel figure whose bottom two panels are keyed on `n_devices`. It was
# INVISIBLE whenever independent_var == 'n_devices', because both halves then plot the
# same quantity. Any assertion on a label STRING inherits that blind spot. Every test
# below that asserts alignment therefore pins DISJOINT top/bottom value sets, so the
# coincidence cannot mask a regression.


def _axis_fixture_cfg(independent_var):
    from hhemt.config.report import SensitivityReportConfig

    return SensitivityReportConfig(independent_vars=[independent_var])


def _disjoint_axis_df():
    """indep_value ∈ {1, 2}; n_devices ∈ {16, 64}. The sets share no member, so a
    panel's x values identify WHICH column it plotted with no ambiguity.

    TWO hardware families, so `_n_hw == 2` and the figure has two columns. A
    single-family fixture cannot check per-column behaviour AT ALL — every assertion
    keyed on `col=1` passes vacuously on the only column that exists — and that is
    exactly what hid the row-1/2 `col=1` pinning defect. The value sets are identical
    across families on purpose: the families must differ in COLUMN, not in x values,
    or an arm-1 failure could not be told from a wrong-family failure.
    """

    def _rows(gv):
        return [
            dict(
                member_id=f"a_{gv}",
                group_value=gv,
                indep_value=1,
                n_devices=16,
                wallclock_s=100.0,
                wallclock_disp=100.0,
                compute_disp=1600.0,
                n_mpi_procs=1,
                config_id=f"a_{gv}",
                n_replicates=1,
            ),
            dict(
                member_id=f"b_{gv}",
                group_value=gv,
                indep_value=2,
                n_devices=64,
                wallclock_s=50.0,
                wallclock_disp=50.0,
                compute_disp=3200.0,
                n_mpi_procs=2,
                config_id=f"b_{gv}",
                n_replicates=1,
            ),
        ]

    return pd.DataFrame(_rows("cpu") + _rows("gpu (a6000)"))


def test_axis_group_label_is_always_derived_from_its_own_variable():
    """The factory is the only sanctioned constructor and it derives the label from
    `source_var`. This is what makes drift unrepresentable rather than unlikely."""
    from hhemt.report_renderers.sensitivity_benchmarking import AxisGroup

    labels = {"n_devices": "Number of Devices (CPUs or GPUs)", "foo": "Foo Label"}
    for x_col, source_var, expected in [
        ("n_devices", "n_devices", "Number of Devices (CPUs or GPUs)"),
        ("indep_value", "foo", "Foo Label"),
        ("indep_value", "analysis.n_mpi_procs", "analysis.n_mpi_procs"),  # fallback
    ]:
        g = AxisGroup.for_var(x_col, source_var, labels)
        assert g.x_col == x_col
        assert g.source_var == source_var
        assert g.label == expected
        assert g.label == labels.get(source_var, source_var)


def test_axis_groups_diverge_when_independent_var_is_not_n_devices():
    """The condition under which the defect was visible. `source_var` differs, so the
    two groups' labels differ, so the two panel pairs cannot share one label."""
    top, bottom = resolve_axis_groups("analysis.n_mpi_procs", _axis_fixture_cfg("analysis.n_mpi_procs"))
    assert top.x_col == "indep_value"
    assert top.source_var == "analysis.n_mpi_procs"
    assert bottom.x_col == "n_devices"
    assert bottom.source_var == "n_devices"
    assert top.label != bottom.label


def test_axis_groups_collapse_when_independent_var_is_n_devices():
    """The condition under which the defect was INVISIBLE, pinned explicitly so a
    future reader cannot mistake the coincidence for the contract."""
    top, bottom = resolve_axis_groups("n_devices", _axis_fixture_cfg("n_devices"))
    assert top.source_var == bottom.source_var == "n_devices"
    assert top.label == bottom.label


@pytest.mark.parametrize(
    # `top_titles` is the expected row-2 x-axis title PER COLUMN, as a literal.
    # It differs by parametrization because device-class qualification applies only
    # where the label map defines a qualified key: `n_devices.cpu`/`.gpu` exist, so
    # that axis names the unit its count denotes; `analysis.n_mpi_procs.*` does not,
    # so the axis keeps its unqualified label -- ranks are ranks in every column, and
    # titling a rank axis `cores` would be false.
    "independent_var, top_values, top_titles",
    [
        ("analysis.n_mpi_procs", {1, 2}, ("analysis.n_mpi_procs", "analysis.n_mpi_procs")),
        ("n_devices", {1, 2}, ("cores", "GPUs")),
    ],
)
def test_plotly_panel_labels_describe_the_column_each_panel_actually_plots(independent_var, top_values, top_titles):
    """THE FALSIFYING TEST.

    Fails whenever a panel's visible x-axis title is not the label of the variable
    whose values that panel plotted. It reads the EMITTED figure -- trace x values and
    per-subplot axis titles -- not a constant, so it cannot be satisfied by a label
    string that happens to match. On pre-fix code it fails on the first parametrization:
    rows 1-2 plot {1, 2} while row 4 plots {16, 64} and carries the title
    'analysis.n_mpi_procs', and rows 1-3 are additionally matched to row 4's axis.
    """
    from hhemt.report_renderers._provenance import ProvenanceLog
    from hhemt.report_renderers.sensitivity_benchmarking import (
        _build_sensitivity_benchmarking_figure,
    )

    cfg = _axis_fixture_cfg(independent_var)
    df = _disjoint_axis_df()
    top, bottom = resolve_axis_groups(independent_var, cfg)
    fig, _ = _build_sensitivity_benchmarking_figure(
        df,
        # Per-family, because rows 3+4 filter the precomputed dicts by hardware family.
        # A family present in `df` but absent here draws an EMPTY column, which is the
        # state the two-column widening first surfaced.
        {
            "cpu": [(16, 1.0, "a"), (64, 2.0, "b")],
            "gpu (a6000)": [(16, 1.0, "a_gpu"), (64, 2.0, "b_gpu")],
        },
        {
            "cpu": [(16, 1.0, "a"), (64, 0.25, "b")],
            "gpu (a6000)": [(16, 1.0, "a_gpu"), (64, 0.25, "b_gpu")],
        },
        wall_unit="s",
        cost_unit="s",
        independent_var=independent_var,
        group_by_var="run_mode",
        sens_cfg=cfg,
        output_path=None,
        source_paths=[],
        analysis_dir=None,
        plotly_js_mode="cdn",
        prov=ProvenanceLog(),
    )

    def _ref(row, col=1):
        return fig.get_subplot(row, col).xaxis.plotly_name.replace("axis", "")

    def _x_values_on(ref):
        """x values of the DATA traces on `ref`.

        The ideal-reference line is EXCLUDED. It is a synthetic S=N / E=1.0 reference
        the renderer draws from x=1 to x=x_max regardless of where the data starts, so
        it carries an x=1 that belongs to no column and would defeat the containment
        test. `legendgroup="ideal"` is the discriminator because production sets it at
        exactly one site (sensitivity_benchmarking.py, the sole ideal-trace emission);
        every other legendgroup is a group_value.

        Widening the expected set to admit 1.0 instead was REJECTED: 1.0 is a legitimate
        value of both candidate columns, so admitting it would let a top-keyed trace pass
        the bottom-pair assertion and would trade away the falsifying property.
        """
        out = set()
        for tr in fig.data:
            if getattr(tr, "x", None) is None or tr.legendgroup == "ideal":
                continue
            if (tr.xaxis or "x") == ref:
                out.update(float(v) for v in tr.x)
        return out

    def _visible_title(row, col=1):
        """The title a reader sees for this panel's GROUP: follow `matches` to the
        group leader, because a matched axis renders no title of its own."""
        ax = fig.get_subplot(row, col).xaxis
        if ax.matches:
            for r in (1, 2, 3, 4):
                for c in range(1, 4):
                    try:
                        cand = fig.get_subplot(r, c)
                    except Exception:
                        continue
                    if cand is None:
                        continue
                    if cand.xaxis.plotly_name.replace("axis", "") == ax.matches:
                        return cand.xaxis.title.text
        return ax.title.text

    # The fixture carries TWO hardware families, so every arm below runs per COLUMN.
    # Column order is `sorted(..., key=lambda f: (f != "cpu", f))` in the renderer:
    # cpu first, then GPU tokens. The expected bottom titles are LITERALS, not
    # recomputed via `AxisGroup.for_var`: recomputing with the same function production
    # uses would move both sides together, so a wrong qualified lookup would satisfy
    # the assertion -- tautologically green, which is the property this test exists to
    # deny. Arms 1 and 3 are UNCHANGED.
    _cols = ((1, "cores"), (2, "GPUs"))

    # --- TOP GROUP: rows 1+2 plot the configured independent_var, and are labelled by it.
    for row in (1, 2):
        for col, _ in _cols:
            plotted = _x_values_on(_ref(row, col))
            assert plotted, f"row {row} col {col} plotted nothing"
            assert plotted <= {float(v) for v in top_values}, (
                f"row {row} col {col} plotted {plotted}, which is not the independent_var "
                f"value set {top_values} -- the top pair is keyed on the wrong column"
            )
            assert _visible_title(row, col) == top_titles[col - 1], (
                f"row {row} col {col} is titled {_visible_title(row, col)!r}, expected "
                f"{top_titles[col - 1]!r} -- the top group's per-column label is wrong"
            )

    # --- BOTTOM GROUP: rows 3+4 plot n_devices, labelled by the DEVICE-CLASS-QUALIFIED
    # label for that column -- `cores` on the CPU column, `GPUs` on a GPU column. The
    # unqualified group label is carried by no column once the rows are faceted.
    for row in (3, 4):
        for col, expected_title in _cols:
            plotted = _x_values_on(_ref(row, col))
            assert plotted, f"row {row} col {col} plotted nothing"
            assert plotted <= {16.0, 64.0}, (
                f"row {row} col {col} plotted {plotted}, which is not the n_devices "
                "value set {16.0, 64.0} -- the scaling pair is keyed on the wrong column"
            )
            assert _visible_title(row, col) == expected_title, (
                f"row {row} col {col} is titled {_visible_title(row, col)!r}, expected "
                f"{expected_title!r} -- the per-column qualified label did not reach this axis"
            )

    # --- The two groups must be INDEPENDENT: no top-row axis may match a bottom-row axis.
    bottom_refs = {_ref(3), _ref(4)}
    for row in (1, 2):
        assert (fig.get_subplot(row, 1).xaxis.matches or _ref(row)) not in bottom_refs, (
            f"row {row} is linked to a scaling-panel axis; the top pair would be forced onto the n_devices range"
        )


def test_matplotlib_panels_form_two_independent_shared_groups_with_their_own_labels():
    """matplotlib counterpart: two share-groups, boundary-row labels only, and no
    cross-group link. `Axes.sharex()` does not hide tick labels, so the suppression on
    rows 1 and 3 is asserted here rather than assumed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hhemt.report_renderers.sensitivity_benchmarking import (
        _apply_matplotlib_axis_groups,
    )

    cfg = _axis_fixture_cfg("analysis.n_mpi_procs")
    top, bottom = resolve_axis_groups("analysis.n_mpi_procs", cfg)
    fig, (ax_wall, ax_cost, ax_speedup, ax_eff) = plt.subplots(4, 1, sharex=False)
    try:
        _apply_matplotlib_axis_groups(ax_wall, ax_cost, ax_speedup, ax_eff, top=top, bottom=bottom)
        shared = ax_wall.get_shared_x_axes()
        assert shared.joined(ax_wall, ax_cost)
        assert ax_speedup.get_shared_x_axes().joined(ax_speedup, ax_eff)
        assert not shared.joined(ax_wall, ax_eff)
        assert ax_cost.get_xlabel() == top.label
        assert ax_eff.get_xlabel() == bottom.label
        assert ax_wall.get_xlabel() == ""
        assert ax_speedup.get_xlabel() == ""
    finally:
        plt.close(fig)


def test_axis_split_does_not_change_the_scaling_computation():
    """FQ4 regression pin: `bottom.x_col` is the same column the retired bare literal
    named, so speedup/efficiency values are byte-identical across the change."""
    cfg = _axis_fixture_cfg("analysis.n_mpi_procs")
    _, bottom = resolve_axis_groups("analysis.n_mpi_procs", cfg)
    assert bottom.x_col == "n_devices"
    df = pd.DataFrame(
        [
            # The identity column is `sa_id`, NOT `member_id`: the member-vocabulary rename
            # deliberately left this column's NAME alone, because it interoperates BY VALUE
            # with `df_status` / `scenario_status.csv` and the `override_force_rerun` API key.
            # `sensitivity_benchmarking._MEMBER_KEY` is the single definition and it is "sa_id".
            dict(sa_id="a", group_value="cpu", n_devices=1, wallclock_s=100.0),
            dict(sa_id="b", group_value="cpu", n_devices=4, wallclock_s=25.0),
        ]
    )
    via_group = _compute_speedup_per_group(
        df,
        t_col="wallclock_s",
        indep_col=bottom.x_col,
        group_col="group_value",
        baseline_mode="global",
    )
    via_literal = _compute_speedup_per_group(
        df,
        t_col="wallclock_s",
        indep_col="n_devices",
        group_col="group_value",
        baseline_mode="global",
    )
    assert via_group == via_literal


# --- Marker colour is the RUN MODE axis -------------------------------------
#
# The user's corrected ruling, after reversing an earlier hardware-keyed reading:
# "3 run modes are DIFFERENT COLORS... GPU is kind of like a run mode since it's serial
# or MPI only, no threading, so each GPU hardware gets its own color." So the colour
# axis carries six values on the real matrix -- serial / openmp / mpi / hybrid and one
# per GPU hardware token. Hardware stays the axis for COLUMN layout and BASELINE
# anchoring; these tests pin only colour.
#
# Each of these fails against the ORIGINAL mode-keyed implementation as well as against
# the hardware-keyed interlude, because the original pinned only four run modes and let
# `openmp` and `mpi` fall into an `all_groups`-derived tail -- which both made them
# set-dependent and landed them on the palette's black and yellow.

_REAL_MATRIX_GROUPS = ["serial", "openmp", "mpi", "hybrid", "gpu (a6000)", "gpu (a100-80)"]

#: Okabe-Ito entries that are poor thin-line colours on white. Duplicated from the
#: module under test ON PURPOSE: a test that imported the constant would pass no matter
#: what the module put in it, which is the tautology this pair of colours already caused
#: once.
_WEAK = {"#F0E442", "#000000"}


def _bench_palette():
    from hhemt.config.report import SensitivityReportConfig

    return SensitivityReportConfig(independent_vars=["n_devices"]).palette


_DECOMP_KW = {
    "mpi": dict(is_gpu_group=False, is_hybrid_group=False),
    "openmp": dict(is_gpu_group=False, is_hybrid_group=False),
    "hybrid": dict(is_gpu_group=False, is_hybrid_group=True),
    "serial": dict(is_gpu_group=False, is_hybrid_group=False),
    "gpu (a6000)": dict(is_gpu_group=True, is_hybrid_group=False),
    "gpu (a100-80)": dict(is_gpu_group=True, is_hybrid_group=False),
}


def _colour_of(gv, pal=None):
    from hhemt.report_renderers.sensitivity_benchmarking import _decomposition_color

    return _decomposition_color(gv, pal or _bench_palette(), **_DECOMP_KW[gv])


def test_every_decomposition_on_the_real_matrix_gets_its_own_colour():
    """Four decompositions in, four distinct colours out.

    Asserted as a cardinality over the SET rather than pairwise, so a scheme that merges
    any two reddens regardless of which two. The denominator is FOUR, not the six run
    modes the predecessor asserted: the user ruled colour onto the decomposition axis, so
    the two GPU tokens no longer carry colours of their own.
    """
    from hhemt.report_renderers.sensitivity_benchmarking import _DECOMPOSITION_STYLE

    colours = {g: _colour_of(g) for g in _REAL_MATRIX_GROUPS}
    assert len(set(colours.values())) == len(_DECOMPOSITION_STYLE), f"decompositions share colours: {colours}"


def test_colour_and_symbol_are_locked_one_to_one():
    """The user's ruling, as a bijection: each SYMBOL has its own COLOUR.

    Asserted over the MAP here; the emitted-figure half lives in
    `test_sensitivity_benchmarking_symbology.py`, which is where a defect in the CALL
    SITES would show. Both directions are checked -- a map with four symbols and three
    colours and a map with three symbols and four colours are different defects, and a
    one-sided count catches only one of them.
    """
    from hhemt.report_renderers.sensitivity_benchmarking import _DECOMPOSITION_STYLE

    pairs = set(_DECOMPOSITION_STYLE.values())
    symbols = {sym for sym, _idx in pairs}
    indices = {idx for _sym, idx in pairs}
    assert len(pairs) == len(_DECOMPOSITION_STYLE), f"two decompositions share a style: {pairs}"
    assert len(symbols) == len(pairs), f"a symbol is reused across colours: {sorted(pairs)}"
    assert len(indices) == len(pairs), f"a palette slot is reused across symbols: {sorted(pairs)}"


def test_no_decomposition_takes_the_palettes_black_or_yellow():
    """The measured defect of the original mode-keyed implementation, still guarded.

    `openmp` resolved to #000000 and `mpi` to #F0E442 -- not by choice, but as the residue
    of falling outside a canonical tuple into a derived tail. That mechanism is gone, but
    the guard is MORE load-bearing than it was: point colour IS line colour now, so a weak
    line slot degrades the primary encoding rather than one incidental fill.
    """
    rendered = {_colour_of(g) for g in _REAL_MATRIX_GROUPS}
    assert not (rendered & _WEAK), f"weak line colours in the rendered set: {sorted(rendered & _WEAK)}"


def test_a_gpu_token_shares_colour_and_symbol_with_cpu_mpi():
    """The SUPERSEDED clause, inverted and pinned.

    `[Q161]`(1) fixed colour as the run-mode axis and gave each GPU hardware a colour of
    its own; the user retired that. Hardware is carried by the COLUMN and by nothing else,
    so a GPU MPI run and a CPU MPI run now share BOTH channels and are told apart by their
    column. Pinned in both channels, because a change that moved only the symbol would
    leave the legend key many-to-one over colour -- the state this replaced.
    """
    from hhemt.report_renderers.sensitivity_benchmarking import _decomposition_symbol

    for gv in ("gpu (a6000)", "gpu (a100-80)"):
        assert _colour_of(gv) == _colour_of("mpi"), f"{gv} does not share CPU-MPI's colour"
        assert _decomposition_symbol(gv, **_DECOMP_KW[gv]) == _decomposition_symbol("mpi", **_DECOMP_KW["mpi"]), (
            f"{gv} does not share CPU-MPI's symbol"
        )


def test_every_decomposition_is_absolutely_set_independent():
    """The strongest form: there is no group set to depend on.

    The predecessor could assert this only for the four CPU modes, because the GPU half of
    the vocabulary was open and derived its slot from the supplied set. The decomposition
    vocabulary is closed at four literal indices, so the guarantee is now unconditional
    and covers the GPU tokens too -- and the parameter that carried the dependence is
    gone, which is why this asserts the SIGNATURE rather than sampling frames.
    """
    import inspect

    from hhemt.report_renderers.sensitivity_benchmarking import _decomposition_color

    params = set(inspect.signature(_decomposition_color).parameters)
    assert not (params & {"all_groups", "color_groups", "groups"}), (
        f"_decomposition_color reacquired a group-set parameter: {sorted(params)}"
    )


def test_a_palette_too_short_for_the_declared_indices_raises():
    """Overflow is unreachable through the group set and REACHABLE through the palette.

    The predecessor warned when the run-mode count outgrew the palette; the vocabulary is
    closed now, so that cannot happen. What a user CAN still do is supply a short custom
    `palette`, and a silently wrapped index would make one colour mean two decompositions
    -- the same harm, so it raises rather than warns.
    """
    import pytest

    from hhemt.report_renderers.sensitivity_benchmarking import _DECOMPOSITION_STYLE

    highest = max(idx for _sym, idx in _DECOMPOSITION_STYLE.values())
    short = _bench_palette()[:highest]
    with pytest.raises(ValueError, match="palette has"):
        for gv in _REAL_MATRIX_GROUPS:
            _colour_of(gv, pal=short)


def test_reaching_a_weak_line_slot_is_announced():
    """Still reachable, because `sens_cfg.palette` is user-supplied.

    The declared indices are measured against the Okabe-Ito ordering; a caller may reorder
    the palette so a decomposition lands on yellow or black. Announced, because that is
    precisely how `openmp` and `mpi` acquired black and yellow the first time without
    anyone choosing it.
    """
    import warnings

    pal = list(_bench_palette())
    pal[0] = "#000000"  # a weak slot where `hybrid` indexes
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rendered = {_colour_of(g, pal=tuple(pal)) for g in _REAL_MATRIX_GROUPS}
    assert rendered & _WEAK, f"fixture no longer reaches a weak slot; rendered {sorted(rendered)}"
    assert any("poor LINE colour" in str(w.message) for w in caught), (
        f"weak slot reached with no warning; warnings seen: {[str(w.message) for w in caught]}"
    )


def test_colour_axis_and_column_axis_are_deliberately_different_axes():
    """Colour is the decomposition; columns are hardware. The two must NOT be the same
    partition, or the ruling has silently re-collapsed colour onto hardware.

    The denominator moved 6 -> 4 with the ruling; the INVARIANT did not. Four is now
    strictly fewer than the six group values, which is the point: several group values
    share one colour precisely because they share one decomposition.
    """
    from hhemt.report_renderers.sensitivity_benchmarking import _hardware_family

    n_colours = len({_colour_of(g) for g in _REAL_MATRIX_GROUPS})
    n_hw = len({_hardware_family(g) for g in _REAL_MATRIX_GROUPS})
    assert (n_colours, n_hw) == (
        4,
        3,
    ), f"expected 4 decomposition colours over 3 hardware families; got {n_colours} and {n_hw}"


def _scaling_frame(*, include_serial: bool = True) -> pd.DataFrame:
    """Two hardware families, replicates at min-N, and two configs at one N.

    Fixture for the `_compute_scaling_series` group below -- the four panel-3/4
    series extracted from `render()`. Every member of that group names the ONE
    mutant it uniquely kills; a member that kills no mutant another member does
    not already kill is padding and does not belong there.

    Shaped so the three anchor/averaging decisions in `_compute_scaling_series`
    each produce a DIFFERENT number, which is what makes the assertions below
    discriminating rather than merely true:

    * cpu family min-N (`serial`, n=1) carries replicates 100.0 / 110.0, so the
      RAW anchor (100.0) and an AVERAGED anchor (105.0) differ.
    * `hybrid` at n=4 carries two configs -- cfgA averaging to 50.0 and cfgB at
      45.0 -- so the per-N minimum over AVERAGED configs (45.0) differs from the
      per-N minimum over RAW rows (40.0).
    * the gpu family anchors at 20.0 while the cpu family anchors at 100.0, so a
      per-family anchor and a global-serial anchor differ by 5x.
    """
    rows = []
    if include_serial:
        rows += [
            dict(sa_id="s0", group_value="serial", n_devices=1, config_id="serial-1", wallclock_s=100.0),
            dict(sa_id="s1", group_value="serial", n_devices=1, config_id="serial-1", wallclock_s=110.0),
        ]
    rows += [
        dict(sa_id="h0", group_value="hybrid", n_devices=4, config_id="hyb-A", wallclock_s=40.0),
        dict(sa_id="h1", group_value="hybrid", n_devices=4, config_id="hyb-A", wallclock_s=60.0),
        dict(sa_id="h2", group_value="hybrid", n_devices=4, config_id="hyb-B", wallclock_s=45.0),
        dict(sa_id="g0", group_value="gpu (a100-80)", n_devices=1, config_id="gpu-1", wallclock_s=20.0),
        dict(sa_id="g1", group_value="gpu (a100-80)", n_devices=1, config_id="gpu-1", wallclock_s=24.0),
        dict(sa_id="g2", group_value="gpu (a100-80)", n_devices=2, config_id="gpu-2", wallclock_s=15.0),
    ]
    return pd.DataFrame(rows)


def test_scaling_line_anchor_is_the_raw_minimum_not_the_replicate_average():
    """The line and the markers divide ONE anchor, and it is the RAW minimum.

    Uniquely kills the mutant that gives the two series DIFFERENT anchors -- the
    defect the block comment warns about, where a shared colour and legendgroup
    assert to the reader that two differently-normalised series are one thing.
    Also kills the mutant that resolves the single anchor from `_df_avg`.

    Under a RAW anchor the reference group's own line begins marginally BELOW
    1.0 (100/105) while its fastest raw MARKER sits exactly at 1.0. Under an
    AVERAGED anchor those two numbers swap: the line lands at 1.0 and the marker
    at 1.05, i.e. a point floating above its own reference. Asserting `== 1.0`
    for the line is therefore an assertion against the CORRECT behaviour.
    """
    speedup_pg, _eff_pg, speedup_all, _eff_all = _compute_scaling_series(_scaling_frame())

    line_serial = _xy(speedup_pg["serial"])
    assert line_serial == [(1, pytest.approx(100.0 / 105.0))], (
        f"serial line must divide the RAW anchor (100.0) by the REPLICATE MEAN (105.0); got {line_serial}"
    )
    marker_ys = [y for _n, y, _m in speedup_all["serial"]]
    assert max(marker_ys) == pytest.approx(1.0), (
        f"the fastest raw run at min-N must be exactly self-anchored; got {marker_ys}"
    )
    assert max(marker_ys) <= 1.0 + 1e-12, "no marker may float above its own family reference"


def test_scaling_line_takes_the_per_n_minimum_over_replicate_averaged_configs():
    """Kills the mutant that builds the line from raw rows instead of `_df_avg`.

    At n=4 the averaged winner is cfgB (45.0) but the raw winner is one cfgA
    replicate (40.0). The line must report the averaged winner, and it must
    carry exactly one vertex per device count -- the all-rows line this replaced
    plotted x = [1,1,2,2,3,3] rather than [1,2,3].
    """
    speedup_pg, _eff_pg, _speedup_all, _eff_all = _compute_scaling_series(_scaling_frame())

    assert _xy(speedup_pg["hybrid"]) == [(4, pytest.approx(100.0 / 45.0))], (
        "the line vertex must be the best AVERAGED config (45.0), not the luckiest raw run (40.0)"
    )
    gpu_ns = [n for n, _y in _xy(speedup_pg["gpu (a100-80)"])]
    assert gpu_ns == [1, 2], f"the line carries one vertex per device count; got x = {gpu_ns}"


def test_scaling_anchor_is_per_hardware_family_not_a_global_serial_anchor():
    """Kills the mutant that anchors every group on the serial baseline.

    The gpu family anchors on its OWN min-N raw minimum (20.0), so gpu at n=2
    reads 20/15 = 1.33. A global-serial anchor reads 100/15 = 6.67 -- a
    cross-hardware performance ratio dressed as a scaling speedup.
    """
    speedup_pg, _eff_pg, _speedup_all, _eff_all = _compute_scaling_series(_scaling_frame())

    gpu_at_2 = dict(_xy(speedup_pg["gpu (a100-80)"]))[2]
    assert gpu_at_2 == pytest.approx(20.0 / 15.0), (
        f"gpu must anchor on the gpu family's own 20.0, not the serial 100.0; got {gpu_at_2}"
    )
    assert gpu_at_2 != pytest.approx(100.0 / 15.0)


def test_scaling_markers_keep_every_raw_row_and_share_the_line_anchor():
    """EVERY raw row reaches the marker series, and they share one anchor.

    Uniquely kills the mutant that de-duplicates the raw rows per device count;
    also kills the mutant that feeds the averaged frame to the marker calls. The
    markers exist to keep the replicate spread visible, so their count is the RAW
    row count per group -- a de-duplicated marker series still plots plausible
    points and hides exactly the spread the series was added to show.
    """
    _speedup_pg, _eff_pg, speedup_all, _eff_all = _compute_scaling_series(_scaling_frame())

    assert [len(speedup_all[g]) for g in ("serial", "hybrid", "gpu (a100-80)")] == [
        2,
        3,
        3,
    ], "markers must carry every raw row, not one point per averaged config"
    # Anchor-FREE by construction: y is proportional to 1/wallclock, so y*t recovers
    # the shared anchor whatever its value. Stated this way the assertion is about
    # WHICH ROWS reach the marker series, and the anchor's identity stays the
    # exclusive subject of the raw-minimum test above -- one property per member.
    _t = {"h0": 40.0, "h1": 60.0, "h2": 45.0}
    products = {round(y * _t[m], 9) for _n, y, m in speedup_all["hybrid"]}
    assert len(products) == 1, f"every hybrid marker must divide ONE shared anchor; got y*t = {products}"


def test_scaling_efficiency_divides_the_speedup_by_the_device_count():
    """Kills the mutant that passes kind='speedup' to both metric calls.

    E(N) = anchor / (N * t(N)) = S(N) / N, so the two series coincide only at
    N=1 -- which is why the assertion is made at N=2 and N=4.
    """
    speedup_pg, strong_eff_pg, _speedup_all, _eff_all = _compute_scaling_series(_scaling_frame())

    eff_gpu = dict(_xy(strong_eff_pg["gpu (a100-80)"]))
    spd_gpu = dict(_xy(speedup_pg["gpu (a100-80)"]))
    assert eff_gpu[2] == pytest.approx(spd_gpu[2] / 2), f"E(2) must be S(2)/2; got {eff_gpu[2]} vs {spd_gpu[2]}"
    assert eff_gpu[1] == pytest.approx(spd_gpu[1]), "E(1) and S(1) coincide by construction"
    eff_hyb = dict(_xy(strong_eff_pg["hybrid"]))
    assert eff_hyb[4] == pytest.approx(dict(_xy(speedup_pg["hybrid"]))[4] / 4)


def test_scaling_falls_back_to_the_serial_anchor_when_no_family_resolves(monkeypatch):
    """Kills the mutant that drops the else arm (or re-uses the family anchor there).

    The arm is selected by monkeypatching `_resolve_family_baselines` to {} rather
    than by hoping a contrived frame reaches it -- an emptied-family frame that
    still resolves ONE family silently takes the if arm and the test then asserts
    nothing about the code it names. The two arms are told apart BY VALUE: gpu at
    n=2 reads 1.33 under the per-family anchor and 6.67 under the serial anchor.
    """
    monkeypatch.setattr(sb, "_resolve_family_baselines", lambda *a, **k: {})
    speedup_pg, strong_eff_pg, speedup_all, efficiency_all = _compute_scaling_series(_scaling_frame())

    gpu_marker_at_2 = [y for n, y, _m in speedup_all["gpu (a100-80)"] if n == 2]
    assert gpu_marker_at_2 == [pytest.approx(100.0 / 15.0)], (
        f"the else arm anchors on the serial baseline (100.0); got {gpu_marker_at_2}"
    )
    assert dict(_xy(speedup_pg["gpu (a100-80)"]))[2] == pytest.approx(100.0 / 15.0)
    assert dict(_xy(strong_eff_pg["gpu (a100-80)"]))[2] == pytest.approx(100.0 / (2 * 15.0))
    assert isinstance(efficiency_all, dict)


def test_scaling_marker_series_are_none_when_neither_a_family_nor_a_serial_anchor_resolves(monkeypatch):
    """Kills the mutant that returns {} instead of None for the marker series.

    `_render_plotly_branch` treats None as "draw no marker trace" and a dict as
    "draw these points", so the two are not interchangeable. Each of the four
    returns is asserted SEPARATELY -- a single `not speedup_all` collapses {} and
    None onto one boolean and cannot see the difference it exists to test.
    """
    monkeypatch.setattr(sb, "_resolve_family_baselines", lambda *a, **k: {})
    speedup_pg, strong_eff_pg, speedup_all, efficiency_all = _compute_scaling_series(
        _scaling_frame(include_serial=False)
    )

    assert speedup_all is None
    assert efficiency_all is None
    assert isinstance(speedup_pg, dict)
    assert isinstance(strong_eff_pg, dict)
    assert speedup_pg == {}, "with no serial group the else arm's line series is empty, not absent"


def test_the_wallclock_safe_allowlist_admits_barrier_synchronized_columns_at_both_domains():
    """The sole gate on the headline benchmarking axis, asserted over membership and over principle.

    `_WALLCLOCK_SAFE_COLS` is the ONLY thing standing between a config value and a mislabelled
    wallclock axis: `report_config.sensitivity.dependent_var` is a bare `str` with no `Literal`
    and no column-vocabulary validator, and `_collect_rows` resolves
    `dependent_var.split(".", 1)[1]` against whatever the tree carries. It had zero coverage
    before this test, which is why its membership could widen or narrow unobserved.

    ADMISSION IS TWO CONJUNCTS AND THE REFUSALS ARE WHAT MAKE THAT FALSIFIABLE. Barrier-
    synchronized (`Total` / `Simulation` / `Init`, each closing at TRITON's pre-checkpoint
    barrier) AND evaluated over a domain a duration can be read from -- the published max over
    ranks, or the `_coherent` read at the single rank attaining max(Total). Every category column
    fails conjunct 1; every `_min` column fails conjunct 2 by being the FASTEST rank, i.e. a lower
    bound on the phase rather than its wallclock.

    `SWMM_STEP` IS ASSERTED REFUSED BY NAME because it is the one near-miss. Its bracket sits
    inside the solver's rank-0 guard, so max(Rank) is exact rather than an upper bound -- the
    stipulation `wallclock reduction uses max over rank` carries that exception -- and it is
    STILL not a phase wallclock, because the bracket spans two index remaps and a per-timestep
    side-file append besides the solve. A future reader who rediscovers the exactness must not
    read it as an argument for admission.
    """
    expected = {
        "performance.Total",
        "performance.Simulation",
        "performance.Init",
        "performance.Total_coherent",
        "performance.Simulation_coherent",
        "performance.Init_coherent",
    }
    assert set(sb._WALLCLOCK_SAFE_COLS) == expected, (
        "the wallclock-safe allowlist moved; it is the sole gate on the headline benchmarking "
        "figure, so any membership change is a deliberate decision and belongs in this pin"
    )

    for col in ("Total", "Simulation", "Init"):
        assert f"performance.{col}" in sb._WALLCLOCK_SAFE_COLS, f"{col} is barrier-synchronized"
        assert f"performance.{col}_coherent" in sb._WALLCLOCK_SAFE_COLS, (
            f"{col}_coherent is {col} read at one real rank and is the form whose children close "
            "their level; refusing it is what kept a coherent axis unplottable"
        )

    # Every `_min` column is refused -- the fastest rank is a lower bound, not a wallclock.
    for col in PERF_VARS:
        assert f"performance.{col}_min" not in sb._WALLCLOCK_SAFE_COLS, (
            f"{col}_min is the FASTEST rank; plotting it as wallclock understates the job, which "
            "is the same mislabel class as a category upper bound in the opposite direction"
        )

    # Every category column is refused, at BOTH the published and the coherent domain: conjunct 1
    # fails, so conjunct 2 cannot rescue it.
    for col in set(PERF_VARS) - {"Total", "Simulation", "Init"}:
        assert f"performance.{col}" not in sb._WALLCLOCK_SAFE_COLS, f"{col} is per-category cost"
        assert f"performance.{col}_coherent" not in sb._WALLCLOCK_SAFE_COLS, (
            f"{col}_coherent is coherent but not barrier-synchronized; coherence fixes WHICH rank, "
            "not whether the quantity is an elapsed duration"
        )

    assert "performance.SWMM_STEP" not in sb._WALLCLOCK_SAFE_COLS, (
        "SWMM_STEP's max(Rank) is exact because its bracket is rank-0-only, but the bracket also "
        "spans two remaps and a side-file append, so it is not a phase wallclock"
    )
    assert "performance.SWMM_STEP_coherent" not in sb._WALLCLOCK_SAFE_COLS
