"""Tests for the cross-sim byte-identity check (``eda/cross_sim_identity.py``).

The problem: a sensitivity master runs one model under several compute configurations, and a
result that changes with the configuration is a defect rather than a finding. The check under
test compares each member's FLAT per-scenario summaries against a reference member bit-for-bit.
These tests pin what that comparison ranges over, which member it is referenced to, and which of
its three outcomes — AGREE, DISAGREE, NOT-EVALUATED — a given input produces.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from hhemt.eda import EdaResult, check_cross_sim_identity
from hhemt.eda.cross_sim_identity import (
    NOT_EVALUATED,
    _ref_rank,
    _references_by_family,
    compare_variable_exact,
)

# ---- Non-sensitivity skip + graceful-absent (BOTH build) and the build-free kernel ----
#
# The first member, `test_non_sensitivity_returns_skipped`, reaches a BUILT fixture and compiles on a cold cache, via
# `synth_multi_sim_analysis_cached` (`retrieve_synth_multi_sim_test_case`); it does not carry `slow`, so an
# `-m "not slow"` selection does NOT exclude it — deselect it by node id to run this file where compiling is not
# permitted. `test_validate_analysis_graceful_absent` reads the multisim golden and the sensitivity tests below read
# the sensitivity golden, so neither compiles. The three `compare_variable_exact` / `_combine_cells` members take no
# fixture and run anywhere.


def test_non_sensitivity_returns_skipped(synth_multi_sim_analysis_cached):
    """A non-sensitivity analysis yields a skipped N/A verdict, no artifact."""
    result = check_cross_sim_identity(synth_multi_sim_analysis_cached)
    assert isinstance(result, EdaResult)
    assert result.skipped is True
    assert result.artifact_path is None
    assert result.verdict is not None
    assert result.verdict.passed is True
    assert result.verdict.level == "aggregate"
    assert "N/A" in result.verdict.summary


@pytest.mark.contract("eda-cross-sim-identity")
@pytest.mark.requires_snakemake_subprocess
@pytest.mark.slow
def test_validate_analysis_graceful_absent(golden_multisim_analysis):
    """No eda/ dir -> no EDA row; validate_analysis is unchanged from today.

    Uses the built (post-consolidate) multisim fixture because validate_analysis
    runs the 7 core checks (check_system_setup reads the DEM); the merge of EDA
    verdicts is graceful-absent when no eda/ dir exists, so the report carries no
    Byte identity across compute configurations row."""
    from hhemt.analysis_validation import validate_analysis

    report = validate_analysis(golden_multisim_analysis)
    assert not any(c.name == "Byte identity across compute configurations" for c in report.checks)


def test_compare_variable_exact_identical_and_divergent():
    """Kernel-level proof of BOTH outcomes with no solver build (the passed=False
    case the sensitivity-master test cannot deterministically force).

    Identical arrays (incl. matched NaN) -> identical True, max_abs_diff 0.0.
    A single perturbed cell -> identical False, finite max_abs_diff, dtype/coord
    still matched (the divergence is value-only, mirroring last-ULP FP drift)."""
    coords = {"x": [0, 1, 2], "y": [0, 1]}
    base = xr.DataArray(
        np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]),
        dims=("x", "y"),
        coords=coords,
    )
    # Identical (matched NaN counts as equal under equal_nan=True).
    res_same = compare_variable_exact(base, base.copy(deep=True))
    assert res_same["identical"] is True
    assert res_same["dtype_match"] is True
    assert res_same["coord_match"] is True
    assert res_same["max_abs_diff"] == 0.0

    # Divergent: perturb one cell by one ULP-scale delta.
    perturbed = base.copy(deep=True)
    perturbed.values[1, 0] = 2.0 + 1e-12
    res_diff = compare_variable_exact(base, perturbed)
    assert res_diff["identical"] is False
    assert res_diff["coord_match"] is True
    assert res_diff["dtype_match"] is True
    assert res_diff["max_abs_diff"] > 0.0


def test_compare_variable_exact_coord_mismatch_fails_closed():
    """A different coordinate set fails closed (coord_match False, not comparable)."""
    a = xr.DataArray(np.array([1.0, 2.0]), dims=("link_id",), coords={"link_id": [10, 11]})
    b = xr.DataArray(np.array([1.0, 2.0]), dims=("link_id",), coords={"link_id": [10, 99]})
    res = compare_variable_exact(a, b)
    assert res["identical"] is False
    assert res["coord_match"] is False


def test_combine_cells_single_and_multi():
    """Regression for the artifact-assembly helper _combine_cells (the stitch the
    operator 2-row validation run tripped on Rivanna). A single 1x1 (member_id, event_iloc)
    cell — the minimal native+container suite, one non-reference sub + one event — is the
    DEGENERATE combine_by_coords case (raises "Could not find any dimension coordinates"
    on the Rivanna py3.11 xarray). The helper returns the lone cell directly there and
    still hypercube-stitches N>=2. The sensitivity golden has
    multiple subs, so it never exercised the single-cell path."""
    from hhemt.eda.cross_sim_identity import _combine_cells

    cell = xr.DataArray(0.0).expand_dims({"sa_id": ["container"], "event_iloc": [0]})
    # Single cell: must return the lone array intact (no combine_by_coords degeneracy).
    single = _combine_cells([cell])
    assert single.sel(sa_id="container", event_iloc=0).item() == 0.0
    assert list(single["sa_id"].values) == ["container"]

    # N>=2 across member_id: assembled into the (member_id, event_iloc) grid (manual build, no
    # combine_by_coords) with values placed at the right coords.
    cell2 = xr.DataArray(1.0).expand_dims({"sa_id": ["native_dup"], "event_iloc": [0]})
    multi = _combine_cells([cell, cell2])
    assert set(multi["sa_id"].values) == {"container", "native_dup"}
    assert multi.sel(sa_id="container", event_iloc=0).item() == 0.0
    assert multi.sel(sa_id="native_dup", event_iloc=0).item() == 1.0

    # N>=2 across event_iloc for one sub: grid spans both events.
    ev0 = xr.DataArray(0.0).expand_dims({"sa_id": ["c"], "event_iloc": [0]})
    ev1 = xr.DataArray(2.5).expand_dims({"sa_id": ["c"], "event_iloc": [1]})
    grid = _combine_cells([ev0, ev1])
    assert list(grid["event_iloc"].values) == [0, 1]
    assert grid.sel(sa_id="c", event_iloc=1).item() == 2.5

    # Bool dtype (the `identical__{var}` artifact) is preserved through the manual build.
    b0 = xr.DataArray(True).expand_dims({"sa_id": ["c"], "event_iloc": [0]})
    b1 = xr.DataArray(False).expand_dims({"sa_id": ["c"], "event_iloc": [1]})
    bgrid = _combine_cells([b0, b1])
    assert bgrid.dtype == bool
    assert bool(bgrid.sel(sa_id="c", event_iloc=0)) is True
    assert bool(bgrid.sel(sa_id="c", event_iloc=1)) is False


# ---- Slow tier (one real build, session-cached): summaries-present sensitivity ----


@pytest.mark.contract("eda-cross-sim-identity")
@pytest.mark.requires_snakemake_subprocess
@pytest.mark.slow
def test_sensitivity_master_identical_passes(golden_sensitivity_analysis):
    """On a benchmarking sensitivity master whose subs vary ONLY compute config,
    every tracked variable is bit-identical and the verdict passes; the artifact
    + verdict JSON are written under {analysis_dir}/eda/.

    Substrate: golden_sensitivity_analysis (tests/fixtures/golden_trees.py) extracts the committed sensitivity
    golden, a finished master at the f_consolidate_experiment_complete state with per-member summaries on disk.
    The equality presupposes that the golden's four compute modes carry bit-identical values; if a future
    golden stops doing so, the response is to RE-SCOPE this to 'the check ran and
    returned a well-formed verdict + artifact', never to relax the equality in place —
    a relaxed equality is a check that cannot fail."""
    analysis = golden_sensitivity_analysis
    result = check_cross_sim_identity(analysis)
    assert result.skipped is False
    assert result.verdict is not None
    assert result.verdict.passed is True, result.verdict.summary
    assert result.plot_id == "eda_cross_sim_identity"
    assert result.artifact_path is not None and result.artifact_path.exists()
    # Manifest sidecar present + plot_id stamped + source paths declared.
    manifest = result.artifact_path.parent / f"{result.plot_id}.manifest.json"
    assert manifest.exists()
    payload = json.loads(manifest.read_text())
    assert payload["plot_id"] == result.plot_id
    assert payload["output_format"] == "data"
    assert payload["source_paths_relative"]
    # Verdict JSON round-trips the CheckResult fields.
    verdict_json = result.artifact_path.parent / f"{result.plot_id}.verdict.json"
    assert verdict_json.exists()
    vp = json.loads(verdict_json.read_text())
    assert vp["name"] == "Byte identity across compute configurations"
    assert vp["passed"] is True
    # This check is the one PRECISION-BEARING verdict in the suite: it compares the
    # FLAT per-scenario summaries, where max_flood_depth is float32. It must declare
    # that, or the renderer shows an unqualified green tick meaning "identical to
    # within float32 rounding" -- the defect that shipped. An unstamped check renders
    # a plain pass by design, so losing this stamp fails SILENTLY; that is precisely
    # why it is pinned here and not left to the renderer's default.
    assert vp["instrument"] == "summary_tier"
    assert vp["detection_floor"] == pytest.approx(float(np.finfo(np.float32).eps))
    assert result.verdict.applicable is True


@pytest.mark.contract("eda-cross-sim-identity")
@pytest.mark.requires_snakemake_subprocess
@pytest.mark.slow
def test_sensitivity_master_across_family_characterizes(golden_sensitivity_analysis):
    """Across-family (``within_family=False``): the verdict NEVER asserts equality.

    Whether or not the subs are bit-identical, the across-family verdict is
    passed=True and its summary discloses the bounded divergence (the boundary IS
    the contribution). The persisted artifact + verdict JSON are still written
    under {analysis_dir}/eda/, and the verdict's name/contract is unchanged — only
    passed/summary/details semantics branch on within_family."""
    analysis = golden_sensitivity_analysis
    result = check_cross_sim_identity(analysis, within_family=False)
    assert result.skipped is False
    assert result.verdict is not None
    # Across-family, a disclosed divergence is a PASS: the bound is the result, not a failure.
    assert result.verdict.passed is True, result.verdict.summary
    assert "haracterized divergence" in result.verdict.summary
    assert result.verdict.name == "Byte identity across compute configurations"
    assert result.artifact_path is not None and result.artifact_path.exists()
    # The persisted verdict JSON round-trips the (passed=True) across-family verdict.
    verdict_json = result.artifact_path.parent / f"{result.plot_id}.verdict.json"
    assert verdict_json.exists()
    vp = json.loads(verdict_json.read_text())
    assert vp["passed"] is True


@pytest.mark.contract("eda-cross-sim-identity")
@pytest.mark.requires_snakemake_subprocess
@pytest.mark.slow
def test_verdict_surfaces_in_validate_analysis(golden_sensitivity_analysis):
    """A persisted EDA verdict is merged into validate_analysis()'s ValidationReport."""
    from hhemt.analysis_validation import validate_analysis

    analysis = golden_sensitivity_analysis
    check_cross_sim_identity(analysis)
    report = validate_analysis(analysis)
    eda_checks = [c for c in report.checks if c.name == "Byte identity across compute configurations"]
    assert len(eda_checks) == 1
    assert eda_checks[0].level == "aggregate"


@pytest.mark.contract("eda-cross-sim-identity")
@pytest.mark.requires_snakemake_subprocess
@pytest.mark.slow
def test_identity_group_partition_persisted(golden_sensitivity_analysis):
    """The additive byte-identity PARTITION (identity_group) is persisted into the artifact.

    Producer contract: identity_group is int32 with dims `("sa_id",)`. The coordinate the
    artifact binds is named `sa_id` — that is the name every assertion below reads — while the
    attribute keys describing the same axis are named for the MEMBER (`reference_member_id`,
    `reference_member_id_by_family`, and the `ref_member_id` detail-row field). The two names
    denote one axis and only `sa_id` is ever a coordinate; nothing else in this file says so, so
    it is said here. identity_group is computed from the FLAT summaries via
    compare_variable_exact (NOT the consolidated tree) and emitted over the NON-reference
    members only (purely additive), with the reference's own label carried in the
    reference_group attr. Two subs share a label iff byte-identical on the config-diff
    variables at every event -- so on a bit-identical master (verdict passed) every sub +
    the reference collapse to ONE group."""
    analysis = golden_sensitivity_analysis
    result = check_cross_sim_identity(analysis)
    ds = xr.open_zarr(result.artifact_path, consolidated=False)

    # Structural contract.
    assert "identity_group" in ds
    assert ds["identity_group"].dtype == np.int32
    assert ds["identity_group"].dims == ("sa_id",)
    assert (ds["identity_group"].values >= 0).all()
    # Purely additive: identity_group shares the existing artifact vars' (non-reference) `sa_id`
    # coord; the reference is carried separately as an attr, not in the label array.
    assert "reference_member_id" in ds.attrs
    ref_id = str(ds.attrs["reference_member_id"])
    assert ref_id not in {str(s) for s in ds["sa_id"].values}
    assert "reference_group" in ds.attrs
    assert int(ds.attrs["reference_group"]) >= 0

    # Behavioral contract, gated on bit-reproducibility (same decision rule as the identical
    # test): when the verdict is passed (all subs byte-identical to the reference), the whole
    # partition -- including the reference's own label -- collapses to a single group.
    if result.verdict.passed:
        labels = set(int(v) for v in ds["identity_group"].values)
        labels.add(int(ds.attrs["reference_group"]))
        assert labels == {int(ds.attrs["reference_group"])}, (
            f"bit-identical master must be one identity group, got labels {labels}"
        )


def test_tracked_vars_are_actually_emitted_names() -> None:
    """TRACKED_VARS must name EMITTED data_vars, not cf_conventions attribute keys.

    Defect (2026-07-21): the tuple carried ``max_full_flow_ratio`` /
    ``max_full_depth_ratio`` — defined in cf_conventions.py:121,127 but emitted
    NOWHERE. Because the comparison loops ``continue`` past absent vars, all three
    consumers (check_cross_sim_identity, compute_sensitivity, and the REQ-1 reproduction
    check in scripts/experiments/doi_emitter_and_ingestion_verification.py) silently
    compared 2 of 4 variables, and a cross-hardware reproduction claim was certified
    without conduit capacity ever being compared. The emitted names
    live in constants.LST_COL_HEADERS_LINK_FLOW_SUMMARY and are what the renderers
    consume (per_sim_conduit_flow.py:120,555).
    """
    from hhemt.constants import LST_COL_HEADERS_LINK_FLOW_SUMMARY
    from hhemt.eda.cross_sim_identity import TRACKED_VARS

    for dead in ("max_full_flow_ratio", "max_full_depth_ratio"):
        assert dead not in TRACKED_VARS, (
            f"{dead} is a cf_conventions attribute key, not an emitted data_var; "
            f"including it makes the identity check silently skip that variable"
        )
    for live in ("max_over_full_flow", "max_over_full_depth"):
        assert live in TRACKED_VARS, f"{live} is emitted but not tracked"
        assert live in LST_COL_HEADERS_LINK_FLOW_SUMMARY, (
            f"{live} is tracked but is not in the emitted-name registry — re-ground "
            f"TRACKED_VARS against list(ds.data_vars) of a real summary zarr"
        )


def test_every_tracked_var_has_cf_attributes() -> None:
    """A tracked variable with no CF entry ships unitless in a CF-1.13 dataset.

    ``cf_conventions.apply_cf_attributes`` gives unmapped vars a ``long_name`` ONLY
    (auto-generated by ``_auto_long_name``), so a variable can be reproduction-critical
    and still publish with no ``units`` and no ``standard_name``. Found 2026-07-21: the
    EMITTED conduit-capacity names had zero entries while curated metadata sat under
    two names emitted nowhere, so every published dataset declared Conventions=CF-1.13
    while shipping those variables unlabelled. Pin the two registries together.
    """
    from hhemt.cf_conventions import _CF_VARIABLE_MAP
    from hhemt.eda.cross_sim_identity import TRACKED_VARS

    missing = [v for v in TRACKED_VARS if v not in _CF_VARIABLE_MAP]
    assert not missing, (
        f"tracked but unlabelled in _CF_VARIABLE_MAP: {missing} — these publish with "
        f"an auto-generated long_name and no units"
    )


class _StubCfg:
    """Minimal stand-in for a sub's cfg_analysis — only the compute attrs _ref_rank reads."""

    def __init__(self, run_mode, n_gpus=0, n_mpi_procs=0, n_omp_threads=0, n_nodes=0):
        self.run_mode = run_mode
        self.n_gpus = n_gpus
        self.n_mpi_procs = n_mpi_procs
        self.n_omp_threads = n_omp_threads
        self.n_nodes = n_nodes


class _StubSub:
    def __init__(self, cfg):
        self.cfg_analysis = cfg


def test_reference_rank_selects_serial_over_lexicographically_earlier_gpu():
    """The reference is the SERIAL-CPU sub, not the lexicographically-first member_id.

    The retired rule sorted on member_id alone, which on the real compute-config sweep selected
    `gpu_0_r1` — making every reported difference a difference-from-a-GPU-run rather than
    from the serial oracle. This fixture reproduces that adversarial shape deliberately:
    the GPU member_id sorts FIRST lexicographically and the serial member_id sorts LAST, so the
    assertion discriminates the new rule from the old one rather than passing under both.
    """
    items = [
        ("a_gpu_0_r1", _StubSub(_StubCfg("gpu", n_gpus=1))),
        ("m_mpi_8_r1", _StubSub(_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1))),
        ("z_serial_0_r1", _StubSub(_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1))),
    ]
    ordered = sorted(items, key=_ref_rank)
    assert ordered[0][0] == "z_serial_0_r1", (
        f"reference must be the serial-CPU sub even when its member_id sorts last; got {ordered[0][0]}"
    )
    # Pre-fix control: member_id-only ordering picks the GPU sub, so the two rules disagree on
    # this fixture. Without this the test could not distinguish "serial won" from "serial
    # happened to sort first anyway".
    assert sorted(items, key=lambda kv: kv[0])[0][0] == "a_gpu_0_r1"


def test_reference_rank_tiebreaks_are_ordered_as_documented():
    """Among non-serial subs: ascending nodes, then GPUs, then MPI x OMP, then member_id.

    Pins the rule's LATER terms. Without this only the leading serial term is covered, and
    a regression in the tiebreak would move the starred reference between renders of the
    same data while the serial assertion above still passed.
    """
    items = [
        ("b_gpu_3", _StubSub(_StubCfg("gpu", n_gpus=3))),
        ("a_gpu_1", _StubSub(_StubCfg("gpu", n_gpus=1))),
        ("c_gpu_2", _StubSub(_StubCfg("gpu", n_gpus=2))),
    ]
    assert [member for member, _ in sorted(items, key=_ref_rank)] == ["a_gpu_1", "c_gpu_2", "b_gpu_3"]

    # member_id is the FINAL tiebreak, reached only when every compute term ties.
    tied = [
        ("z_gpu_1", _StubSub(_StubCfg("gpu", n_gpus=1))),
        ("a_gpu_1", _StubSub(_StubCfg("gpu", n_gpus=1))),
    ]
    assert [member for member, _ in sorted(tied, key=_ref_rank)] == ["a_gpu_1", "z_gpu_1"]


# ---- Per-family reference selection (strict path) ----
#
# Fast tier, no solver build and no HPC: the harness stubs the three surfaces
# check_cross_sim_identity touches on a sub (`cfg_analysis`, `process._MODE_CONFIG` +
# `process._retrieve_combined_output`, `analysis_paths.analysis_dir`) and the two it touches on the
# master (`cfg_analysis.toggle_sensitivity_analysis`, `sensitivity.members`). Divergence has to
# be synthetic for these arms either way — no real solver emits a controlled one-ULP difference on
# demand — so a fast stub is strictly better than a slow fixture here: it runs on every change, and
# CI is CPU-only so a GPU family cannot be materialized any other way.
#
# Why the existing slow tier does not cover this: BOTH real fixtures are single-hardware-family.
# _write_synth_sensitivity_csv is mpi/openmp/hybrid/serial with n_gpus=[0,0,0,0] -> one 'cpu' family;
# container_validation_suite.csv is four rows all run_mode=gpu -> one 'gpu' family. In a single
# family the per-family reference IS the global reference, so every slow test in this file is a
# provable no-op under per-family referencing. Their green is a regression check, never
# evidence the change works.

_DEPTH_MODE = "tritonswmm"
_LINK_MODE = "tritonswmm_swmm_link"

#: One float32 ULP at 1.0 — the EXACT magnitude of every GPU-vs-serial-CPU tuple that per-family
#: referencing stops failing, and (see test_within_family_cpu_divergence_still_fails) the magnitude
#: that must STILL be fatal within a family. Pinning one number to both roles is what makes
#: "we re-referenced" and "we widened tolerance" distinguishable outcomes rather than two
#: stories about the same green suite.
_ULP32 = float(np.finfo(np.float32).eps)


def _summaries(depth_bump: float = 0.0):
    """The flat per-scenario summaries a sub returns, optionally perturbed by `depth_bump`.

    Two modes so the partition signature (_PARTITION_VARS = max_flood_depth, max_flow) is fully
    populated. max_flood_depth is float32 to match the on-disk dtype the detection floor is derived
    from; the link-mode var is float64, as in the real pipeline.
    """
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    depth = xr.Dataset(
        {"max_flood_depth": (("event_iloc", "y", "x"), (base + np.float32(depth_bump))[None, :, :])},
        coords={"event_iloc": [0], "y": [0, 1], "x": [0, 1]},
    )
    link = xr.Dataset(
        {"max_flow": (("event_iloc", "link_id"), np.array([[5.0, 6.0]], dtype="float64"))},
        coords={"event_iloc": [0], "link_id": ["c1", "c2"]},
    )
    return {_DEPTH_MODE: depth, _LINK_MODE: link}


class _StubProcess:
    """Stands in for TRITONSWMM_analysis_post_processing.

    _MODE_CONFIG must be reachable via the live `.process` instance (never module-level) and
    _retrieve_combined_output must raise FileNotFoundError on an absent mode — that is the
    existence guard _enabled_modes keys on.
    """

    _MODE_CONFIG = {_DEPTH_MODE: None, _LINK_MODE: None}

    def __init__(self, datasets):
        self._datasets = datasets

    def _retrieve_combined_output(self, mode):
        if mode not in self._datasets:
            raise FileNotFoundError(mode)
        return self._datasets[mode]


class _Paths:
    def __init__(self, d):
        self.analysis_dir = d


class _Sub:
    def __init__(self, cfg, datasets, d):
        self.cfg_analysis = cfg
        self.process = _StubProcess(datasets)
        self.analysis_paths = _Paths(d)


class _MasterCfg:
    toggle_sensitivity_analysis = True


class _Sens:
    def __init__(self, subs):
        self.members = subs


class _Master:
    def __init__(self, subs, d):
        self.cfg_analysis = _MasterCfg()
        self.sensitivity = _Sens(subs)
        self.analysis_paths = _Paths(d)


def _master(tmp_path, spec):
    """Build a stub sensitivity master from {member_id: (cfg, depth_bump)}.

    Each sub gets a real on-disk analysis_dir because the emitted provenance source path is
    `{member_dir}/analysis_datatree.zarr`; that file need not exist (_validate_source_path
    accepts a non-existent path, and the `.zarr` suffix clears the directory-as-source gate anyway).
    """
    subs = {}
    for member_id, (cfg, bump) in spec.items():
        d = tmp_path / member_id
        d.mkdir(parents=True, exist_ok=True)
        # Materialize the flat summary tier at its real relative layout
        # ({sim}/processed/{STEM}_summary.{ext}, scenario.py:372,444) so the
        # declaration _summary_paths globs is non-empty. Contents are irrelevant:
        # _validate_source_path gates on path SHAPE, and nothing in this file's
        # fast tier opens a summary file -- _StubProcess returns datasets directly.
        # BOTH KINDS are materialized: a .nc FILE and a .zarr STORE, so each clause
        # of _summary_paths' predicate has a witness here.
        _proc = d / "sims" / "s0" / "processed"
        _proc.mkdir(parents=True, exist_ok=True)
        (_proc / "TRITONSWMM_TRITON_summary.nc").touch()
        # One summary as a zarr STORE -- a DIRECTORY -- because
        # target_processed_output_type defaults to "zarr" (config/analysis.py:692).
        # Without this every test exercises only the is_file() clause of
        # _summary_paths' predicate, and narrowing it back to is_file() alone --
        # which declares NOTHING on the default config -- stays green.
        _zarr = _proc / "TRITONSWMM_SWMM_link_summary.zarr"
        _zarr.mkdir(exist_ok=True)
        (_zarr / ".zgroup").write_text("{}")
        subs[member_id] = _Sub(cfg, _summaries(bump), d)
    root = tmp_path / "master"
    root.mkdir(parents=True, exist_ok=True)
    return _Master(subs, root)


def test_references_by_family_partitions_cpu_and_gpu():
    """Each hardware family gets its OWN _ref_rank winner (the CPU one is not the GPU one).

    Adversarial by construction, in the same style as the _ref_rank tests above: the GPU member_id sorts
    FIRST lexicographically and the serial member_id sorts LAST, so a rule that merely returned the
    global winner would produce {'cpu': 'z_serial_0_r1'} alone and fail the equality. The trailing
    control pins that the global winner is still serial, so the two rules are visibly different
    on this fixture rather than coincidentally equal.
    """
    items = [
        ("a_gpu_0_r1", _StubSub(_StubCfg("gpu", n_gpus=1))),
        ("b_gpu_1_r1", _StubSub(_StubCfg("gpu", n_gpus=4))),
        ("m_mpi_8_r1", _StubSub(_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1))),
        ("z_serial_0_r1", _StubSub(_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1))),
    ]
    ordered = sorted(items, key=_ref_rank)
    assert _references_by_family(ordered) == {"cpu": "z_serial_0_r1", "gpu": "a_gpu_0_r1"}
    assert ordered[0][0] == "z_serial_0_r1"


def test_references_by_family_single_family_is_todays_reference():
    """On a SINGLE-family master the per-family reference IS the former global reference.

    Both real fixtures are single-family, so this is the guard that keeps their verdicts bit-identical
    if the family predicate is ever changed. The two frames are transcribed from the fixtures rather
    than invented: the synth compute-config sweep (_write_synth_sensitivity_csv) and the
    container-validation suite CSV. The container case additionally pins that _ref_rank's final
    lexicographic tiebreak still selects `container_1g` once serial-first and device count both tie.
    """
    synth = [
        ("0", _StubSub(_StubCfg("mpi", n_mpi_procs=2, n_omp_threads=1, n_nodes=1))),
        ("1", _StubSub(_StubCfg("openmp", n_mpi_procs=1, n_omp_threads=2, n_nodes=1))),
        ("2", _StubSub(_StubCfg("hybrid", n_mpi_procs=2, n_omp_threads=2, n_nodes=1))),
        ("3", _StubSub(_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1, n_nodes=1))),
    ]
    assert _references_by_family(sorted(synth, key=_ref_rank)) == {"cpu": "3"}

    container = [
        ("native_1g", _StubSub(_StubCfg("gpu", n_gpus=1, n_mpi_procs=1, n_omp_threads=1, n_nodes=1))),
        ("container_1g", _StubSub(_StubCfg("gpu", n_gpus=1, n_mpi_procs=1, n_omp_threads=1, n_nodes=1))),
        ("native_2g", _StubSub(_StubCfg("gpu", n_gpus=2, n_mpi_procs=2, n_omp_threads=1, n_nodes=1))),
        ("container_2g", _StubSub(_StubCfg("gpu", n_gpus=2, n_mpi_procs=2, n_omp_threads=1, n_nodes=1))),
    ]
    ordered_c = sorted(container, key=_ref_rank)
    assert _references_by_family(ordered_c) == {"gpu": "container_1g"}
    assert ordered_c[0][0] == "container_1g"


def test_within_family_cpu_divergence_still_fails(tmp_path):
    """PRESERVATION GUARD — DO NOT DELETE OR RELAX. A CPU-vs-CPU divergence MUST still fail the verdict.

    This is a PRESERVATION test: it is green both before and after the per-family change, and that
    is the point. Per-family referencing re-references the comparison; it does not widen it.
    Without this arm, "the false GPU FAILs are gone" and "the strict path was silently
    widened" are indistinguishable outcomes — both produce a passing verdict on the campaign,
    and the second is exactly what rejecting a within_family=False flip was meant to avoid.

    The magnitude is load-bearing: the perturbation is ONE float32 ULP, bit-for-bit the same
    max_abs_diff as every GPU-family tuple per-family referencing stops failing. So the pair
    of assertions states the fix's actual semantics — the same magnitude that is no longer
    compared ACROSS families is still fatal WITHIN one. Any tolerance added to the strict
    path turns this red.
    """
    master = _master(
        tmp_path,
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "mpi_8_r1": (_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1), _ULP32),
        },
    )
    result = check_cross_sim_identity(master)
    assert result.skipped is False
    assert result.verdict.passed is False, result.verdict.summary
    rows = [d for d in result.verdict.details if d.get("variable") == "max_flood_depth"]
    assert rows, result.verdict.details
    assert {r["sa_id"] for r in rows} == {"mpi_8_r1"}
    # The divergent row names the family reference it was measured against, not just a member_id.
    assert {r["ref_member_id"] for r in rows} == {"serial_0_r1"}
    ds = xr.open_zarr(result.artifact_path, consolidated=False)
    mad = float(np.max(ds["max_abs_diff__max_flood_depth"].sel(sa_id="mpi_8_r1").values))
    assert mad == pytest.approx(_ULP32)


def test_cross_family_gpu_divergence_no_longer_fails(tmp_path):
    """A GPU sub diverging from serial-CPU by one float32 ULP no longer fails — and KEEPS its row.

    Before per-family referencing this verdict was `passed=False` with '1 (member, event,
    variable) tuple(s) diverged from reference member_id=serial_0_r1' — the two false FAIL
    cells on the combined report's errors-and-warnings page, in miniature.

    The second half is the part that matters structurally. The lone GPU sub is its own family's
    reference, so it self-compares and stays in the artifact's `sa_id` coord with identical=True /
    max_abs_diff=0.0. Had the change excluded EVERY family reference from the loop instead of only
    the primary one, this sub would vanish from the coord, _config_diff._identity_labels would have
    no label for the 1-GPU group, and — because _config_diff re-references every GPU group to that
    group — the whole GPU half of the config-diff identity column would render 'differs'. These
    assertions are what make that design decision falsifiable from the test suite.
    """
    master = _master(
        tmp_path,
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "mpi_8_r1": (_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1), 0.0),
            "gpu_0_r1": (_StubCfg("gpu", n_gpus=1), _ULP32),
        },
    )
    result = check_cross_sim_identity(master)
    assert result.verdict.passed is True, result.verdict.summary
    ds = xr.open_zarr(result.artifact_path, consolidated=False)
    member_ids = {str(s) for s in np.atleast_1d(ds["sa_id"].values)}
    assert "gpu_0_r1" in member_ids
    assert bool(np.all(ds["identical__max_flood_depth"].sel(sa_id="gpu_0_r1").values))
    assert float(np.max(ds["max_abs_diff__max_flood_depth"].sel(sa_id="gpu_0_r1").values)) == 0.0


def test_artifact_member_id_coord_excludes_only_the_primary_reference(tmp_path):
    """EXACTLY ONE sub is excluded from the artifact's `sa_id` coord, whatever the family count.

    The coordinate is `sa_id`; this callable's own name says `member_id` and is wrong about it.
    The name is load-bearing elsewhere and is not renamed here — read the assertions, which bind
    `ds["sa_id"]`.

    Stated as a coord-membership invariant on purpose. The downstream symptom of breaking it is a
    false 'differs' in a renderer two modules away (_config_diff), which nobody would trace back to
    this loop; the invariant is checkable right here. The companion assertion pins the
    per-family reference map, which is pure disclosure — _config_diff still folds back only the
    single scalar `reference_member_id`, and that contract is deliberately unchanged.
    """
    master = _master(
        tmp_path,
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "mpi_8_r1": (_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1), 0.0),
            "gpu_0_r1": (_StubCfg("gpu", n_gpus=1), _ULP32),
            "gpu_1_r1": (_StubCfg("gpu", n_gpus=4), _ULP32),
        },
    )
    result = check_cross_sim_identity(master)
    ds = xr.open_zarr(result.artifact_path, consolidated=False)
    member_ids = {str(s) for s in np.atleast_1d(ds["sa_id"].values)}
    all_ids = {"serial_0_r1", "mpi_8_r1", "gpu_0_r1", "gpu_1_r1"}
    assert member_ids == all_ids - {str(ds.attrs["reference_member_id"])}
    assert json.loads(ds.attrs["reference_member_id_by_family"]) == {
        "cpu": "serial_0_r1",
        "gpu": "gpu_0_r1",
    }


def test_across_family_path_keeps_one_global_reference(tmp_path):
    """within_family=False is NOT partitioned — it keeps ONE global reference.

    That arm exists precisely to measure the cross-boundary bound, so partitioning it would make it
    measure WITHIN-family divergence and label the result 'across-family'. The disclosed bound would
    silently become a different quantity under the same name — a wrong number, not a missing one.
    This is the arm most likely to be lost to a future 'why is the family logic conditional?'
    simplification, which is why the map is asserted to be exactly {'all': <global ref>} rather than
    merely non-empty, and why the bound is asserted to be strictly positive.
    """
    master = _master(
        tmp_path,
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "gpu_0_r1": (_StubCfg("gpu", n_gpus=1), _ULP32),
        },
    )
    result = check_cross_sim_identity(master, within_family=False)
    assert result.verdict.passed is True
    assert "haracterized divergence" in result.verdict.summary
    ds = xr.open_zarr(result.artifact_path, consolidated=False)
    assert json.loads(ds.attrs["reference_member_id_by_family"]) == {"all": "serial_0_r1"}
    bounds = [d for d in result.verdict.details if d.get("variable") == "max_flood_depth"]
    assert bounds and bounds[0]["max_abs_diff"] > 0.0


def test_declared_sources_are_the_summary_tier_not_the_consolidated_store(tmp_path):
    """The SHIPPED provenance record names files this member opens, not one it never opens.

    Pre-fix RED on the middle assertion: the declaration is exactly
    `{member_dir}/analysis_datatree.zarr`, which `check_cross_sim_identity` never opens
    (the flat-summary stipulation forbids it). Anchored on the ABSENCE of that store -- a
    property that exists in both the pre-fix and post-fix worlds -- rather than on the
    summary filenames, which cannot exist pre-fix and would make this green by construction
    whatever the code did.

    Asserts `opened is a subset of declared`, never the converse: `_summary_paths` globs the
    sub's whole summary tier and therefore over-declares by design (~4x), so a
    declared-subset-of-opened assertion would be red on correct code.

    Reads the manifest sidecar rather than the returned EdaResult, for two reasons: the
    dataclass carries no source_paths field, and the sidecar is the artifact the bundle
    harvest actually consumes. Asserts over the raw relative STRINGS rather than Path
    objects because this module imports json and not pathlib.Path, and adding an import to
    serve one assertion is a wider change than the assertion needs.
    """
    master = _master(tmp_path, {"serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0)})
    result = check_cross_sim_identity(master)

    sidecar = result.artifact_path.with_suffix(".manifest.json")
    assert sidecar.exists(), f"no manifest sidecar beside {result.artifact_path}"
    declared = json.loads(sidecar.read_text())["source_paths_relative"]

    assert declared, "the member declared no sources at all"
    assert not any(p.endswith("analysis_datatree.zarr") for p in declared), (
        f"declares the consolidated store this member never opens: {declared}"
    )
    assert all("processed" in p and "_summary" in p for p in declared), (
        f"declared a path outside the flat summary tier: {declared}"
    )


# ---- The CROSS-ARM comparison instrument ----
#
# Fast tier, no solver build and no HPC. Both arm roots are materialized on tmp_path with
# REAL zarr summary stores whose data_var set reproduces the real link summary's — the
# at-risk pair-derived reductions AND the structurally-immune `.rpt` max-PREFIX columns
# CO-RESIDENT in one Dataset, which is the property that makes the enumerated instrument
# blind rather than empty (measured on
# ~/.cache/hhemt/.../processed/TRITONSWMM_SWMM_link_summary.zarr, 14 data_vars).

_PIN_P = "b1ff26892d95"
_PIN_OTHER = "e53c2fa01a64"

#: The real link summary's data_var set, split by whether the pair rule admits it.
_AT_RISK_BASES = ("capacity_setting", "flow", "link_depth", "velocity")
_IMMUNE_COLS = ("max_flow", "max_over_full_depth", "max_over_full_flow", "max_velocity")


def _link_summary(*, truncate: str | None = None, drop_pair: str | None = None) -> xr.Dataset:
    """A link summary shaped like the real one.

    ``truncate`` names ONE at-risk base whose ``_max`` is LOWERED while its ``_last`` is left
    untouched — which IS the resume-defect signature: the true maximum fell outside the
    retained window, so the reduction is low while the final-step value is unaffected. It is
    not a synthetic one-ULP bump; it is the mechanism under test.

    ``drop_pair`` names ONE at-risk base whose ``_max``/``_last`` pair is OMITTED, producing
    an artifact whose PAIR-DERIVED set is a strict subset of the other side's. That is the
    model-path spelling asymmetry (``capacity_setting`` vs ``capacity``) in its smallest
    reproducible form, and it is what a one-sided derivation NARROWS over instead of
    refusing.
    """
    data = {}
    for i, base in enumerate(_AT_RISK_BASES):
        if base == drop_pair:
            continue
        mx = 10.0 + i
        if base == truncate:
            mx = 6.0 + i  # the maximum that survived a 36-step window
        data[f"{base}_max"] = (("event_iloc", "link_id"), np.array([[mx, mx + 0.5]], dtype="float64"))
        data[f"{base}_last"] = (("event_iloc", "link_id"), np.array([[1.0 + i, 1.5 + i]], dtype="float64"))
    for j, col in enumerate(_IMMUNE_COLS):
        # IMMUNE: written from the .rpt TLinkStats family, which provably round-trips, so
        # these are IDENTICAL on both sides even when the reduction is truncated. That is
        # exactly why an instrument enumerating them cannot fail on this defect.
        data[col] = (("event_iloc", "link_id"), np.array([[100.0 + j, 101.0 + j]], dtype="float64"))
    return xr.Dataset(data, coords={"event_iloc": [0], "link_id": ["c1", "c2"]})


#: The real TRITON summary's eight data_vars, measured on
#: ~/.cache/hhemt/.../processed/TRITONSWMM_TRITON_summary.zarr. NONE of them pairs: the
#: `_last`-shaped column is `flood_depth_last_tstep`, which ends `_last_tstep` and not `_last`,
#: and there is no `flood_depth_max`. Exactly ONE of the eight is a `TRACKED_VARS` member.
_TRITON_VARS = (
    "final_surface_flood_volume",
    "max_unit_discharge",
    "max_flood_depth",
    "time_of_max_unit_discharge",
    "time_of_max_flood_depth",
    "unit_discharge_x_at_time_of_max_unit_discharge",
    "unit_discharge_y_at_time_of_max_unit_discharge",
    "flood_depth_last_tstep",
)


def _triton_summary(*, perturb: str | None = None) -> xr.Dataset:
    """A TRITON summary shaped like the real one: eight vars on the `(y, x)` raster grid.

    ``perturb`` names ONE variable to shift. Its DEFAULT CALLER perturbs a variable that is
    NOT `max_flood_depth`, which is the whole point: `max_flood_depth` is the only one of the eight
    the hand-named floor reached, so a divergence anywhere else is invisible to the
    pre-repair instrument and visible to the repaired one.
    """
    data = {}
    for i, name in enumerate(_TRITON_VARS):
        v = 10.0 + i
        if name == perturb:
            v += 1.0
        data[name] = (("event_iloc", "y", "x"), np.array([[[v, v + 0.5]]], dtype="float64"))
    return xr.Dataset(data, coords={"event_iloc": [0], "y": [0], "x": [0, 1]})


def _perf_summary() -> xr.Dataset:
    """A perf summary shaped like the real one: wall-clock columns, no pair, no raster grid.

    The bit-identity gate excludes this artifact BY NAME: it is a TIMING artifact, deliberately
    outside a bit-identity criterion because wall clock is not reproducible. It is built here
    so the fail-closed third branch has a real negative control rather than an invented one.
    """
    return xr.Dataset(
        {
            n: (("event_iloc",), np.array([1.0 + i], dtype="float64"))
            for i, n in enumerate(("Total", "Simulation", "Init"))
        },
        coords={"event_iloc": [0]},
    )


def _write_arm(
    root, layout, *, pin, suffixes=("0", "1"), truncate_on=(), drop_pair=None, stamp_only=None, triton_perturb_on=None
):
    """Materialize an arm root at the NAMED layout with per-member stamped stores.

    ``drop_pair`` omits one at-risk pair from EVERY member's summary on this side, so the two
    sides' pair-derived sets are UNEQUAL. ``stamp_only`` restricts the stamp to the named
    suffixes, producing the PARTIALLY-stamped arm whose stamp is uniform over the members
    that carry one and absent on the rest.
    """
    from hhemt.eda.cross_sim_identity import _LAYOUT_PREFIX, MEMBER_LAYOUTS

    top = MEMBER_LAYOUTS[layout].split("/")[0]
    for suffix in suffixes:
        member = root / top / f"{_LAYOUT_PREFIX[layout]}{suffix}"
        proc = member / "sims" / "event_index.0" / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        ds = _link_summary(
            truncate=truncate_on[0] if (suffix in truncate_on[1:] and truncate_on) else None,
            drop_pair=drop_pair,
        )
        ds.to_zarr(proc / "TRITONSWMM_SWMM_link_summary.zarr", mode="w", consolidated=False)
        # OPT-IN and default OFF, so every pre-existing caller's arm is byte-identical and the
        # provenance-row assertions keyed on `n_at_risk == 4` keep their population of one
        # artifact. `triton_perturb_on` is `(variable, *suffixes)` exactly like `truncate_on`.
        if triton_perturb_on:
            tri = _triton_summary(perturb=triton_perturb_on[0] if suffix in triton_perturb_on[1:] else None)
            tri.to_zarr(proc / "TRITONSWMM_TRITON_summary.zarr", mode="w", consolidated=False)
        # The G3 read target: zarr v3 per-member store, attributes under `attributes` in
        # zarr.json. A `.zattrs` read raises FileNotFoundError here, which is the false-ABSENT
        # the specified read avoids.
        store = member / "analysis_datatree.zarr"
        store.mkdir(parents=True, exist_ok=True)
        payload = {"zarr_format": 3, "node_type": "group", "attributes": {}}
        if pin is not None and (stamp_only is None or suffix in stamp_only):
            payload["attributes"]["triton_producing_sha"] = pin
        (store / "zarr.json").write_text(json.dumps(payload))
    return root


def test_enumerated_instrument_is_BLIND_to_the_truncation_the_derived_one_catches(tmp_path):
    """THE FAILING DEMONSTRATION, and it is the load-bearing one.

    A repair shown only to pass has not been shown to be a repair. This pins the defect's
    signature and asserts BOTH halves against the SAME artifact pair:

      * the ENUMERATED four (today's shipped ``TRACKED_VARS``) are all equal, so an
        instrument keyed on them reports AGREEMENT on a truncated member;
      * the DERIVED set catches it.

    Asserting only the second half would leave "the derived set fails" indistinguishable
    from "any instrument would have failed here", which is the distinction this
    demonstration exists to make.
    """
    from hhemt.eda.cross_sim_identity import TRACKED_VARS, compared_columns_for

    ref = _link_summary()
    truncated = _link_summary(truncate="flow")

    # (1) The enumerated instrument is BLIND: every one of today's four names that is PRESENT
    #     on this artifact is bitwise equal across the truncated pair.
    enumerated_present = [v for v in TRACKED_VARS if v in ref.data_vars]
    assert enumerated_present, "fixture must exercise the enumerated names, else this proves nothing"
    for var in enumerated_present:
        assert compare_variable_exact(ref[var], truncated[var])["identical"], (
            f"{var} differs — fixture no longer reproduces the defect signature (an immune "
            f"column must be IDENTICAL for the blindness demonstration to mean anything)"
        )

    # (2) The derived instrument CATCHES it.
    columns, prov = compared_columns_for(ref)
    assert prov["n_at_risk"] == 4 and prov["n_derived"] == 8, prov
    differing = [v for v in columns if not compare_variable_exact(ref[v], truncated[v])["identical"]]
    assert differing == ["flow_max"], f"the derived set must catch exactly the truncated reduction, got {differing}"


def test_compare_arms_DISAGREES_on_a_truncated_member(tmp_path):
    """The failing demonstration end-to-end through ``compare_arms``, same pin on both sides."""
    from hhemt.eda.cross_sim_identity import compare_arms

    clean = _write_arm(tmp_path / "cleanPR", "members", pin=_PIN_P)
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P, truncate_on=("flow", "1"))

    res = compare_arms(arm_root=resumed, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == "DISAGREE", f"{res.verdict}: {res.reason}"
    assert res.n_compared > 0 and res.n_members_compared == 2
    bad = [d for d in res.details if d.get("verdict") == "DISAGREE"]
    assert {d["variable"] for d in bad} == {"flow_max"}, bad
    assert {d["member"] for d in bad} == {"1"}, "only the truncated member may disagree"
    # `G1` requires the compared-set figures be published OUTPUTS, not assumptions — assert them.
    assert all(p["n_at_risk"] == 4 for p in res.provenance)
    assert res.pins["arm"]["pin"] == res.pins["reference"]["pin"] == _PIN_P


def test_compare_arms_AGREES_on_an_untruncated_pair(tmp_path):
    """The PASSING demonstration — run second, and only meaningful because the first exists."""
    from hhemt.eda.cross_sim_identity import compare_arms

    clean = _write_arm(tmp_path / "cleanPR", "members", pin=_PIN_P)
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P)
    res = compare_arms(arm_root=resumed, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == "AGREE", f"{res.verdict}: {res.reason}"
    # 8 columns x 1 artifact x 2 members = 16; the number is pinned so a silently-narrowing
    # set is a RED, not a quieter green. RE-AIMED from 22: the old figure was 11 per member,
    # the 8 pair-derived columns PLUS the three `TRACKED_VARS` members the hand-named floor
    # unioned in. The criterion for this family is `|COMPARED| = 8` — pinned below by
    # `test_the_swmm_families_take_the_pair_derivation_with_no_named_floor` — so 22 pinned a
    # measured figure exceeding the stated one. The pin's PURPOSE is unchanged and is why
    # the number is re-aimed rather than deleted.
    assert res.n_compared == 16, res.n_compared


# ---- The refusal semantics: NOT-EVALUATED is a first-class THIRD outcome ----


def test_absent_stamp_is_not_evaluated_never_agreement(tmp_path):
    """G3's ABSENT half — the ONLY property discriminating the unstamped run-root decoy.

    That tree passes member enumeration at 30, passes path resolution, and passes the
    file-set cardinality guard at 30 == 30 == 30. The pin is the one thing it fails.
    """
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms

    clean = _write_arm(tmp_path / "decoy", "members", pin=None)  # unstamped
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P)
    res = compare_arms(arm_root=resumed, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == NOT_EVALUATED and "G3" in res.reason
    assert res.pins["reference"]["n_stamped"] == 0
    assert res.pins["reference"]["n_stores"] == 2, "the stores must EXIST and merely lack the value"


def test_differing_stamp_is_not_evaluated_and_the_control_can_opt_out(tmp_path):
    """A cross-pin comparison is refused by default; the two-pin control opts out explicitly."""
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms

    other = _write_arm(tmp_path / "cleanP", "members", pin=_PIN_OTHER)
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P)
    gated = compare_arms(arm_root=resumed, arm_layout="members", reference_root=other, reference_layout="members")
    assert gated.verdict == NOT_EVALUATED and "cross-pin" in gated.reason
    assert gated.pins["arm"]["pin"] == _PIN_P and gated.pins["reference"]["pin"] == _PIN_OTHER

    reported = compare_arms(
        arm_root=resumed,
        arm_layout="members",
        reference_root=other,
        reference_layout="members",
        require_pin_identity=False,
    )
    assert reported.verdict == "AGREE"
    assert reported.pins["arm"]["pin"] != reported.pins["reference"]["pin"], "both stamps still published"


def test_layout_asymmetry_does_not_pass_vacuously(tmp_path):
    """One glob on both sides matches N on one and 0 on the other and a zipper then passes.

    Named per side, the archive layout compares correctly against a live arm; named WRONGLY,
    the result is NOT-EVALUATED rather than agreement.
    """
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms, member_suffixes

    archive = _write_arm(tmp_path / "archive", "subanalyses", pin=_PIN_P)
    live = _write_arm(tmp_path / "live", "members", pin=_PIN_P)
    # Mapping is identity on the suffix.
    assert member_suffixes(archive, "subanalyses") == member_suffixes(live, "members") == ("0", "1")

    ok = compare_arms(arm_root=live, arm_layout="members", reference_root=archive, reference_layout="subanalyses")
    assert ok.verdict == "AGREE", ok.reason

    wrong = compare_arms(arm_root=live, arm_layout="members", reference_root=archive, reference_layout="members")
    assert wrong.verdict == NOT_EVALUATED, f"a wrong per-side layout must REFUSE, got {wrong.verdict}"


def test_empty_derived_and_empty_member_sets_are_not_evaluated(tmp_path):
    """Two more NOT-EVALUATED triggers: G1 per artifact, and the empty member intersection.

    Not the last two. Four further triggers are exercised below — an asymmetric compared set,
    an absent pin under a waived pin-identity check, a partially-stamped arm, and an odd
    pair-derived set."""
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms, compared_columns_for

    # G1: an artifact carrying neither a pair nor a named-floor member yields nothing.
    barren = xr.Dataset(
        {"time_of_max_flow": (("event_iloc", "link_id"), np.array([[1.0, 2.0]]))},
        coords={"event_iloc": [0], "link_id": ["c1", "c2"]},
    )
    cols, prov = compared_columns_for(barren)
    assert cols == () and prov["g1_non_empty"] is False and prov["n_compared"] == 0

    # Empty member intersection: disjoint suffixes.
    a = _write_arm(tmp_path / "a", "members", pin=_PIN_P, suffixes=("0", "1"))
    b = _write_arm(tmp_path / "b", "members", pin=_PIN_P, suffixes=("8", "9"))
    res = compare_arms(arm_root=a, arm_layout="members", reference_root=b, reference_layout="members")
    assert res.verdict == NOT_EVALUATED and "empty member intersection" in res.reason


def test_a_variable_present_on_the_reference_and_absent_on_the_member_is_DISCLOSED(tmp_path):
    """A one-sided variable narrows the comparison, and the narrowing is published.

    Property: for every variable the derivation admits on the reference and that the member
    does not carry, `check_cross_sim_identity` emits a NOT-EVALUATED row naming it —
    quantified over one-sided variables, instantiated here on `max_flood_depth`.

    Class: NEW CAPABILITY. The plausible wrong implementation is the shipped bare `continue`,
    which skips the variable with no row at all; this test is red under it at the row
    assertion. This file is the ONLY cover for the narrowing row: the companion suite
    `tests/test_eda_cross_sim_identity_review.py` asserts over `NOT_EVALUATED` but never over
    a per-VARIABLE narrowing row, so deleting the row assertion below leaves that file green.

    Why it is required, as a consequence a reader can check against the code: `compare_arms`
    refuses the same asymmetry at the verdict layer, and its own comment states the ground —
    "a conjunct that reports AGREE while publishing its own shortfall in `details` is
    satisfiable by narrowing". Here the shortfall was not even published, so a comparison
    narrowed to the intersection and a comparison that ran in full were the same verdict.

    What kills it: restoring the bare `continue`.

    A second correct implementation under which it still passes: one that refuses at the
    verdict layer (`passed=False`) as `compare_arms` does, since the assertion is scoped to
    the ROW's presence and content and does not demand `passed is True`.
    """
    master = _master(
        tmp_path,
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "mpi_8_r1": (_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1), 0.0),
        },
    )
    # VIOLATING INPUT: drop the reference's depth variable from the MEMBER only, leaving the
    # mode enabled (the dataset is returned, not FileNotFoundError) and the link mode intact.
    member = master.sensitivity.members["mpi_8_r1"]
    one_sided = xr.Dataset(
        {"some_other_field": (("event_iloc", "y", "x"), np.zeros((1, 2, 2), dtype="float32"))},
        coords={"event_iloc": [0], "y": [0, 1], "x": [0, 1]},
    )
    member.process._datasets[_DEPTH_MODE] = one_sided

    res = check_cross_sim_identity(master)
    assert res.skipped is False
    rows = [
        d for d in res.verdict.details if d.get("variable") == "max_flood_depth" and d.get("verdict") == NOT_EVALUATED
    ]
    assert rows, f"a one-sided variable must be disclosed, got details={res.verdict.details!r}"
    assert rows[0]["sa_id"] == "mpi_8_r1"
    assert "narrowed" in rows[0]["detail"]

    # DIFFERENTLY-POSITIONED SATISFYING INPUT: the same master with the variable PRESENT on
    # both sides emits no such row. An assertion that also fired here would have encoded
    # "always disclose" rather than "disclose a narrowing".
    whole = _master(
        tmp_path / "whole",
        {
            "serial_0_r1": (_StubCfg("serial", n_mpi_procs=1, n_omp_threads=1), 0.0),
            "mpi_8_r1": (_StubCfg("mpi", n_mpi_procs=8, n_omp_threads=1), 0.0),
        },
    )
    res_whole = check_cross_sim_identity(whole)
    # Scoped to the SYMMETRIC class — rows naming a VARIABLE. The control cannot assert "no
    # NOT-EVALUATED row at all", because this stub's link-mode summary carries `max_flow`
    # alone, which is neither a `_max`/`_last` pair nor a raster grid, so it routes to the
    # fail-closed branch and legitimately emits a per-MODE `G1` row in BOTH arms. Asserting
    # over the union would make the control fire on a correct implementation, which is the
    # upper-bound failure this arm exists to avoid rather than commit.
    assert not [d for d in res_whole.verdict.details if d.get("verdict") == NOT_EVALUATED and "variable" in d], (
        f"a complete comparison must disclose no NARROWING, got {res_whole.verdict.details!r}"
    )


def test_g2_is_scoped_to_the_pair_derived_set_not_the_returned_set(tmp_path):
    """G2 evaluated over the RETURNED set would fire on the correct configuration.

    RE-AIMED. The prior vehicle was the hand-named floor making the link summary's returned
    set ODD at 11 while `G2` read True. That floor is gone, the link set is the even 8, and
    the old assertion `len(cols) % 2 == 1` would now be red — so the test is re-cut onto the
    vehicle the repair CREATED rather than deleted, and the new vehicle is strictly stronger
    because it is the TRITON family's own correct configuration instead of a defect's side effect.

    Property: `G2` reads the PAIR-DERIVED operands and never `compared_columns_for`'s return
    value, for EVERY artifact family.
    Class: REGRESSION on the returned-set arm — an implementation computing
    `g2_pair_even` from `len(columns) == 2 * len(at_risk)` reds here, because on the TRITON
    all-vars branch that is `8 == 0`.
    Why required: an unscoped `G2` is consulted as a GATE in `compare_arms`, so a False
    there returns NOT-EVALUATED — restoring, via the guard, exactly the permanent
    NOT-EVALUATED on the TRITON family that the all-vars derivation repaired.
    What kills it: computing `g2_pair_even` over `columns` rather than over `derived`.
    A second correct implementation under which it still passes: one keying the family
    dispatch on the artifact filename stem instead of on the raster dims — the branch
    selection differs, the operands `G2` reads do not.
    """
    from hhemt.eda.cross_sim_identity import compared_columns_for, pair_rule_is_self_consistent

    # Pair branch: returned set IS the pair-derived set, so scoped and unscoped agree.
    cols_link, prov_link = compared_columns_for(_link_summary())
    # BOTH-STATES ANCHOR: cardinality and the G2 operands exist in both the pre- and
    # post-change code, so the red lands on behaviour. The `derivation` key is NEW, so it is
    # asserted only AFTER the behavioural assertions, never as the discriminator.
    assert len(cols_link) == 2 * prov_link["n_at_risk"] == 8
    assert prov_link["derivation"] == "pair-signature"
    assert prov_link["g2_pair_even"] is True

    # All-vars branch: the returned set is NOT pair-derived, and this is where the scoping
    # earns its keep. An unscoped G2 reads 8 == 2*0 and refuses a correct comparison.
    cols_tri, prov_tri = compared_columns_for(_triton_summary())
    assert len(cols_tri) == 8 and prov_tri["n_at_risk"] == 0
    assert prov_tri["derivation"] == "all-vars"
    assert len(cols_tri) != 2 * prov_tri["n_at_risk"], "the unscoped identity must FAIL here, else nothing is pinned"
    assert prov_tri["g2_pair_even"] is True, "the SCOPED G2 must still read True on a correct all-vars artifact"

    assert pair_rule_is_self_consistent(frozenset(), frozenset()) is True, "and it holds on the zero case"


def test_the_triton_family_takes_the_all_vars_derivation(tmp_path):
    """The TRITON family's derivation: `COMPARED = set(summary.data_vars)`.

    Property: on an artifact carrying the TRITON raster grid, the compared set is EVERY
    data_var — quantified over the family, not over this fixture's particular eight.
    Class: NEW CAPABILITY. The plausible wrong implementation is the shipped
    one-rule-for-all union `sorted(derived | present_named)`, which on this artifact yields
    `AT_RISK = {}` and a compared set of the single name `max_flood_depth`; this test is red
    under it at the first assertion (1 != 8).
    Why required: a compared set of one over an eight-variable artifact is the blindness this
    derivation removes — seven fields of the family that serves as the CONTROL proving the
    solver's own output series is intact go uncompared, and a control you do not compare is
    not one.
    What kills it: restoring the hand-named floor as the TRITON branch, or narrowing all-vars
    to any proper subset of `data_vars`.
    A second correct implementation under which it still passes: a filename-stem dispatch
    rather than a raster-dims dispatch.
    """
    from hhemt.eda.cross_sim_identity import compared_columns_for

    ds = _triton_summary()
    cols, prov = compared_columns_for(ds)
    # BOTH-STATES ANCHOR: membership of the returned tuple is a property of both the pre-
    # and post-change code (pre-change it is the single name `max_flood_depth`), so the red
    # lands on the compared set and not on the new `derivation` key, which is asserted last.
    assert set(cols) == {str(v) for v in ds.data_vars}, "all-vars means ALL of them"
    assert len(cols) == 8 and prov["g1_non_empty"] is True
    # MEMBERSHIP, not just cardinality: the seven the floor could never reach are in.
    assert "max_flood_depth" in cols, "the floor's one member is SUBSUMED, never dropped"
    for beyond in ("flood_depth_last_tstep", "final_surface_flood_volume", "time_of_max_flood_depth"):
        assert beyond in cols, f"{beyond} is reachable only by all-vars"
    assert prov["derivation"] == "all-vars"


def test_the_swmm_families_take_the_pair_derivation_with_no_named_floor(tmp_path):
    """The SWMM node/link families' derivation: `COMPARED` is the pair signature, at 8.

    Property: on an artifact carrying the `_max`/`_last` pair signature, the compared set is
    EXACTLY `AT_RISK | IMMUNE` and admits no hand-named member.
    Class: NEW CAPABILITY. The plausible wrong implementation is the shipped union, which
    adds the three present `TRACKED_VARS` members and yields 11; this test is red under it.
    Why required: the criterion for this family is `|COMPARED| = 8`, and a measured figure
    that exceeds the stated one means the criterion a reader checks is not the criterion that
    ran. The surplus members are also precisely the `.rpt`-derived columns `_IMMUNE_COLS`
    names, which are identical on both sides even when a reduction is truncated.
    What kills it: re-introducing the union, or admitting the `<U7` `type` column by widening
    this family to all-vars.
    A second correct implementation under which it still passes: one deriving `IMMUNE` by
    string surgery on `_last` rather than on `_max`.
    """
    from hhemt.eda.cross_sim_identity import TRACKED_VARS, compared_columns_for

    ds = _link_summary()
    cols, prov = compared_columns_for(ds)
    # BOTH-STATES ANCHOR: cardinality, pre-change 11 and post-change 8.
    assert len(cols) == 8 == 2 * prov["n_at_risk"]
    present_floor = [v for v in TRACKED_VARS if v in ds.data_vars]
    assert present_floor, "fixture must carry floor members, else the exclusion proves nothing"
    assert not (set(cols) & set(present_floor)), (
        f"no hand-named member may survive; got {set(cols) & set(present_floor)}"
    )
    assert "type" not in cols, "the <U7 column must stay out of a numeric bitwise comparison"
    assert prov["derivation"] == "pair-signature"


def test_a_non_summariser_artifact_fails_closed_rather_than_taking_either_branch(tmp_path):
    """The third bucket: neither signature present yields NOTHING, refused by G1.

    Property: an artifact carrying neither the pair signature nor the raster grid gets no
    derivation at all — quantified over every artifact the `*_summary.*` glob reaches that
    neither derivation branch names.
    Class: REGRESSION. The near-miss implementation — keying all-vars on `not AT_RISK`
    instead of on the raster grid — is red here, because a perf summary is ALSO pair-empty
    and would be routed to all-vars.
    Why required: the perf summary's columns are wall-clock seconds, which the bit-identity
    criterion excludes by name because wall clock is not reproducible. Comparing them makes the gate DISAGREE on every
    resume forever — a criterion that cannot PASS, traded for one that could not FAIL.
    What kills it: replacing `_is_raster_summary(ds)` with `not derived`.
    A second correct implementation under which it still passes: an explicit stem allowlist
    over the three summary artifacts — TRITON, SWMM link, SWMM node.
    """
    from hhemt.eda.cross_sim_identity import compared_columns_for

    perf = _perf_summary()
    assert "Total" in perf.data_vars, "fixture must carry a wall-clock column"
    cols, prov = compared_columns_for(perf)
    # BOTH-STATES ANCHOR: emptiness of the compared set exists in both codes. This test is
    # the one GREEN-pre/GREEN-post member of the set by design — it pins that the repair did
    # NOT change this artifact's disposition, and it reds under the `not AT_RISK` near-miss.
    assert cols == () and prov["g1_non_empty"] is False
    assert "Total" not in cols, "wall clock must never enter a bit-identity comparison"
    assert prov["derivation"] == "none", f"a timing artifact must take NEITHER branch, got {prov['derivation']}"


def test_a_triton_divergence_away_from_the_floor_is_MISSED_by_the_union_and_CAUGHT_by_all_vars(tmp_path):
    """THE FAILING DEMONSTRATION for the TRITON half — both halves, same artifact pair.

    A repair shown only to pass has not been shown to be a repair, so this asserts the
    BLINDNESS and the CATCH against one pair, mirroring the SWMM-side demonstration above.

    Property: a divergence in any TRITON summary variable reaches the verdict — quantified
    over the seven variables outside the hand-named floor, instantiated here at
    `time_of_max_flood_depth`.
    Class: REGRESSION end-to-end through `compare_arms`. Under the shipped union the TRITON
    compared set is `{max_flood_depth}` alone, that variable is IDENTICAL across this pair, and
    the verdict is AGREE — this test is red under it at the final assertion.
    Why required: the TRITON family is in the gate as the CONTROL proving the
    solver's own series survived while SWMM's did not. A control that reports AGREE on a
    divergent member is reporting on its own narrowness.
    What kills it: narrowing the TRITON branch back to any set excluding the perturbed
    variable.
    A second correct implementation under which it still passes: one perturbing a different
    non-floor TRITON variable, which is why the blindness half is asserted over all seven.
    """
    from hhemt.eda.cross_sim_identity import TRACKED_VARS, compare_arms, compared_columns_for

    ref = _triton_summary()
    moved = _triton_summary(perturb="time_of_max_flood_depth")

    # (1) THE BLINDNESS: every floor member PRESENT on this artifact is bitwise equal, so an
    #     instrument keyed on the floor reports agreement on a divergent pair.
    floor_present = [v for v in TRACKED_VARS if v in ref.data_vars]
    assert floor_present == ["max_flood_depth"], f"fixture must exercise the floor, got {floor_present}"
    for v in floor_present:
        assert compare_variable_exact(ref[v], moved[v])["identical"], (
            f"{v} differs — the fixture no longer reproduces the blindness signature"
        )

    # (2) THE CATCH: the derived set reaches exactly the perturbed variable.
    cols, _prov = compared_columns_for(ref)
    differing = [v for v in cols if not compare_variable_exact(ref[v], moved[v])["identical"]]
    assert differing == ["time_of_max_flood_depth"], f"all-vars must catch exactly the perturbation, got {differing}"

    # (3) END TO END: the same pair through compare_arms, same pin on both sides.
    clean = _write_arm(tmp_path / "cleanPR", "members", pin=_PIN_P, triton_perturb_on=("time_of_max_flood_depth",))
    moved_arm = _write_arm(
        tmp_path / "movedPS", "members", pin=_PIN_P, triton_perturb_on=("time_of_max_flood_depth", "1")
    )
    res = compare_arms(arm_root=moved_arm, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == "DISAGREE", f"PRE-FIX this returned AGREE. got {res.verdict}: {res.reason}"
    assert any(d.get("variable") == "time_of_max_flood_depth" for d in res.details), res.details


# ---- Four refusals the instrument did not previously make, and one accepted residual ----
#
# Each of the first four is a POSITIVE CONTROL: it was RED at 08948124 before the repair in
# the same session that turned it green, and the pre-fix verdict is recorded in the assertion
# message so a future reader sees what the instrument USED to return rather than only that it
# now refuses.


def test_a_one_sided_derived_set_REFUSES_rather_than_narrowing(tmp_path):
    """The pair rule's SYMMETRY property, asserted at the VERDICT layer and not as detail rows.

    The pair rule yields the SAME eight columns on both sides, and that symmetry is the
    property the cross-arm comparison needs. Deriving the compared set from the REFERENCE alone does
    not assert that property: a column absent on the arm side becomes a per-column
    NOT-EVALUATED detail row, the loop CONTINUES, and the surviving columns all agree — so a
    live column-name asymmetry (the ``capacity_setting`` vs ``capacity`` model-path spelling,
    measured co-live on one host in one run) silently NARROWS the comparison and returns
    AGREE over 9 columns where 11 were owed.

    PRE-FIX at 08948124 this returned ``AGREE`` with ``n_compared == 18``.
    """
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms

    clean = _write_arm(tmp_path / "cleanPR", "members", pin=_PIN_P)
    # The arm's summaries carry one FEWER at-risk pair than the reference's.
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P, drop_pair="velocity")

    res = compare_arms(arm_root=resumed, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == NOT_EVALUATED, (
        f"a one-sided derived set must REFUSE at the verdict layer, not narrow to the "
        f"intersection; got {res.verdict}: {res.reason}"
    )
    assert "asymmetric compared set" in res.reason, res.reason
    # The refusal names BOTH sides' cardinalities and the symmetric difference, so a reader
    # can tell an asymmetry from an empty set without re-deriving either.
    assert "velocity_max" in res.reason and "velocity_last" in res.reason, res.reason


def test_an_absent_pin_is_not_evaluated_even_when_pin_identity_is_waived(tmp_path):
    """The `G3` opt-out waives pin INEQUALITY only, never the ABSENT half.

    Spanning two pins presupposes two pins, so the one exemption — the two-pin control, which
    compares an arm against a reference built at a DIFFERENT TRITON pin and passes
    `require_pin_identity=False` to do it — cannot coherently reach an arm carrying no stamp
    at all. The module's own
    in-code comment calls the absent half *"the sole discriminator"* against the unstamped
    run-root decoy, which passes member enumeration, path resolution and the 30 == 30 == 30
    cardinality guard and fails on the pin alone.

    PRE-FIX at 08948124 this returned ``AGREE``: both absent-OR-non-uniform and differing
    were nested inside ``if require_pin_identity:``, so ``False`` waived both.
    """
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms

    decoy = _write_arm(tmp_path / "decoy", "members", pin=None)
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P)

    res = compare_arms(
        arm_root=resumed,
        arm_layout="members",
        reference_root=decoy,
        reference_layout="members",
        require_pin_identity=False,
    )
    assert res.verdict == NOT_EVALUATED, (
        f"require_pin_identity=False must waive INEQUALITY only; an unstamped comparand is "
        f"NOT-EVALUATED under both settings. Got {res.verdict}: {res.reason}"
    )
    assert "pin absent or non-uniform" in res.reason, res.reason
    assert res.pins["require_pin_identity"] is False, "the waiver is still published"

    # And the control the exemption EXISTS for is unaffected: two arms, two DIFFERENT stamps,
    # both present -> the cross-pin comparison still runs and is reported.
    other = _write_arm(tmp_path / "cleanP", "members", pin=_PIN_OTHER)
    reported = compare_arms(
        arm_root=resumed,
        arm_layout="members",
        reference_root=other,
        reference_layout="members",
        require_pin_identity=False,
    )
    assert reported.verdict == "AGREE", f"the two-pin control must still run: {reported.reason}"


def test_a_partially_stamped_arm_yields_no_pin(tmp_path):
    """``n_stamped != n_members`` is NOT-EVALUATED, in EITHER direction.

    ``sorted(set(values))`` collapses a partially-stamped arm onto the one value its stamped
    members carry, so 1-of-30 stamped is indistinguishable from 30-of-30 at the return. The
    denominator must be the DECLARED population, which is the member count — the same
    argument ``scripts/experiments/synth_compute_config.py::check_arm_pin_stamp`` already
    makes for the mint-time check, and the same reason: a verdict derived as "no bad stores
    were found" cannot distinguish "examined 30, all good" from "examined 1".

    PRE-FIX at 08948124 ``read_arm_pin`` returned ``_PIN_P`` here and ``compare_arms``
    returned ``AGREE``.
    """
    from hhemt.eda.cross_sim_identity import NOT_EVALUATED, compare_arms, read_arm_pin

    partial = _write_arm(tmp_path / "partial", "members", pin=_PIN_P, suffixes=("0", "1"), stamp_only=("0",))
    pin, prov = read_arm_pin(partial, "members")
    assert prov["n_members"] == 2 and prov["n_stores"] == 2 and prov["n_stamped"] == 1, prov
    assert prov["distinct_pins"] == (_PIN_P,), "one uniform VALUE, over a partial population"
    assert pin is None, "a partially-stamped arm must not read as uniform"

    # A member directory carrying NO store at all is the other direction of the same gap: it
    # is matched by no glob, so it is neither examined nor reported missing.
    full = _write_arm(tmp_path / "full", "members", pin=_PIN_P)
    res = compare_arms(arm_root=partial, arm_layout="members", reference_root=full, reference_layout="members")
    assert res.verdict == NOT_EVALUATED and "pin absent or non-uniform" in res.reason, res.reason

    # The guard is PRESENCE-keyed, not value-keyed: a fully-stamped arm still reads its pin.
    assert read_arm_pin(full, "members")[0] == _PIN_P


def test_g2_odd_pair_derived_set_is_consulted_by_compare_arms(tmp_path, monkeypatch):
    """`G2` is a GATE, not only a published figure.

    ``compared_columns_for`` computes ``g2_pair_even`` and ``compare_arms`` consulted
    ``g1_non_empty`` alone, so the EVEN conjunct was provenance a reader could check and the
    instrument could not act on. `G2` is provably vacuous on every set the pair rule
    produces — ``IMMUNE`` is the injective image of ``AT_RISK`` with a disjoint range — so it
    is unreachable without a source edit to ``derive_compared_columns``, and that edit is
    exactly what it exists to catch. The monkeypatch IS that edit, applied for one test.

    PRE-FIX at 08948124 this returned ``AGREE``.
    """
    import hhemt.eda.cross_sim_identity as csi

    clean = _write_arm(tmp_path / "cleanPR", "members", pin=_PIN_P)
    resumed = _write_arm(tmp_path / "resumePS", "members", pin=_PIN_P)

    real = csi.derive_compared_columns

    def _hand_added(ds):
        at_risk, immune, _derived = real(ds)
        # A future edit that hand-adds a `_max` BY NAME to a pair-derived set: the member
        # enters from OUTSIDE the rule, so the pair identity no longer holds.
        derived = at_risk | immune | frozenset({"max_over_full_flow"})
        return at_risk, immune, derived

    monkeypatch.setattr(csi, "derive_compared_columns", _hand_added)
    assert csi.compared_columns_for(_link_summary())[1]["g2_pair_even"] is False, "the patch must break G2"

    res = csi.compare_arms(arm_root=resumed, arm_layout="members", reference_root=clean, reference_layout="members")
    assert res.verdict == csi.NOT_EVALUATED, f"an odd PAIR-DERIVED set must refuse; got {res.verdict}: {res.reason}"
    assert "G2" in res.reason, res.reason


def test_float32_eps_is_the_coarsest_floor_over_the_admitted_float_dtype_set() -> None:
    """An accepted residual, pinned as a CLASS claim rather than left as prose.

    ``check_cross_sim_identity`` publishes a HARDCODED ``detection_floor`` of
    ``np.finfo(np.float32).eps`` beside a population derived at run time by
    ``compared_columns_for``. The constant is CORRECT and is NOT derived, and the hazard
    is that the next author reads a correct constant as a derived one. The
    claim that makes it correct — *"float32 eps is the coarsest over today's admitted set"* —
    quantifies over a class, so it is pinned here rather than asserted in a comment.

    MEASURED 2026-10-04 over ``src/``: ``float16`` had ZERO occurrences as a dtype IN USE and the only float
    dtypes named anywhere in the package were ``float32`` (66 occurrences) and ``float64``
    (80). ``float16`` is the one standard float dtype COARSER than ``float32``
    (eps 9.77e-04 vs 1.19e-07), so its absence is what makes the constant the ceiling. This
    test fails the moment a coarser float dtype enters the package, which is the moment the
    published floor starts UNDERSTATING what the verdict can see.

    ONE named exemption, added with ``hhemt.bundle._reprex_gate``: the registry name ``"float16"`` as a member of
    its ``ZARR_SKIPPED_DATA_TYPES`` table, which lists zarr data-type names so the bundle's privacy check can
    tell an array that holds no text from one that does (a type with no row is refused loudly). Nothing there
    builds, casts or compares a float16 value. The exemption is a single line, exactly ``"float16",`` on its own
    line, in that one file, and it must match exactly one line: any other float16 token in that file or in any
    other file still fires, and an exemption that matches nothing (the table dropped the name) fails as stale.
    """
    import pathlib

    floor = float(np.finfo(np.float32).eps)
    admitted = ("float32", "float64")
    for name in admitted:
        assert float(np.finfo(np.dtype(name)).eps) <= floor, (
            f"{name} is coarser than the published detection_floor {floor:g}"
        )

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "hhemt"
    assert src.is_dir(), src
    registry_file = "bundle/_reprex_gate.py"
    exempted = 0
    coarser = []
    for p in sorted(src.rglob("*.py")):
        rel = str(p.relative_to(src))
        text = p.read_text()
        if rel == registry_file:
            kept = []
            for line in text.splitlines():
                if line.strip() == '"float16",':
                    exempted += 1
                else:
                    kept.append(line)
            text = "\n".join(kept)
        if any(tok in text for tok in ("float16", "np.half", "'<f2'", '"<f2"')):
            coarser.append(rel)
    assert exempted == 1, f"the named registry-name exemption must match exactly one line; matched {exempted}"
    assert coarser == [], (
        f"a float dtype coarser than float32 entered the package ({coarser}); the hardcoded "
        f"detection_floor in check_cross_sim_identity now UNDERSTATES the verdict's "
        f"resolution and must be derived from the compared columns' dtypes"
    )
