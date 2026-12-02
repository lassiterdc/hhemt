"""Raw-output byte-for-byte per-timestep resume-verification classifier (kernel).

Promotable, reuse-max b4b classifier answering the resume-validity question at the RAW
per-timestep level (distinct from ``cross_sim_identity``, which compares SUMMARIES): for a
clean-vs-resume compute-config pair, is each raw TRITON per-timestep raster (H/QX/QY/MH) and
each raw coupled-SWMM output byte-for-byte identical, and — when it diverges — does the first
non-identical timestep BEGIN at the resume boundary?

Reuse contract (Q12 / no improvised numerics — every primitive is an existing toolkit
free function):
  * TRITON per-timestep file enumeration -> process_simulation.return_fpath_wlevels
  * TRITON raw raster decode             -> adapters._triton_family.load_triton_output_w_xarray
  * exact b4b kernel                     -> eda.cross_sim_identity.compare_variable_exact
  * coupled-SWMM parse                   -> swmm_output_parser.retrieve_SWMM_outputs_as_datasets
  * resume-boundary marker literals      -> analysis_validation._TRITON_REPLAY_MARKER
                                           + _TRITON_SNAPSHOT_RESTORE_MARKER
  * binary-per-timestep heatmap          -> eda._config_diff._heatmap

Read-only w.r.t. the analysis tree: takes plain directory Paths, never instantiates
TRITONSWMM_scenario (no mkdir side effect). The estate driver globs the scratch tree and
calls these functions. Promotion seam: a first-class ``analysis.verify_raw_resume()`` facade
+ an ``eda_config`` toggle would wrap these same functions.
"""

from __future__ import annotations

import filecmp
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from hhemt.adapters._triton_family import CANONICAL_TRITON_VARS, load_triton_output_w_xarray
from hhemt.analysis_validation import _TRITON_REPLAY_MARKER, _TRITON_SNAPSHOT_RESTORE_MARKER
from hhemt.cf_conventions import apply_cf_attributes
from hhemt.eda.cross_sim_identity import compare_variable_exact
from hhemt.member_identity import resolve_member_id_column, warn_missing_member_id_column
from hhemt.process_simulation import return_fpath_wlevels
from hhemt.utils import write_zarr

#: TRITON raw per-timestep variables, in the order load_triton_output_w_xarray tags them
#: (MH->max_flood_depth, H->flood_depth, QX->unit_discharge_x, QY->unit_discharge_y).
#: ALIAS, not a second list. The definition is ``adapters._triton_family.CANONICAL_TRITON_VARS``,
#: beside the enumerator that produces the columns these names index and beside the decoder (DR-3).
#: Re-declaring the literal here would be a second source that a rename cannot reach.
TRITON_VARS: tuple[str, ...] = CANONICAL_TRITON_VARS


def _plural(n: int, one: str, many: str) -> str:
    """The noun form a count takes, for the summaries a reader sees."""
    return one if n == 1 else many


def _stub_index_dem(bin_dir: Path, raw_out_type: str = "bin") -> xr.DataArray:
    """A minimal (y,x) index-coord DataArray sized from the first raw raster's 2-value header.

    load_triton_output_w_xarray needs an ``rds_dem`` only for its ``.y.values`` / ``.x.values``
    coords. For a b4b test we want to compare VALUES, not DEM georeferencing — a DEM-coord
    mismatch across arms would be a FALSE positive. Integer index coords are identical by
    construction across both arms, so compare_variable_exact's ``xr.align(join='exact')`` aligns
    and tests the data. The 2-value float64 header ``[y_dim, x_dim]`` is the documented bin
    format (process_simulation.load_triton_output_w_xarray).
    """
    first = None
    for pref in ("H", "MH", "QX", "QY"):
        first = next(iter(sorted(bin_dir.glob(f"{pref}*"))), None)
        if first is not None:
            break
    if first is None:
        raise FileNotFoundError(f"no TRITON raw raster (H/MH/QX/QY) under {bin_dir}")
    if raw_out_type == "bin":
        hdr = np.fromfile(first, dtype=np.float64, count=2)
        y_dim, x_dim = int(hdr[0]), int(hdr[1])
    else:  # "asc"
        arr = np.loadtxt(first, dtype=np.float64)
        y_dim, x_dim = arr.shape
    return xr.DataArray(
        np.zeros((y_dim, x_dim), dtype=np.float64),
        dims=["y", "x"],
        coords={"y": np.arange(y_dim), "x": np.arange(x_dim)},
    )


def _b4b_grid_shape(bin_dir: Path, raw_out_type: str) -> tuple[int, int] | None:
    """The ``(y, x)`` grid shape a member's raw rasters declare in their header, or None.

    None when the directory holds no raster to read (``_stub_index_dem`` raises
    ``FileNotFoundError``); such a member has no grid to disagree with and is left to
    ``compare_triton_raw_timeseries``, which returns ``{}`` for it exactly as before.
    """
    try:
        shape = _stub_index_dem(bin_dir, raw_out_type).shape
    except FileNotFoundError:
        return None
    return int(shape[0]), int(shape[1])


def compare_triton_raw_timeseries(
    base_bin: Path,
    test_bin: Path,
    *,
    reporting_interval: float = 60.0,
    raw_out_type: str = "bin",
) -> dict[str, tuple[xr.DataArray, xr.DataArray]]:
    """Per-timestep b4b for one base/test ``out_tritonswmm/<raw_out_type>`` pair.

    The pairing is base-vs-test, NOT clean-vs-resume: the same kernel serves the clean run's
    config-vs-config comparison and the clean-vs-resume comparison. Returns
    ``{varname: DataArray(dims=('timestep',), dtype=bool)}`` where True == the raw
    raster is byte-for-byte identical (decoded value equality, ``equal_nan=True``) at that
    reporting timestep. Reuses return_fpath_wlevels (enumeration) + load_triton_output_w_xarray
    (decode, index-coord stub DEM) + compare_variable_exact (kernel). Compares only the shared
    timestep index; a timestep present in one arm but not the other is out of the comparison.
    """
    df_base = return_fpath_wlevels(base_bin, reporting_interval)
    df_test = return_fpath_wlevels(test_bin, reporting_interval)
    if df_base.empty or df_test.empty:
        return {}
    dem = _stub_index_dem(base_bin, raw_out_type)
    shared = sorted(set(df_base.index) & set(df_test.index))
    out: dict[str, tuple[xr.DataArray, xr.DataArray]] = {}
    for var in df_base.columns:
        if var not in df_test.columns:
            continue
        flags: list[bool] = []
        mads: list[float] = []
        ts: list[float] = []
        for t in shared:
            f_base = df_base.loc[t, var]
            f_test = df_test.loc[t, var]
            if not (isinstance(f_base, Path) and isinstance(f_test, Path)):
                continue
            da_base = load_triton_output_w_xarray(dem, f_base, var, raw_out_type)[var]
            da_test = load_triton_output_w_xarray(dem, f_test, var, raw_out_type)[var]
            cmp = compare_variable_exact(da_base, da_test)
            flags.append(bool(cmp["identical"]))
            _mad = cmp["max_abs_diff"]
            mads.append(float("nan") if _mad != _mad else float(_mad))
            ts.append(float(t))
        _coords = {"timestep": np.asarray(ts, dtype=float)}
        out[var] = (
            xr.DataArray(np.asarray(flags, dtype=bool), dims=("timestep",), coords=_coords, name=var),
            xr.DataArray(np.asarray(mads, dtype="float64"), dims=("timestep",), coords=_coords, name=var),
        )
    return out


def first_divergent_timestep(b4b: xr.DataArray) -> float | None:
    """The smallest ``timestep`` at which ``b4b`` is False, or None if all-identical."""
    if b4b.size == 0:
        return None
    diff = b4b.where(~b4b, drop=True)
    return float(diff["timestep"].values.min()) if diff.size else None


def compare_swmm_raw(base_out_tritonswmm: Path, test_out_tritonswmm: Path) -> dict[str, object]:
    """One b4b bit per coupled-SWMM output-type for a base/test pair.

    The pairing is base-vs-test, NOT clean-vs-resume: the same kernel serves the
    clean run's config-vs-config comparison and the clean-vs-resume comparison.
    Reuses retrieve_SWMM_outputs_as_datasets (parse; called exactly as process_simulation's _export_SWMM_outputs
    passes ``(hydraulics.inp, hydraulics.out)``; the series are read from the binary output and the summary tables
    from the ``hydraulics.rpt`` beside it, so a ``.rpt`` argument is refused, and the family is ``tritonswmm``)
    + compare_variable_exact (whole-timeseries
    collapse -> one bit per output-type), plus a raw-bytes compare of the timestamp-free
    ``hydraulics.out`` binary (the ``.rpt`` text carries a run-date header, so its bytes are NOT
    b4b-comparable — parse it instead / skip its byte compare). Returns
    ``{swmm_nodes_b4b, swmm_links_b4b, swmm_out_bytes_b4b}`` (bools) or ``{swmm_parse_error: str}``.
    """
    from hhemt.swmm_output_parser import retrieve_SWMM_outputs_as_datasets

    def _sim_folder(out_ts: Path) -> Path:
        return out_ts.parent  # out_tritonswmm/.. == sim_folder

    inp_base = _sim_folder(base_out_tritonswmm) / "swmm" / "hydraulics.inp"
    inp_test = _sim_folder(test_out_tritonswmm) / "swmm" / "hydraulics.inp"
    rpt_base = base_out_tritonswmm / "swmm" / "hydraulics.rpt"
    rpt_test = test_out_tritonswmm / "swmm" / "hydraulics.rpt"
    res: dict[str, object] = {}
    try:
        nodes_base, links_base = retrieve_SWMM_outputs_as_datasets(
            inp_base, rpt_base.with_suffix(".out"), family="tritonswmm"
        )
        nodes_test, links_test = retrieve_SWMM_outputs_as_datasets(
            inp_test, rpt_test.with_suffix(".out"), family="tritonswmm"
        )
        res["swmm_nodes_b4b"] = _ds_all_identical(nodes_base, nodes_test)
        res["swmm_links_b4b"] = _ds_all_identical(links_base, links_test)
    except Exception as e:  # noqa: BLE001 — a parse failure is a disclosed per-config datum, not a crash
        res["swmm_parse_error"] = f"{type(e).__name__}: {e}"
    out_base = rpt_base.with_suffix(".out")
    out_test = rpt_test.with_suffix(".out")
    res["swmm_out_bytes_b4b"] = bool(
        out_base.exists() and out_test.exists() and filecmp.cmp(out_base, out_test, shallow=False)
    )
    return res


def _ds_all_identical(dc: xr.Dataset, dr: xr.Dataset) -> bool:
    """True iff every shared data_var is byte-identical across the two parsed SWMM datasets."""
    shared_vars = [v for v in dc.data_vars if v in dr.data_vars]
    if not shared_vars:
        return False
    return all(compare_variable_exact(dc[v], dr[v])["identical"] for v in shared_vars)


def parse_resume_timestep(model_log: Path) -> float | None:
    """Extract the resume-boundary ``t=`` from the LAST resume marker in a tritonswmm model log.

    EITHER marker answers: TRITON restores the coupled SWMM state from a full-precision
    SNAPSHOT (``_TRITON_SNAPSHOT_RESTORE_MARKER``) or by REPLAYING the exchange history
    (``_TRITON_REPLAY_MARKER``), and both carry the identical ``...to t=`` shape precisely so
    one parse serves both. Keying on the replay literal alone -- which this did -- returns
    None on every snapshot-restored sim, so the b4b figure silently loses its resume vline
    on exactly the runs the fast path produces. Silent degradation rather than a wrong
    verdict, but the fix is the same two literals.

    Gotcha 71: the log is last-exec-only; for this n_resumes==1 experiment the last marker IS
    the only resume boundary. The two markers are mutually exclusive within one exec (see
    ``_TRITON_SNAPSHOT_RESTORE_MARKER``), so "the last of either" is unambiguous. Returns the
    float (TRITON sim-time units) or None when the log is unreadable or carries neither marker
    (-> no vline; never a false verdict).
    """
    try:
        text = model_log.read_text(errors="replace")
    except OSError:
        return None
    for marker in (_TRITON_SNAPSHOT_RESTORE_MARKER, _TRITON_REPLAY_MARKER):
        if marker not in text:
            continue
        # EMPTY-TAIL GUARD, and it is the SPLIT that has to be inside the guard rather
        # than inside the `try`. `.split()` on an empty or whitespace-only tail returns
        # `[]`, so `[0]` raises `IndexError` -- which the `except ValueError` below does
        # NOT catch, so the function raised where its own docstring promises `None`. The
        # old form placed `.split()[0]` OUTSIDE the `try` for no reason beyond expression
        # chaining, and widening the `except` to `(ValueError, IndexError)` would have
        # been the WRONG repair: it conflates "no token at all" with "a token that is not
        # a number", and it leaves the next reader of this chain free to append another
        # index. The shape below is NOT invented here -- it is lifted verbatim from
        # `resume_events._parse_leading_float`, which is the same token rule with this
        # guard already in place, and whose docstring already declares the two rules
        # IDENTICAL by intent.
        parts = text.rsplit(marker, 1)[1].strip().split()
        if not parts:
            return None
        try:
            return float(parts[0].rstrip(".,;"))
        except ValueError:
            return None
    return None


def resume_boundaries_from_schedule(schedule: Sequence[int] | None, reporting_interval: float | None) -> list[float]:
    """The K REQUESTED resume boundaries, in reporting-timestep MINUTES.

    Model-agnostic and K-complete, unlike ``parse_resume_timestep`` (its coupled-only
    ``_TRITON_REPLAY_MARKER`` yields nothing for a pure-TRITON arm, and the ``"w"``-truncated
    model log yields at most the LAST boundary) and unlike a naive ``config_NNNN.cfg`` glob
    (a completing sim re-executes past every interruption and OVERWRITES each kill-truncated
    cfg complete, so the surviving set is ``config_1..config_END`` -- EVERY reporting index,
    not the K boundaries). ``resume_interruption_schedule`` holds exactly K absolute checkpoint
    indices (``config/analysis.py`` validator: strictly increasing, ``>= 1``), so it yields
    exactly K boundaries for a K-resume sim on EITHER arm. Each index N maps to the figure's
    ``timestep`` x-axis by ``N * reporting_interval / 60`` -- the same
    ``reporting_tstep_iloc * (reporting_interval / 60)`` that
    ``process_simulation.return_filelist_by_tstep`` assigns each raster (``config_N.cfg`` and
    raster ``N`` share TRITON's ``print_id``, written together at ``output.h:705``). These are
    the REQUESTED boundaries; the realized kill lands at ``>= schedule[k]`` (poll granularity,
    arm-dependent), disclosed in the figure caption. Returns ``[]`` when the schedule or the
    interval is None (a clean-vs-clean pair -> no vline).
    """
    if not schedule or reporting_interval is None:
        return []
    return [float(n) * float(reporting_interval) / 60.0 for n in schedule]


def read_sub_resume_context(
    analysis_dir: Path, member_id: str, event_iloc: int
) -> tuple[Path | None, float | None, tuple[int, ...] | None]:
    """Resolve (resume tritonswmm model-log path, TRITON reporting interval s, requested
    resume-interruption schedule) for one member from its on-disk ``{member_id}.yaml``,
    reproducing the ``run_simulation.model_logfile_for`` convention (Gotcha 71) WITHOUT
    constructing a ``TRITONSWMM_analysis`` (keeps the kernel plain-dirs / no mkdir side effect).

    The synth compute-config experiment writes sim DATA under a scratch ``analysis_dir`` but
    routes model runtime logs to ``{experiment_cfg_yaml.parent}/logs/sims`` — and the primary
    cfg lives in the platformdirs CACHE tree, so a scratch-arm log glob matches nothing. The sub
    yaml carries the authoritative ``experiment_cfg_yaml`` pointer, ``TRITON_reporting_timestep_s``,
    AND ``resume_interruption_schedule``, so ONE read resolves the resume-marker log path (log dir
    + the FILENAME, taken from ``run_simulation.model_logfile_name`` so this reader cannot
    re-type the grammar — see ``_model_log_candidates`` for the event-identity form and the
    ordinal fallback), the reporting interval that sets the ``timestep`` axis /
    vline scale (a wrong interval mis-scales both), and the K REQUESTED resume-boundary
    indices (the durable, K-complete, model-agnostic vline source -- the surviving cfg set is
    NOT one; see ``resume_boundaries_from_schedule``). Tolerant: missing yaml / key / log ->
    that element is None (no vline / caller falls back), never raising.
    """
    sub_yaml = analysis_dir / f"{member_id}.yaml"
    try:
        cfg = yaml.safe_load(sub_yaml.read_text())
    except (OSError, yaml.YAMLError):
        return None, None, None
    if not isinstance(cfg, dict):
        return None, None, None
    interval = cfg.get("TRITON_reporting_timestep_s")
    reporting_interval = float(interval) if interval is not None else None
    _sched = cfg.get("resume_interruption_schedule")
    schedule = tuple(int(n) for n in _sched) if _sched else None
    primary = cfg.get("experiment_cfg_yaml")
    log_path: Path | None = None
    # Resolve the model-log dir the way model_logfile_for now does: structurally, from the
    # sub dir (`{primary_analysis_dir}/members/member_{member_id}` -> .parent.parent). The
    # `experiment_cfg_yaml` pointer is retained ONLY as a legacy fallback, because this
    # function reads arms that COMPLETED before the relocation and whose logs are still at
    # the config-adjacent path. The new location is tried before the legacy one -- but the
    # FILENAME form is decided first and the location only breaks a tie within a form (see
    # the ordering note below `primary`): an identity-keyed record outranks a position-keyed
    # one wherever either sits.
    #
    # A fallback is correct HERE and wrong in model_logfile_for. This reader is tolerant by
    # contract (missing log -> None -> the figure simply loses its resume vlines) and gates
    # no execution; model_logfile_for gates whether a simulation runs, where a fallback would
    # silently re-admit stale completion evidence.
    #
    # LEGACY-FALLBACK SCOPE -- experiment-bound, DELETE WHEN THE EXPERIMENT IS GONE.
    # The second candidate serves ONE experiment: the pure-TRITON / TRITON-SWMM two-arm
    # compute-config sweep whose logs were written by toolkit commit 513d5e1 or EARLIER --
    # 513d5e1 being the last commit under which model_logfile_for anchored sub model logs to
    # the config-adjacent path. The concrete analysis trees that need it are that
    # experiment's four sensitivity primaries:
    #     synth_cc_clean_triton, synth_cc_clean_tritonswmm,
    #     synth_cc_resume_tritonswmm, synth_cc_resume_triton
    # DELETION CRITERION: once none of those four trees survives on disk, or every one has
    # been re-run under a post-513d5e1 toolkit, the first candidate is total -- drop the
    # `if primary:` branch, this comment, and the now-unused `primary` read above.
    #
    # NAMES ARE OUTER AND ROOTS ARE INNER, so an IDENTITY-keyed record is preferred wherever it
    # lives over a POSITION-keyed one: the filename form decides first, the location only breaks
    # a tie within a form. That is a correction of the first cut, which searched root-major and
    # therefore let an ordinal-named record in the newer location outrank an identity-named one
    # in the older -- the attribution Decision 5's priority (1) forbids, since the two names do
    # not carry equal information.
    _roots = [Path(analysis_dir).parent.parent / "logs" / "sims"]
    if primary:
        _roots.append(Path(primary).parent / "logs" / "sims")
    _names = _model_log_candidates(cfg, member_id, event_iloc, base_dir=Path(analysis_dir))
    _candidates = [root / name for name in _names for root in _roots]
    log_path = next((c for c in _candidates if c.exists()), None)
    return log_path, reporting_interval, schedule


def _model_log_candidates(cfg: dict, member_id: str, event_iloc: int, *, base_dir: Path) -> list[str]:
    """The ONE filename this member's coupled model log may carry, given what the cfg can know.

    The name is taken from ``run_simulation.model_logfile_name`` -- the producer's own grammar
    -- with the event's STABLE slug projected from the config's events CSV
    (``_event_id_from_cfg``). This function used to spell the name itself, which is the
    hand-built-duplicate class ``model_logfile_for``'s docstring records; the grammar now has
    one home and this reader imports it.

    THE ORDINAL FALLBACK IS BOUND TO THE CASE WHERE THE IDENTITY IS NOT KNOWABLE, and that
    binding is the whole of the argument, not a tolerance. When ``event_id`` resolves, this
    returns the identity name and NOTHING ELSE: offering the ordinal name as a second candidate
    would let a position-keyed record answer for an event whose identity says the record is not
    its own, which is exactly the attribution Decision 5 ranks FIRST and ranks ABOVE the
    figure-completeness priorities it trades against. The ordinal name is returned only when the
    cfg cannot yield an identity at all -- no ``weather_events_to_simulate`` pointer, an
    unreadable CSV, or an ordinal past the end -- because there the alternative is not "a better
    name" but "no vlines", and a pre-relocation arm's only record IS ordinal-named.

    The accepted cost, stated so it is not discovered later: an arm whose cfg DOES resolve an
    identity but whose on-disk log is ordinal-named (every pre-change tree) now reads None and
    loses its resume vlines. That is the direction Decision 5 chose: lose a figure annotation
    rather than attribute one event's record to another.
    """
    from hhemt.run_simulation import model_logfile_name

    event_id = _event_id_from_cfg(cfg, event_iloc, base_dir=base_dir)
    if event_id is not None:
        return [model_logfile_name("tritonswmm", event_id, member_id)]
    return [f"model_tritonswmm_{member_id}_evt{event_iloc}.log"]


def _event_id_from_cfg(cfg: dict, event_iloc: int, *, base_dir: Path) -> str | None:
    """The stable event slug for one row of the config's events CSV, or None.

    Reproduces ``TRITONSWMM_analysis``'s own projection without constructing one: the analysis
    reads ``df_sims = pd.read_csv(weather_events_to_simulate)`` projected onto
    ``weather_event_indices`` and takes ``.loc[event_iloc, weather_event_indices]``; the same
    two steps here yield the same indexer dict, and ``compute_event_id_slug`` is the producer's
    own mint.

    A RELATIVE ``weather_events_to_simulate`` IS RESOLVED AGAINST ``base_dir`` -- the member's
    own directory, where the yaml this cfg was read from lives -- and never against the process
    working directory. Neither the pydantic field nor any validator absolutizes it, so production
    inherits pandas' cwd-relative read; this reader STATES a base instead of inheriting a
    variable, because the same tree must not answer with one event's record or another depending
    on where the process happened to start. The stated base is the only one the yaml can name.

    Tolerant by contract: a config written before these fields existed, an unreadable CSV, or an
    ordinal past the end returns None, which is the caller's signal that the identity is NOT
    knowable rather than an error.
    """
    from hhemt.scenario import compute_event_id_slug

    csv_path = cfg.get("weather_events_to_simulate")
    indices = cfg.get("weather_event_indices")
    if not csv_path or not indices:
        return None
    resolved = Path(csv_path)
    if not resolved.is_absolute():
        resolved = Path(base_dir) / resolved
    try:
        import pandas as pd

        row = pd.read_csv(resolved).loc[event_iloc, list(indices)]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return compute_event_id_slug(row.to_dict())


def build_binary_timestep_figure(
    triton_b4b: dict[str, xr.DataArray],
    *,
    config_label: str,
    resume_timesteps_min: Sequence[float] = (),
):
    """Binary-per-timestep heatmap for one config: rows = TRITON output-type, x = timestep,
    z = identical(1=green)/differ(0=red); one dashed black vline per REQUESTED resume boundary,
    short-labelled r1..rK. ``resume_timesteps_min`` is the FULL K-element boundary list ALREADY
    in reporting-timestep MINUTES (produced by ``resume_boundaries_from_schedule``), so the figure
    applies NO unit conversion -- ``x=float(t)`` places each vline directly. Pass ``()`` for a
    clean-vs-clean pair (no boundary). Reuses eda._config_diff._heatmap. Plotly imported lazily so
    the comparison kernel does not require plotly at import time (keeps the fast-tier unit test
    lean). The boundary parameter name/shape matches the Phase-6 both-arms
    ``build_binary_timestep_figure`` so that generalization only swaps the data parameter."""
    import plotly.graph_objects as go

    from hhemt.eda._config_diff import _heatmap

    rows = [v for v in TRITON_VARS if v in triton_b4b and triton_b4b[v].size]
    if not rows:
        return go.Figure()
    x = [float(t) for t in triton_b4b[rows[0]]["timestep"].values]
    z = [[1 if bool(b) else 0 for b in triton_b4b[v].values] for v in rows]
    fig = go.Figure(
        _heatmap(
            None,
            z,
            x=x,
            y=rows,
            colorscale=[[0.0, "crimson"], [1.0, "seagreen"]],
            zmin=0,
            zmax=1,
            cbar_title="byte-identical (1=yes)",
            cbar_x=1.02,
            cbar_y=0.5,
            cbar_len=0.9,
        )
    )
    for k, t in enumerate(resume_timesteps_min, start=1):
        fig.add_vline(
            x=float(t),
            line_dash="dash",
            line_color="black",
            annotation_text=f"r{k}",
            annotation_position="top",
        )
    fig.update_layout(
        title=f"Raw per-timestep clean-versus-resume identity: {config_label}",
        xaxis_title="reporting timestep (min)",
        yaxis_title="raw output type",
        height=300,
        margin=dict(l=90, r=90, t=50, b=40),
    )
    return fig


# --- Promotable calc member (ADR-9): the b4b figures' WITHIN-PRIMARY producer -----------
#
# check_raw_byte_identity is single-arm by construction (primary R12(b)): it reads ONLY the passed
# primary's own members' raw per-timestep rasters and NEVER reaches a sibling primary.
# It writes ONE backing artifact ALWAYS -- real grids or an honest-degradation marker --
# so the registered report() target never raises WorkflowError:
#   * eda/raw_byte_identity.zarr   config-vs-config raw identity over the primary's CLEAN
#                                   subs (the raw-per-timestep analog of check_cross_sim_identity)
#   * eda/b4b_clean_vs_resume.zarr  clean-vs-resume raw identity, pairing each resume sub with
#                                   its clean config-counterpart WITHIN the primary. Real only
#                                   when the primary carries both arms; degrades otherwise (the
#                                   synth experiment runs clean/resume as SEPARATE primaries --
#                                   config/eda.py -- so the FULL cross-PRIMARY heatmap is the
#                                   R13-deferred combine artifact, not this).


def _b4b_enabled_model(sub) -> str:
    """The raw-raster-bearing model arm for a sub: the coupled adapter when one is enabled, else
    any other TRITON-reading one.

    swmm-only subs have no TRITON raster tier and are skipped by the caller (returns ''). The
    enabled set is the analysis's own, and the preference is the descriptor's, so no model name is
    spelled here (DR-3).
    """
    from hhemt.adapters import _triton_family, registry

    enabled = [key for key in sub._get_enabled_model_types() if _triton_family.writes_triton_outputs(key)]
    if not enabled:
        return ""
    coupled = [key for key in enabled if registry.descriptor(key).is_coupled]
    return (coupled or enabled)[0]


def _b4b_sub_raw_bin_dir(sub, model: str, raw_out_type: str) -> Path | None:
    """First present ``{sim}/out_{model}/{raw_out_type}`` raw dir under a sub, else None.

    Read-only glob over the sub's ``simulation_directory`` (plain dirs; no scenario
    construction, so no mkdir side effect). None == raw outputs absent (cleared or never
    written) -> the raw-cleared degradation signal.
    """
    try:
        sim_root = Path(sub.analysis_paths.simulation_directory)
    except AttributeError:
        return None
    for out_dir in sorted(sim_root.glob(f"*/out_{model}")):
        cand = out_dir / raw_out_type
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    return None


def _b4b_n_resumes(primary, member_id) -> int:
    """Max ``n_resumes`` for one member_id from ``primary.df_status`` (R9); 0 on any absence.

    ``df_status``'s member_id may carry the ``member_`` prefix while sub keys are bare -- normalize.
    """
    try:
        df = primary.df_status
    except Exception:  # noqa: BLE001 -- df_status is best-effort; absence -> clean
        return 0
    cols = getattr(df, "columns", [])
    _id_col = resolve_member_id_column(cols)
    if df is None or "n_resumes" not in cols:
        return 0
    if _id_col is None:
        warn_missing_member_id_column("df_status (b4b resume census)", cols)
        return 0

    def _norm(v: object) -> str:
        s = str(v)
        return s[len("member_") :] if s.startswith("member_") else s

    want = _norm(member_id)
    vals: list[int] = []
    for raw_id, n in zip(df[_id_col], df["n_resumes"], strict=False):
        if _norm(raw_id) != want:
            continue
        if n is None or (isinstance(n, float) and np.isnan(n)):
            continue
        vals.append(int(n))
    return max(vals) if vals else 0


def _b4b_config_identity(sub) -> tuple:
    """Compute-config identity for clean/resume pairing (excludes the resume knob)."""
    c = getattr(sub, "cfg_analysis", None)
    return (
        str(getattr(c, "run_mode", "")),
        int(getattr(c, "n_mpi_procs", 0) or 0),
        int(getattr(c, "n_omp_threads", 0) or 0),
        int(getattr(c, "n_gpus", 0) or 0),
        int(getattr(c, "n_nodes", 0) or 0),
        str(getattr(c, "hpc_ensemble_partition", "") or ""),
        # DEFENCE-IN-DEPTH parity with compute_sensitivity._config_identity (primary R12):
        # each primary carries exactly one arm today, so two arms never share a bucket; the
        # component makes clean/resume pairing correct if the single-model restriction lifts.
        _b4b_enabled_model(sub),
    )


def _b4b_config_attrs(sub) -> dict:
    """Attrs dict in the shape _config_diff._derive_config_label / _gpu_hardware consume
    (they key on 'hpc.partition'), sourced from the sub's cfg_analysis (NOT the member_id)."""
    c = getattr(sub, "cfg_analysis", None)
    return {
        "run_mode": str(getattr(c, "run_mode", "") or ""),
        "n_gpus": int(getattr(c, "n_gpus", 0) or 0),
        "n_mpi_procs": int(getattr(c, "n_mpi_procs", 0) or 0),
        "n_omp_threads": int(getattr(c, "n_omp_threads", 0) or 0),
        "n_nodes": int(getattr(c, "n_nodes", 0) or 0),
        "hpc.partition": str(getattr(c, "hpc_ensemble_partition", "") or ""),
    }


def _b4b_family_key(sub) -> str:
    """Hardware-family bucket key: 'cpu' for every non-GPU config, 'gpu' for EVERY GPU
    config regardless of GPU hardware (the N3 ruling comment below states why).
    Comparisons are WITHIN a family only (BIT4BIT is within-backend).

    Same DEVICE-CLASS axis as _config_diff._hw_family_key; NOT the per-hardware axis
    sensitivity_benchmarking._hardware_family implements.
    """
    c = getattr(sub, "cfg_analysis", None)
    if str(getattr(c, "run_mode", "") or "") != "gpu":
        return "cpu"
    # N3 (user ruling): ONE GPU family, not one per GPU hardware. Every GPU config is
    # compared against a SINGLE deterministically-chosen GPU reference, so "GPU results
    # do not vary across hardware" becomes a testable claim the panel either confirms or
    # refutes. Splitting by hardware made it unfalsifiable: each hardware was its own
    # reference, so cross-hardware divergence could not appear. Serial CPU was rejected
    # as the GPU reference because GPU-vs-CPU raw rasters are never bit-identical
    # (BIT4BIT is a double-precision serial-oracle property), which would turn the panel
    # into a magnitude view rather than an identity view.
    return "gpu"


def _b4b_device_key(sub) -> tuple:
    """Ascending device-count sort key so a family's MINIMUM-device config (serial-CPU /
    1-GPU) is picked as its within-family byte-identity reference (F3c)."""
    c = getattr(sub, "cfg_analysis", None)
    return (
        int(getattr(c, "n_nodes", 0) or 0),
        int(getattr(c, "n_gpus", 0) or 0),
        int(getattr(c, "n_mpi_procs", 0) or 0),
        int(getattr(c, "n_omp_threads", 0) or 0),
    )


def _b4b_ref_key(member: tuple) -> tuple:
    """Within-family reference ordering for a (member_id, sub) member — deterministic under ties.

    _b4b_device_key alone ties GPU x1 (a6000) against GPU x1 (a100-80), and min() would then
    resolve on members' arrival order (a glob order), so the starred reference row could move
    between renders of the SAME data. Tiebreak on the ensemble partition alphabetically
    (selects gpu-a100-80), then on member_id. Which GPU hardware wins is immaterial; that the rule
    is deterministic is not.
    """
    return (
        _b4b_device_key(member[1]),
        str(_b4b_config_attrs(member[1]).get("hpc.partition", "")),
        str(member[0]),
    )


def _b4b_dataset(
    per_config: dict[str, dict[str, tuple[xr.DataArray, xr.DataArray]]],
    meta: dict[str, dict],
    *,
    boundaries,
    raw_out_type: str,
    interval: float,
    degraded: bool,
    degraded_reason: str,
    reference_config_by_family: dict[str, str],
    n_replicates: dict[str, int] | None = None,
) -> xr.Dataset:
    """Stack {config: {var: (identical_da, mad_da)}} into the b4b DATA CONTRACT Dataset:
    `identical` + `max_abs_diff` on (compute_config, raw_output_type, timestep), plus
    per-compute_config 1-D vars (config_label / family / is_reference / run_mode /
    hpc_partition / n_gpus / n_mpi / n_omp / n_nodes) and the dataset attrs data-viz reads."""
    import json as _json

    id_das: list[xr.DataArray] = []
    mad_das: list[xr.DataArray] = []
    labels: list[str] = []
    for cfg in sorted(per_config):
        var_map = per_config[cfg]
        rows = [v for v in TRITON_VARS if v in var_map and var_map[v][0].size]
        if not rows:
            continue
        rot = xr.DataArray(list(rows), dims="raw_output_type", name="raw_output_type")
        id_das.append(xr.concat([var_map[v][0].astype("float64").rename(None) for v in rows], dim=rot))
        mad_das.append(xr.concat([var_map[v][1].astype("float64").rename(None) for v in rows], dim=rot))
        labels.append(cfg)
    if not id_das:
        ds = xr.Dataset({"identical": xr.DataArray(np.array(np.nan, dtype="float64"))})
    else:
        cc = xr.DataArray(labels, dims="compute_config", name="compute_config")
        identical = xr.concat(id_das, dim=cc, join="outer").transpose("compute_config", "raw_output_type", "timestep")
        max_abs_diff = xr.concat(mad_das, dim=cc, join="outer").transpose(
            "compute_config", "raw_output_type", "timestep"
        )
        ds = xr.Dataset({"identical": identical, "max_abs_diff": max_abs_diff})

        def _sa(key):
            return xr.DataArray(
                [meta[c][key] for c in labels], dims="compute_config", coords={"compute_config": labels}
            )

        ds["config_label"] = _sa("config_label")
        ds["family"] = _sa("family")
        ds["is_reference"] = xr.DataArray(
            [bool(meta[c]["is_reference"]) for c in labels], dims="compute_config", coords={"compute_config": labels}
        )
        ds["run_mode"] = _sa("run_mode")
        ds["hpc_partition"] = _sa("hpc_partition")
        # N4: the replicate DENOMINATOR behind each collapsed row. Persisted so the
        # renderer can disclose it (Gate-0 count-don't-eyeball) rather than the reader
        # inferring that 9 rows means 9 runs. Legacy (pre-N4) datasets omit the variable
        # entirely, which is the guard the caption code keys on.
        ds["n_replicates"] = xr.DataArray(
            [int((n_replicates or {}).get(c, 1)) for c in labels],
            dims="compute_config",
            coords={"compute_config": labels},
        )
        for _k in ("n_gpus", "n_mpi", "n_omp", "n_nodes"):
            ds[_k] = xr.DataArray(
                [int(meta[c][_k]) for c in labels], dims="compute_config", coords={"compute_config": labels}
            )
    ds.attrs.update(
        {
            "degraded": int(bool(degraded)),
            "degraded_reason": str(degraded_reason or ""),
            "raw_output_type": raw_out_type,
            "reporting_interval": interval,
            "reporting_interval_units": "s",
            "resume_boundaries": [float(b) for b in boundaries],
            "resume_boundaries_units": "min",
            "units_by_raw_output_type": _json.dumps(
                {"max_flood_depth": "m", "flood_depth": "m", "unit_discharge_x": "m2/s", "unit_discharge_y": "m2/s"}
            ),
            "reference_config_by_family": _json.dumps(reference_config_by_family),
        }
    )
    # The artifact is written without `_write_output`, so the unit of every numeric variable is stamped here.
    apply_cf_attributes(ds, "eda_raw_byte_identity")
    return ds


def _collapse_replicates(per_config: dict, meta: dict) -> tuple[dict, dict, dict[str, int]]:
    """Fold member_id-keyed b4b results into ONE entry per COMPUTE CONFIG (N4).

    `per_config` is keyed by member_id (`gpu_0_r1`, `gpu_0_r2`, ...) while the rendered row
    LABEL is `meta[member]["config_label"]`, which by contract omits the replicate suffix
    (`_config_diff._derive_config_label`: "Replicate suffixes (``_r1``/``_r2``) are NOT
    in the identity"). The figure therefore drew 16 rows carrying 9 distinct labels, and
    two byte-identical y-labels read as a rendering bug rather than as two replicates.

    Aggregation is worst-case and disclosed, not averaged:
      * `identical` -> logical AND across replicates. A compute config is byte-identical
        to the reference only if EVERY replicate of it is. An OR would let one lucky
        replicate launder a real divergence.
      * `max_abs_diff` -> max across replicates (worst case), matching the AND.
    Both are elementwise over (raw_output_type, timestep). Returns
    (per_label, meta_by_label, n_replicates_by_label); the caller MUST surface the
    replicate denominator in the caption per the Gate-0 count-don't-eyeball rule.

    RAGGED COORDINATES. Two replicates of one config need not share a timestep set:
    `compare_triton_raw_timeseries` restricts each comparison to `ref_index & replicate_index`
    PER PAIR, so replicates whose sims completed different numbers of reporting steps yield
    different indices. Both folds therefore select the INTERSECTION before combining. Aligning
    on the FIRST replicate's index instead would silently DROP every coordinate only later
    replicates measured, so a divergence one replicate observed would render as
    byte-identical -- the one claim this figure must never make falsely. Intersecting also
    keeps the disclosed `n_replicates` denominator TRUE for every rendered cell: each
    surviving cell rests on all N. A coordinate not measured by every replicate is out of
    the collapsed comparison, mirroring the producer's own shared-index rule one layer down;
    `_b4b_dataset` concatenates with `join="outer"`, so it survives in the grid as NaN.
    """
    import functools as _ft

    import numpy as _np

    by_label: dict[str, list[str]] = {}
    for member in per_config:
        by_label.setdefault(str(meta[member]["config_label"]), []).append(member)

    out_pc: dict[str, dict] = {}
    out_meta: dict[str, dict] = {}
    n_rep: dict[str, int] = {}
    for label, sas in by_label.items():
        n_rep[label] = len(sas)
        # Reference status is a property of the CONFIG: if any replicate was chosen as
        # the family reference, the collapsed row is the reference row.
        out_meta[label] = dict(meta[sas[0]])
        out_meta[label]["is_reference"] = any(bool(meta[s]["is_reference"]) for s in sas)
        var_names: set[str] = set()
        for s in sas:
            var_names |= set(per_config[s])
        merged: dict[str, tuple] = {}
        for var in var_names:
            ids = [per_config[s][var][0] for s in sas if var in per_config[s]]
            mads = [per_config[s][var][1] for s in sas if var in per_config[s]]
            if not ids:
                continue
            shared = _ft.reduce(_np.intersect1d, [d["timestep"].values for d in ids])
            id_da = ids[0].sel(timestep=shared)
            mad_da = mads[0].sel(timestep=shared)
            for extra_id, extra_mad in zip(ids[1:], mads[1:], strict=False):
                id_da = id_da & extra_id.sel(timestep=shared)
                mad_da = _np.fmax(mad_da, extra_mad.sel(timestep=shared))
            merged[var] = (id_da, mad_da)
        out_pc[label] = merged
    return out_pc, out_meta, n_rep


def check_raw_byte_identity(primary, *, cfg_analysis, eda_cfg):
    """WITHIN-PRIMARY raw per-timestep byte-for-byte producer for the compute_config_byte_identity ReportingSet.

    Reads ONLY the raw outputs of the subs of the passed primary, in a single arm.
    Writes ``eda/raw_byte_identity.zarr`` ALWAYS, holding a real per-family cross-config grid
    or a degraded marker, so that the single ``report()`` target renders. The comparison is
    PER-FAMILY over the primary's OWN subs. Each config compares against the minimum-device
    reference of the family of the config, so the ONE figure is applicable and non-degraded on BOTH the
    clean and the resume primary. The within-primary ``b4b_clean_vs_resume`` figure is
    removed. The clean-vs-resume comparison lives on the combine surface,
    ``cross_experiment_intercomparison``. Returns a single EdaResult carrying the per-family verdict.
    """
    import dataclasses as _dc
    import json as _json

    from hhemt.analysis_validation import CheckResult, _iter_members_or_self
    from hhemt.eda._result import EdaResult
    from hhemt.report_plot_ids import canonical_plot_id
    from hhemt.report_renderers._figure_emission import emit_data_artifact_with_sources

    name = "Raw byte-for-byte identity"
    raw_out_type = str(getattr(cfg_analysis, "TRITON_raw_output_type", "bin") or "bin")
    interval = float(getattr(cfg_analysis, "TRITON_reporting_timestep_s", 60.0) or 60.0)
    schedule = getattr(cfg_analysis, "resume_interruption_schedule", None)
    boundaries = resume_boundaries_from_schedule(schedule, interval)

    analysis_dir = Path(primary.analysis_paths.analysis_dir)
    eda_dir = analysis_dir / "eda"

    from hhemt.config_labels import _derive_config_label

    # gather: (member_id, sub, model, raw_bin_dir, n_resumes)
    subs: list[tuple] = []
    for member_id, sub in _iter_members_or_self(primary):
        model = _b4b_enabled_model(sub)
        if not model:
            # A sub with no TRITON-reading adapter enabled has no raster tier to compare.
            continue
        raw_bin = _b4b_sub_raw_bin_dir(sub, model, raw_out_type)
        n_res = _b4b_n_resumes(primary, member_id) if member_id is not None else 0
        label = str(member_id) if member_id is not None else "self"
        subs.append((label, sub, model, raw_bin, n_res))

    # PER-FAMILY cross-config raw byte-identity over the primary's OWN subs. Applicable
    # on BOTH the clean primary (n_resumes==0) and the resume primary (n_resumes>0): each family
    # is compared within itself against its minimum-device reference (serial-CPU for the cpu
    # class; 1-GPU for the single GPU class -- the DEVICE-CLASS axis at _b4b_family_key
    # collapses every GPU hardware into one class), so a GPU config is NEVER compared to a CPU
    # config. The clean-vs-resume comparison lives on the combine surface
    # (cross_experiment_intercomparison), NOT here (F8: the old within-primary b4b_clean_vs_resume
    # figure is removed).
    with_raw = [s for s in subs if s[3] is not None]
    families: dict[str, list[tuple]] = {}
    for s in with_raw:
        families.setdefault(_b4b_family_key(s[1]), []).append(s)

    per_config: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    contrib: list = []
    reference_config_by_family: dict[str, str] = {}
    # family -> the distinct (y, x) grid shapes its members declare, kept only when more than one.
    mixed_grid_families: dict[str, list[tuple[int, int]]] = {}

    def _meta_for(s, family: str, is_ref: bool) -> dict:
        a = _b4b_config_attrs(s[1])
        return {
            "config_label": _derive_config_label(a),
            "family": family,
            "is_reference": is_ref,
            "run_mode": a["run_mode"],
            "hpc_partition": a["hpc.partition"],
            "n_gpus": a["n_gpus"],
            "n_mpi": a["n_mpi_procs"],
            "n_omp": a["n_omp_threads"],
            "n_nodes": a["n_nodes"],
        }

    for family, members in sorted(families.items()):
        # Byte identity is defined WITHIN one grid: compare_triton_raw_timeseries decodes both
        # members' rasters with ONE index stub sized from the reference's header, so a member on
        # another grid cannot be decoded (xarray CoordinateValidationError, measured on the
        # DEM-resolution ladder). A family that holds more than one grid shape is therefore not
        # compared at all and the figure degrades honestly. A per-grid comparison is NOT done
        # here: _collapse_replicates folds rows by config_label, which carries no grid, so a
        # per-grid comparison would fold different grids into one row and claim an identity no
        # one measured.
        _grids = sorted({g for g in (_b4b_grid_shape(m[3], raw_out_type) for m in members) if g is not None})
        if len(_grids) > 1:
            mixed_grid_families[family] = _grids
            continue
        ref = min(members, key=_b4b_ref_key)
        ref_meta = _meta_for(ref, family, True)
        reference_config_by_family[family] = ref_meta["config_label"]
        # the reference row itself (self-compare -> all-identical baseline marker, F3c)
        ref_self = compare_triton_raw_timeseries(ref[3], ref[3], reporting_interval=interval, raw_out_type=raw_out_type)
        if ref_self:
            per_config[ref[0]] = ref_self
            meta[ref[0]] = ref_meta
            contrib.append((ref[1], ref[3]))
        for s in members:
            if s is ref:
                continue
            tri = compare_triton_raw_timeseries(ref[3], s[3], reporting_interval=interval, raw_out_type=raw_out_type)
            if tri:
                per_config[s[0]] = tri
                meta[s[0]] = _meta_for(s, family, False)
                contrib.append((s[1], s[3]))

    # N4: collapse r1/r2 replicates so the figure draws ONE row per compute config.
    # Done AFTER the per-family comparison loop (each replicate is compared against the
    # reference in its own right) and BEFORE _b4b_dataset, so the compute_config DIM is
    # the config label rather than the member_id.
    per_config, meta, n_replicates = _collapse_replicates(per_config, meta)
    degraded = bool(mixed_grid_families) or not per_config
    degraded_reason = ""
    if mixed_grid_families:
        _described = "; ".join(
            f"{fam} family: {len(grids)} grids ({', '.join(f'{ny} x {nx} cells' for ny, nx in grids)})"
            for fam, grids in sorted(mixed_grid_families.items())
        )
        degraded_reason = (
            "byte identity is defined within one grid, and this sweep's members run on different grids "
            f"[{_described}]; a mixed-resolution sweep is compared by the dem_resolution reporting set"
        )
    elif degraded:
        degraded_reason = (
            "no member with present raw outputs in this sweep (raw cleared or absent); "
            "raw outputs must be preserved for this figure (clear_raw disabled)"
            if not with_raw
            else "no within-family compute configuration pair with present raw outputs"
        )

    eda_dir.mkdir(parents=True, exist_ok=True)
    plot_id = canonical_plot_id("raw_byte_identity")
    artifact = eda_dir / f"{plot_id}.zarr"
    ds = _b4b_dataset(
        per_config,
        meta,
        boundaries=boundaries,
        raw_out_type=raw_out_type,
        interval=interval,
        degraded=degraded,
        degraded_reason=degraded_reason,
        reference_config_by_family=reference_config_by_family,
        n_replicates=n_replicates,
    )
    _encoding = {"identical": {"dtype": "float64"}}
    if "max_abs_diff" in ds:
        _encoding["max_abs_diff"] = {"dtype": "float64"}
    write_zarr(ds, artifact, chunks=None, encoding=_encoding)
    # DECLARE WHAT WAS READ. This check never opens analysis_datatree.zarr; it byte-compares
    # the RAW TRITON per-timestep rasters and nothing else. The file list is exactly what
    # return_fpath_wlevels globs -- the four MH/H/QX/QY prefixes named in the disclosed-
    # denominator comment below -- so the declaration is those files, per member, deduped.
    # It is NOT the SWMM hydraulics.inp/.rpt: compare_swmm_raw exists in this module but has
    # no caller, and check_raw_byte_identity invokes only compare_triton_raw_timeseries.
    # _validate_source_path refuses a bare non-zarr DIRECTORY but accepts FILES, so the raw
    # dirs are expanded to their enclosed per-timestep files -- the remedy the gate's own
    # rejection message prescribes. Absent files are non-fatal at harvest (ADR-6 D3 skip-with-
    # warning), so a raw-cleared primary degrades rather than failing the bundle.
    srcs: list[Path] = []
    for _sub, _raw_bin in contrib:
        _df = return_fpath_wlevels(_raw_bin, interval)
        srcs.extend(Path(_p) for _col in _df.columns for _p in _df[_col].dropna())
    from hhemt.utils import resolve_experiment_tree

    srcs = list(dict.fromkeys(srcs)) or [resolve_experiment_tree(analysis_dir)]
    emit_data_artifact_with_sources(
        artifact_path=artifact, source_paths=srcs, analysis_dir=analysis_dir, plot_id=plot_id
    )

    # --- verdict (per-family framing; deterministic — within-family identity IS expected) ---
    has_grid = "compute_config" in getattr(ds["identical"], "dims", ())
    n_diff = int((ds["identical"] == 0.0).sum()) if has_grid else 0
    passed = (not degraded) and (n_diff == 0)
    if degraded:
        summary = f"per-family raw byte-identity: degraded ({degraded_reason})"
    elif n_diff == 0:
        fams = ", ".join(f"{k} (ref {v})" for k, v in sorted(reference_config_by_family.items()))
        # DISCLOSED DENOMINATOR. The comparison is variable-scoped, not tree-wide: its file list
        # comes from return_fpath_wlevels, which globs exactly four hardcoded prefixes
        # (MH/H/QX/QY, process_simulation.return_fpath_wlevels). Naming them here matters under a SPLIT
        # PIN, where the arms' output-file SETS legitimately differ -- a resume arm at 5d2ad1e8
        # also writes one GR_* ghost-ring side-file per checkpoint per rank, which this check
        # neither reads nor should read (the clean arm has none, so a cross-arm comparison of
        # them is undefined). Without the denominator an unqualified "byte-identical" invites a
        # reader to assume the ring files were covered.
        _rots = ", ".join(str(v) for v in ds["raw_output_type"].values)
        summary = (
            f"per-family raw byte-identity: every compute configuration is byte-identical to its "
            f"within-family reference across raw output types [{_rots}] [{fams}]"
        )
    else:
        summary = (
            f"per-family raw byte-identity: {n_diff} (compute configuration, raw-type, timestep) "
            f"{_plural(n_diff, 'cell differs', 'cells differ')} from their within-family reference"
        )
    verdict = CheckResult(
        name=name,
        level="aggregate",
        passed=passed,
        summary=summary,
        # SELF-REPORTED from the path actually taken: this check byte-compares the RAW
        # per-timestep rasters, never the consolidated summary tier, so its floor is
        # float64 eps. `_status_of` treats instrument="raw_rasters" as an UNQUALIFIED
        # pass -- which is correct here and is why the tier must be self-reported
        # rather than assumed from the check's name.
        instrument="raw_rasters",
        detection_floor=float(np.finfo(np.float64).eps),
    )
    (eda_dir / "raw_byte_identity.verdict.json").write_text(_json.dumps(_dc.asdict(verdict), indent=2, default=str))
    return EdaResult(verdict=verdict, artifact_path=artifact, plot_id="raw_byte_identity", skipped=False)
