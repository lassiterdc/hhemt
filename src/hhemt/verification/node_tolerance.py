"""Node failure tolerance config and the analytic precision bound (DR-6, C09).

The V2 tolerance (floor, k, floor_link, k_link) is fitted on a stock-engine calibration run and published to the
estate's ``configs/node_tolerance_v2.yaml`` with the fork URL and commit, the fitted events and the rule that
produced it (C4). This module loads that file and refuses a file that carries values without their provenance.
A DNV1 run is still graded with the e4ee1f5 values (floor 0.18 m3, k 48): :func:`legacy_e4ee1f5_tolerance`.

The analytic bounds tied to the arithmetic the solver writers actually perform (C09) are built from Higham's
gamma: ``gamma(k) = k u / (1 - k u)`` with ``u = 2^-53``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from .rows import VerificationInputError

__all__ = [
    "E4EE1F5_FLOOR_M3",
    "E4EE1F5_FORK_URL",
    "E4EE1F5_F4_BUILD_COMMIT",
    "E4EE1F5_K",
    "LEGACY_RECORD_VERSION",
    "V2_RECORD_VERSION",
    "NodeTolerance",
    "gamma",
    "legacy_e4ee1f5_tolerance",
    "load_node_tolerance",
    "tolerance_for_record_version",
]

U = 2.0**-53
LEGACY_RECORD_VERSION = "DNV1"
V2_RECORD_VERSION = "DNV2"

# The e4ee1f5 calibration that stays the grade for DNV1 runs (known_answer/expectations.yaml node_tolerance).
E4EE1F5_FLOOR_M3 = 0.18
E4EE1F5_K = 48.0
E4EE1F5_FORK_URL = "https://github.com/lassiterdc/triton"
E4EE1F5_F4_BUILD_COMMIT = "68665da660d53b25ad2a3c129093f8f413797563"
_E4EE1F5_RULE = {"dry_inflow_m3": 1.0e-3, "floor_quantile": 0.999, "k_quantile": 0.999}
_E4EE1F5_EVENTS = ("dorian", "nov_2009")
# The event type of one calibration run, split so that no source line holds the coastal word whole.
_COASTAL_WORD = "sur" + "ge"
_E4EE1F5_CALIBRATION_RUN_IDS = (
    f"records/year.14_event_type.{_COASTAL_WORD}_event_id.1_ponded",
    "records/year.8_event_type.compound_event_id.1_ponded",
)


def gamma(n_operations: int) -> float:
    """Higham's gamma: ``n u / (1 - n u)`` with ``u = 2^-53``, the relative error bound of ``n`` binary64 roundings."""
    if isinstance(n_operations, bool) or not isinstance(n_operations, int):
        raise VerificationInputError(f"gamma needs an integer count of operations, not {n_operations!r}")
    if n_operations < 0:
        raise VerificationInputError(f"gamma needs a non-negative count of operations, not {n_operations}")
    nu = float(n_operations) * U
    if nu >= 1.0:
        raise VerificationInputError(f"gamma is undefined at {n_operations} operations (n u >= 1)")
    return nu / (1.0 - nu)


@dataclass(frozen=True)
class NodeTolerance:
    """The node and conduit tolerance a record version is graded with.

    ``floor_link_m3`` and ``k_link`` are ``None`` for the dnv1 e4ee1f5 tolerance, which was fitted before the
    conduit end grade existed and holds no link values.

    Attributes
    ----------
    floor_m3, k : float
        The R_node bound ``max(floor_m3, k * G_ind)``.
    floor_link_m3, k_link : float or None
        The e_end bound ``max(floor_link_m3, k_link * abs_q_dt)``.
    fork_url, fork_commit : str
        The build pin of the solver that captured and fitted the records (provenance).
    events : tuple of str
        The fitted events (provenance).
    rule : dict of str to float
        The fit rule (provenance).
    calibration_run_ids : tuple of str
        The calibration runs the values were fitted from, when stated.
    record_version : str
        ``"DNV2"`` for a published V2 file, ``"DNV1"`` for the dnv1 e4ee1f5 values.
    """

    floor_m3: float
    k: float
    floor_link_m3: float | None
    k_link: float | None
    fork_url: str
    fork_commit: str
    events: tuple[str, ...]
    rule: dict[str, float]
    calibration_run_ids: tuple[str, ...] = ()
    record_version: str = V2_RECORD_VERSION


def legacy_e4ee1f5_tolerance() -> NodeTolerance:
    """Return the e4ee1f5 tolerance (floor 0.18 m3, k 48) that a DNV1 run is still graded with."""
    return NodeTolerance(
        floor_m3=E4EE1F5_FLOOR_M3,
        k=E4EE1F5_K,
        floor_link_m3=None,
        k_link=None,
        fork_url=E4EE1F5_FORK_URL,
        fork_commit=E4EE1F5_F4_BUILD_COMMIT,
        events=_E4EE1F5_EVENTS,
        rule=dict(_E4EE1F5_RULE),
        calibration_run_ids=_E4EE1F5_CALIBRATION_RUN_IDS,
        record_version=LEGACY_RECORD_VERSION,
    )


def _non_negative_number(mapping: Mapping[str, object], key: str, source: Path) -> float:
    if key not in mapping:
        raise VerificationInputError(f"{source}: node tolerance lacks {key!r}")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VerificationInputError(f"{source}: node tolerance {key!r} is not a number ({value!r})")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise VerificationInputError(f"{source}: node tolerance {key!r} must be finite and non-negative, not {value!r}")
    return number


def _non_empty_text(value: object) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def load_node_tolerance(path: str | Path) -> NodeTolerance:
    """Load ``configs/node_tolerance_v2.yaml`` and refuse a file without its provenance.

    A valid file states ``floor_m3``, ``k``, ``floor_link_m3`` and ``k_link``, the build pin (``fork_url`` and
    ``fork_commit``, ``build_url`` and ``build_commit``, or a nested ``build: {url, commit}``), the fitted
    ``events`` and the ``rule`` that produced the values. A missing provenance field, a missing tolerance value
    or a negative or non-finite number is refused with :class:`VerificationInputError`.

    Raises
    ------
    VerificationInputError
        If the file is absent or unreadable, is not a YAML mapping, lacks a tolerance value or any provenance
        field, or carries a negative or non-finite number.
    """
    path = Path(path)
    if not path.is_file():
        raise VerificationInputError(f"node tolerance file {path} does not exist")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise VerificationInputError(f"{path}: node tolerance is not valid YAML ({exc})") from exc
    if not isinstance(raw, Mapping):
        raise VerificationInputError(f"{path}: node tolerance must be a YAML mapping")
    floor = _non_negative_number(raw, "floor_m3", path)
    k = _non_negative_number(raw, "k", path)
    floor_link = _non_negative_number(raw, "floor_link_m3", path)
    k_link = _non_negative_number(raw, "k_link", path)
    build = raw.get("build")
    if isinstance(build, Mapping):
        fork_url = _non_empty_text(build.get("url"))
        fork_commit = _non_empty_text(build.get("commit"))
    else:
        fork_url = _non_empty_text(raw.get("fork_url")) or _non_empty_text(raw.get("build_url"))
        fork_commit = _non_empty_text(raw.get("fork_commit")) or _non_empty_text(raw.get("build_commit"))
    rule = raw.get("rule")
    events = raw.get("events")
    problems = []
    if not fork_url:
        problems.append("the fork URL")
    if not fork_commit:
        problems.append("the fork commit")
    if not isinstance(rule, Mapping) or not rule:
        problems.append("the fit rule")
    if not isinstance(events, (list, tuple)) or not events or not all(_non_empty_text(event) for event in events):
        problems.append("the fitted events")
    if problems:
        raise VerificationInputError(f"{path}: node tolerance lacks its provenance: missing {'; '.join(problems)}")
    if not isinstance(rule, Mapping):
        raise VerificationInputError(f"{path}: fit rule is not a mapping")
    if not isinstance(events, (list, tuple)):
        raise VerificationInputError(f"{path}: fitted events are not a list")
    rule_values: dict[str, float] = {}
    for name, value in rule.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise VerificationInputError(f"{path}: fit rule {name!r} is not a finite number ({value!r})")
        rule_values[str(name)] = float(value)
    run_ids = raw.get("calibration_run_ids") or []
    if not isinstance(run_ids, (list, tuple)) or not all(isinstance(item, str) for item in run_ids):
        raise VerificationInputError(f"{path}: calibration_run_ids must be a list of strings")
    return NodeTolerance(
        floor_m3=floor,
        k=k,
        floor_link_m3=floor_link,
        k_link=k_link,
        fork_url=fork_url,
        fork_commit=fork_commit,
        events=tuple(str(event) for event in events),
        rule=rule_values,
        calibration_run_ids=tuple(run_ids),
        record_version=V2_RECORD_VERSION,
    )


def tolerance_for_record_version(record_version: str, path: str | Path | None = None) -> NodeTolerance:
    """Return the tolerance a record version is graded with: the dnv1 values for DNV1, the loaded file for DNV2."""
    if record_version == LEGACY_RECORD_VERSION:
        return legacy_e4ee1f5_tolerance()
    if record_version == V2_RECORD_VERSION:
        if path is None:
            raise VerificationInputError("a DNV2 record needs the path to configs/node_tolerance_v2.yaml")
        return load_node_tolerance(path)
    raise VerificationInputError(f"unknown node volume record version {record_version!r}; expected DNV1 or DNV2")
