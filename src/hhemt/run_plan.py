"""The run plan: the ONE enumeration of the (scenario, adapter key) pairs an analysis runs.

ADR-4 runs every listed adapter over every scenario of the analysis's weather-events table.
Before this module the cross product was recomputed at each reader -- the Snakefile
generator, the queued-token writer, the resume and completion checks and consolidation --
so a change to what a run is had to be made in four places, and a reader that disagreed
planned a run no rule produced or a flag no run wrote. :func:`run_plan` returns the ordered
pairs once, and every reader derives what it needs from that value.

The order is the toolkit's ONE order: adapters in registration order (ADR-4, through
``config.analysis.ordered_adapter_keys``), scenarios in the weather-events table's order,
adapter-major -- exactly the order the two inlined copies produced, so the emitted
Snakefile and the queued-token set keep their bytes.

A removed scenario (its record is ``pending`` or ``done``) is not planned: it has been run,
processed and cleared, so it has no per-event chain (D24 (g)). ``all_scenario_ids`` keeps
every event, because the per-event report pages read the records and the tree, not a run.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hhemt.adapters import registry
from hhemt.config.analysis import ordered_adapter_keys
from hhemt.exceptions import ConfigurationError

if TYPE_CHECKING:
    from hhemt.analysis import TRITONSWMM_analysis


@dataclass(frozen=True, slots=True)
class RunPlanEntry:
    """One planned run: a scenario identifier and the adapter key that runs it."""

    scenario_id: str
    adapter_key: str

    @property
    def token(self) -> str:
        """The run's Snakemake rule token, ``run_{key}_evt-{scenario_id}``."""
        return registry.persisted_name("run_token", self.adapter_key, event_id=self.scenario_id)

    @property
    def rule(self) -> str:
        """The run's Snakemake rule name, ``run_{key}``."""
        return registry.persisted_name("run_rule", self.adapter_key)

    @property
    def sim_flag(self) -> str:
        """The run's completion flag, ``_status/c_run_{key}_evt-{scenario_id}_complete.flag``."""
        return registry.persisted_name("sim_flag", self.adapter_key, event_id=self.scenario_id)

    @property
    def process_flag(self) -> str:
        """The run's processing flag, ``_status/d_process_{key}_evt-{scenario_id}_complete.flag``."""
        return registry.persisted_name("process_flag", self.adapter_key, event_id=self.scenario_id)


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Every pair one analysis runs, with the two lists the pairs are the product of."""

    adapter_keys: tuple[str, ...]
    scenario_ids: tuple[str, ...]
    all_scenario_ids: tuple[str, ...]
    entries: tuple[RunPlanEntry, ...]
    held_scenario_ids: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[RunPlanEntry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def tokens(self) -> tuple[str, ...]:
        """Every planned run's rule token, in plan order."""
        return tuple(entry.token for entry in self.entries)

    def keys_for(self, scenario_id: str) -> tuple[str, ...]:
        """The adapter keys planned for ``scenario_id``, in plan order.

        Empty when the scenario is not planned at all, which is how a removed scenario reads.
        """
        return tuple(entry.adapter_key for entry in self.entries if entry.scenario_id == scenario_id)

    def entries_for(self, scenario_id: str) -> tuple[RunPlanEntry, ...]:
        """The planned runs of ``scenario_id``, in plan order."""
        return tuple(entry for entry in self.entries if entry.scenario_id == scenario_id)

    def all_sim_flags(self) -> Iterator[str]:
        """Yield completion flags for every event, including removed scenarios.

        The reprocess raw-clearing guard preserves the base requirement that every listed
        adapter has completed every event. Removed events are absent from ``entries`` but
        remain part of that attestation. Flag names still have one owner: RunPlanEntry.
        """
        for scenario_id in self.all_scenario_ids:
            for adapter_key in self.adapter_keys:
                yield RunPlanEntry(scenario_id, adapter_key).sim_flag


def run_plan(analysis: TRITONSWMM_analysis) -> RunPlan:
    """The ordered (scenario identifier, adapter key) pairs ``analysis`` runs (ADR-4, DR-12).

    Parameters
    ----------
    analysis : TRITONSWMM_analysis
        The analysis whose weather-events table, scenario records and adapter list decide the
        plan. A member analysis of a sensitivity primary plans its own members' scenarios.

    Returns
    -------
    RunPlan
        The adapter keys in registration order, the planned scenario identifiers, every event
        identifier (planned or removed), and the adapter-major cross product of the two.

    Raises
    ------
    ConfigurationError
        When the analysis lists an adapter key the registry does not know. Preflight reports
        the same refusal as a validation error first, so a reader is only reached with a
        clean list; this raise keeps a non-preflight caller (a runner, a test) honest.
    """
    from hhemt.scenario import compute_event_id_slug
    from hhemt.scenario_records import event_ids_for_plan

    cfg_analysis = analysis.cfg_analysis
    adapter_keys = tuple(ordered_adapter_keys(cfg_analysis))
    unknown = [key for key in adapter_keys if not registry.is_registered(key)]
    if unknown:
        registered = ", ".join(registry.keys()) or "none"
        raise ConfigurationError(
            field="analysis.adapter_keys",
            message=(
                f"adapter_keys lists {', '.join(repr(key) for key in unknown)}, which names no registered "
                f"adapter. The registered keys are: {registered}."
            ),
            fix_hint="List only registered adapter keys, or import the module that registers the key",
        )

    # A sensitivity member runs only its class heads. Runner subprocesses resolve the
    # same persisted table, rather than rebuilding the matrix from their one member.
    from hhemt.sensitivity_classes import member_class_table

    member_table = member_class_table(analysis)
    if member_table is not None:
        table, member_id = member_table
        adapter_keys = tuple(key for key in adapter_keys if key in table.head_keys(member_id))

    n_scenarios = len(analysis.df_sims)
    all_scenario_ids = tuple(
        compute_event_id_slug(analysis._retrieve_weather_indexer_using_integer_index(i)) for i in range(n_scenarios)
    )
    analysis_dir = Path(analysis.analysis_paths.analysis_dir)
    planned_scenario_ids = tuple(event_ids_for_plan(analysis_dir, list(all_scenario_ids)))
    held_scenario_ids: tuple[str, ...] = ()
    if getattr(cfg_analysis, "hecras_solve_requires_launch_manifest", False) is True:
        released = set(launch_release_scenario_ids(analysis_dir))
        held_scenario_ids = tuple(s for s in planned_scenario_ids if s not in released)
        scenario_ids = tuple(s for s in planned_scenario_ids if s in released)
    else:
        scenario_ids = planned_scenario_ids
    entries = tuple(
        RunPlanEntry(scenario_id=scenario_id, adapter_key=adapter_key)
        for adapter_key in adapter_keys
        for scenario_id in scenario_ids
    )
    return RunPlan(
        adapter_keys=adapter_keys,
        scenario_ids=scenario_ids,
        all_scenario_ids=all_scenario_ids,
        entries=entries,
        held_scenario_ids=held_scenario_ids,
    )


#: The analysis-level release record a launch writes: the release id, the sha256 of the release record
#: and the ``released_scenario_ids`` the release approves for a solve. Every launch manifest lists it,
#: so a later release that holds a storm invalidates the earlier manifest's file hash.
LAUNCH_RELEASE_NAME = "launch_release.json"


def launch_release_path(analysis_dir: Path) -> Path:
    """The analysis-level release record path under ``analysis_dir``."""
    return Path(analysis_dir) / LAUNCH_RELEASE_NAME


def launch_release_scenario_ids(analysis_dir: Path) -> tuple[str, ...]:
    """The scenario ids ``launch_release.json`` names as released; refuse an absent or malformed file.

    Raises
    ------
    ConfigurationError
        When ``launch_release.json`` is absent, is not a JSON object, or carries no list of
        scenario-id strings under ``released_scenario_ids``.
    """
    import json

    path = launch_release_path(analysis_dir)
    if not path.is_file():
        raise ConfigurationError(
            field="analysis.hecras_solve_requires_launch_manifest",
            message=(
                f"hecras_solve_requires_launch_manifest is true but the analysis-level launch release record "
                f"{path} is absent; no scenario is planned for a solve"
            ),
            fix_hint="Run the launch step that writes launch_release.json, or set the flag false",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(
            field="analysis.hecras_solve_requires_launch_manifest",
            message=f"the launch release record {path} is unreadable: {exc}",
            fix_hint="Rewrite launch_release.json with the launch step",
        ) from exc
    released = payload.get("released_scenario_ids") if isinstance(payload, dict) else None
    if not isinstance(released, list) or not all(isinstance(item, str) for item in released):
        raise ConfigurationError(
            field="analysis.hecras_solve_requires_launch_manifest",
            message=(f"the launch release record {path} carries no released_scenario_ids list of scenario ids"),
            fix_hint="Rewrite launch_release.json with the launch step",
        )
    return tuple(released)


#: The file, under the analysis's ``_status`` directory, that records the adapter list the
#: previous run of this analysis launched with. Its presence is what makes a list change
#: between two runs detectable; it carries no timestamp, so a repeated launch writes the same
#: bytes and moves no mtime.
ADAPTER_LIST_RECORD_NAME = "_adapter_list.json"


def adapter_list_record_path(analysis_dir: Path) -> Path:
    """The path of the previous run's adapter list record under ``analysis_dir``."""
    return Path(analysis_dir) / "_status" / ADAPTER_LIST_RECORD_NAME


def previous_adapter_keys(analysis_dir: Path) -> list[str] | None:
    """The adapter list the previous run recorded, or ``None`` when no run recorded one."""
    import json

    path = adapter_list_record_path(analysis_dir)
    try:
        payload = json.loads(path.read_text())
    except (FileNotFoundError, ValueError, OSError):
        return None
    keys = payload.get("adapter_keys") if isinstance(payload, dict) else None
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        return None
    return keys


def record_adapter_keys(analysis_dir: Path, adapter_keys: Sequence[str]) -> None:
    """Record ``adapter_keys`` as the list this analysis launched with (compare-and-write)."""
    import json

    path = adapter_list_record_path(analysis_dir)
    payload = json.dumps({"adapter_keys": list(adapter_keys)}, sort_keys=True)
    try:
        if path.read_text() == payload:
            return
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)


def adapter_list_change(analysis_dir: Path, adapter_keys: Sequence[str]) -> str | None:
    """The sentence reporting a changed adapter list since the previous run, or ``None``.

    ``None`` means there is nothing to report: no previous run recorded a list, or the list is
    unchanged. Recording is a separate, explicit step (``record_adapter_keys``) so a caller
    that only reads the change never writes the analysis tree.
    """
    previous = previous_adapter_keys(analysis_dir)
    current = list(adapter_keys)
    if previous is None or previous == current:
        return None
    return (
        "[hhemt] adapter list changed since this analysis last ran: "
        f"previous {previous}, now {current}. "
        "Runs already completed under a key that is no longer listed keep their outputs; "
        "a newly listed key runs every scenario."
    )
