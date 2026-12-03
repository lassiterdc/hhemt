"""A runoff source that is not SWMM hydrology, installed through the one interface (TO-17).

The stage's seam is ``hhemt.runoff.runoff_sources_for``: the scenario asks it for its sources and
drives each one it returns through :class:`~hhemt.runoff.RunoffSource`. Installing this module's
``DoubleRunoffSource`` replaces that one function, so no adapter and no orchestration-core
module is edited to accept it -- which is exactly what TO-17 requires and what
``tests/test_runoff_source.py`` exercises.

The double writes real files at the NEUTRAL ``ScenarioPaths`` fields every adapter reads
(``hyg_timeseries`` and ``hyg_locs``), so a scenario driven by it produces the same hand-off a
SWMM hydrology run would, and nothing downstream can tell which source wrote them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hhemt.scenario import TRITONSWMM_scenario

#: The hydrograph text the double writes, one source row: the neutral fields' shape, not a
#: solver's. A reader that parses the file sees a header line and one source.
HYDROGRAPH_TEXT = "source_start_depth_flow\n0.0 0.0 1.0\n"
#: The location list the double writes: one named source, which is what ``hyg_locs`` carries.
LOCATIONS_TEXT = "double_source_1\n"


class DoubleRunoffSource:
    """A runoff source with no solver: it records its calls and writes the neutral files."""

    def __init__(self, scenario: TRITONSWMM_scenario) -> None:
        self._scenario = scenario
        self.calls: list[str] = []

    def write_model(self) -> None:
        self.calls.append("write_model")
        destination = Path(self._scenario.scen_paths.swmm_hydro_inp)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("[OPTIONS]\nFLOW_UNITS CMS\n")

    def run(self, *, rerun_if_exists: bool) -> None:
        self.calls.append(f"run(rerun_if_exists={rerun_if_exists})")

    def write_hydrographs(self) -> None:
        self.calls.append("write_hydrographs")
        hyg_locs = Path(self._scenario.scen_paths.hyg_locs)
        hyg_locs.parent.mkdir(parents=True, exist_ok=True)
        hyg_locs.write_text(LOCATIONS_TEXT)
        Path(self._scenario.scen_paths.hyg_timeseries).write_text(HYDROGRAPH_TEXT)


def install(monkeypatch) -> type[DoubleRunoffSource]:
    """Install the double as the one runoff source, and return its class for inspection."""
    import hhemt.runoff as runoff

    monkeypatch.setattr(runoff, "runoff_sources_for", lambda scenario: (DoubleRunoffSource(scenario),))
    return DoubleRunoffSource
