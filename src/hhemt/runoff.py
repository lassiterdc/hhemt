"""The one runoff-input interface, and today's SWMM hydrology role behind it (DR-6).

Every adapter reads its runoff hydrographs at the NEUTRAL ``ScenarioPaths`` fields
(``hyg_timeseries`` and ``hyg_locs``), so the stage that produces them belongs to the toolkit
and not to a solver: one interface, one implementation today, and a different runoff source
drives a 2D run through this seam with no adapter and no orchestration-core module edited to
accept it (TO-17).

Two entry points, and they are two only because the base's preparation wrote the external
boundary conditions between them: ``prepare_runoff`` writes the runoff model and runs it, and
``write_runoff_hydrographs`` writes the hydrographs the TRITON cfgs read, at the one call site
the gate that used to hold it sat. The SOURCE is one interface across both, so a substitute
supplies all three steps and inherits the order.

The stage's own gate is ``system_config.toggle_use_swmm_for_hydrology``, read in
:func:`runoff_source_for` rather than at each call site: with the switch off there is no
runoff source at all (``None``), which is the supported configuration the preflight only warns
about, and nothing here writes a hydrograph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from hhemt.scenario import TRITONSWMM_scenario


@runtime_checkable
class RunoffSource(Protocol):
    """A runoff source: write its model, run it, and write the hydrographs adapters read."""

    def write_model(self) -> None:
        """Write this source's runoff model at the path its scenario declares."""
        ...

    def run(self, *, rerun_if_exists: bool) -> None:
        """Run the model, reusing an existing run's outputs unless ``rerun_if_exists``."""
        ...

    def write_hydrographs(self) -> None:
        """Write the hydrographs at the neutral ``ScenarioPaths`` fields every adapter reads."""
        ...


class SWMMHydrologyRunoff:
    """Today's SWMM hydrology role behind the interface -- DR-6's one implementation.

    It owns no path arithmetic of its own: the model lands at
    ``scenario.scen_paths.swmm_hydro_inp`` and the hydrographs at ``hyg_timeseries`` /
    ``hyg_locs``, because those are the neutral fields the adapters read and the scenario
    declares.
    """

    def __init__(self, scenario: TRITONSWMM_scenario) -> None:
        self._scenario = scenario

    def write_model(self) -> None:
        self._scenario._write_runoff_model()

    def run(self, *, rerun_if_exists: bool) -> None:
        scenario = self._scenario
        scenario._runoff_modeler.run_swmm_hydro_model(rerun_if_exists=rerun_if_exists, verbose=False)
        scenario.log.inp_hydro_model_created_successfully.set(True)

    def write_hydrographs(self) -> None:
        self._scenario._runoff_modeler.write_hydrograph_files()


def runoff_source_for(scenario: TRITONSWMM_scenario) -> RunoffSource | None:
    """The runoff source ``scenario`` runs, or ``None`` when it runs none.

    ``None`` is the ``toggle_use_swmm_for_hydrology=False`` configuration, which preflight
    warns about but admits: with no runoff stage there are no hydrographs, and the hydrograph
    assertion inside the TRITON cfgs fails where it always did. The gate lives here, once,
    instead of at each call site.

    A different source is installed by replacing this function (the TO-17 seam), which is why
    nothing in this module, in an adapter, or in ``scenario.py`` names the implementation.
    """
    if not getattr(scenario._system.cfg_system, "toggle_use_swmm_for_hydrology", True):
        return None
    return SWMMHydrologyRunoff(scenario)


def prepare_runoff(scenario: TRITONSWMM_scenario, *, rerun_if_exists: bool) -> None:
    """Write and run the runoff model, at the base's site ahead of the boundary conditions."""
    source = runoff_source_for(scenario)
    if source is None:
        return
    source.write_model()
    source.run(rerun_if_exists=rerun_if_exists)


def write_runoff_hydrographs(scenario: TRITONSWMM_scenario) -> None:
    """Write the hydrographs the adapters read, at the base's site after the boundary conditions."""
    source = runoff_source_for(scenario)
    if source is None:
        return
    source.write_hydrographs()
