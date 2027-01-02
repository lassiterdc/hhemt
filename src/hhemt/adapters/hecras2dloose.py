"""The `hecras2dloose` adapter: HEC-RAS 2D fed by a loosely coupled stock-SWMM flooding source.

DR-15 registers it under one key, ``hecras2dloose``, built as ``tritonloose`` is built for TRITON: stock EPA SWMM
routes the network with ponding off, each non-outfall node's flooding enters HEC-RAS in the DEM cell that holds the
node, and nothing returns to the network. The flooding runoff source (:class:`hhemt.runoff.SWMMFloodingRunoff`) and
its five paths are the core's, so one loose SWMM run serves ``tritonloose`` and ``hecras2dloose`` when an analysis
lists both.

It SUBCLASSES :class:`hhemt.adapters.hecras2d.Hecras2dAdapter` and overrides what differs: the descriptor and the input
writer, which reads the loose hydrograph pair. The launch chain, the judge, the shared build and the consolidation are
the family's. Everything ``hecras2d`` measured on HEC-RAS 7.0.2 holds here unchanged (``measurement_record.json``): the
descriptor is the parent's, replaced field by field where the loose model differs.

The shared geometry holds one inflow line in every cell that holds a non-outfall node
(:func:`hhemt.adapters._hecras_family.flooding_inflow_nodes`), so it is a build of its own, made by this key's flag.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from hhemt.adapters import _hecras_family as family
from hhemt.adapters import base, registry
from hhemt.adapters.hecras2d import Hecras2dAdapter
from hhemt.adapters.license import SWMM_LICENSE

KEY = "hecras2dloose"
LABEL = "HEC-RAS 2D (loose)"
#: The direct-invocation flag that asks ``setup_workflow`` to PRODUCE this key's shared build (DR-5).
COMPILE_FLAG = "--build-hecras2dloose"


class Hecras2dLooseAdapter(Hecras2dAdapter):
    """The seam's adapter for HEC-RAS 2D driven by a loosely coupled SWMM flooding source."""

    KEY = KEY
    COMPILE_FLAG = COMPILE_FLAG

    def declare(self) -> base.Descriptor:
        """DR-15's values: ``hecras2d``'s descriptor with the flooding source, SWMM's license record, own folder."""
        return dataclasses.replace(
            super().declare(),
            key=KEY,
            label=LABEL,
            # It invokes HEC-RAS and, through pyswmm in its flooding runoff source, stock EPA SWMM.
            license_declaration=family.hecras_license_declaration(SWMM_LICENSE),
            runoff_sources={"swmm_hydrographs": "flooding"},
            # The loose SWMM run holds the storage, so the 2D terrain is the filled one.
            network_holds_storage=True,
            output_dir="out_hecras2dloose",
        )

    def build_inputs(self, scenario) -> None:
        """Write the event's plan, hydrographs and parameters file from the loose hydrograph pair (DR-5, DR-15).

        A dry event's pair holds no source column, so every inflow line carries zeros (DR-7).
        """
        self._write_event_inputs(scenario, hyg_timeseries_attr="hyg_loose_timeseries", hyg_locs_attr="hyg_loose_locs")


def scenario_paths(
    *, sim_folder, processed_output_folder, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """The per-scenario paths of ``hecras2dloose``: one run directory, and no ``ScenarioPaths`` field.

    The flooding source's five paths are the core's (``build_scenario_paths``), spelled once for every listed adapter
    that declares the flooding source, so this adapter claims none.
    """
    if not enabled:
        return registry.AdapterScenarioPaths()
    return registry.AdapterScenarioPaths(directories=(Path(sim_folder) / "out_hecras2dloose",))


registry.register(Hecras2dLooseAdapter())
