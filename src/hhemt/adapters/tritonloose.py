"""The `tritonloose` adapter: TRITON on the prepared surface, fed by a loosely coupled SWMM flooding source.

DR-1 registers it under one key, ``tritonloose``. It runs the TRITON-only binary (``triton_only.exe``) on its own
cfg, ``TRITON_loose.cfg``, whose inflow hydrographs come from the stock EPA SWMM flooding runoff source (DR-3, DR-4)
rather than from the hydrology pair. It is not a coupled adapter: it accepts the 2D surface products only, so
``Descriptor.is_coupled`` reads False.

It SUBCLASSES :class:`hhemt.adapters.triton.TritonAdapter` and overrides ``declare`` (G5 Q2). The launch,
completion, provision, host-executable and consolidate acts are the parent's, parametrized by the parent's
``CFG_FIELD`` / ``EXECUTABLE_FIELD`` class attributes and by ``self.declare().key``; this class copies no act. The
parent's ``build_inputs`` also stages a prebuilt surface, which this adapter does not take (DR-1, T3 row 4), so
``build_inputs`` is overridden.

It shares TRITON's build (DR-8): the same ``compilation_success_attr`` and ``COMPILE_FLAG``.
"""

from __future__ import annotations

import pandas as pd

from hhemt.adapters import _triton_family, base, registry
from hhemt.adapters.license import SWMM_LICENSE, TRITON_LICENSE, LicenseDeclaration
from hhemt.adapters.triton import TritonAdapter

KEY = "tritonloose"
LABEL = "TRITON (loose)"
#: The outputs this adapter consolidates, in the per-scenario reader's ``which`` vocabulary.
WHICH = "TRITON"
#: The loose model runs the TRITON-only binary, so it shares triton's build and its flag (DR-8).
COMPILE_FLAG = "--compile-triton-only"
#: The runoff source this adapter's hydrographs come from (DR-3), read by ``runoff`` through ``getattr``.
RUNOFF_SOURCE = "flooding"


class TritonLooseAdapter(TritonAdapter):
    """The seam's adapter for TRITON driven by a loosely coupled SWMM flooding source."""

    CFG_FIELD = "tritonloose_cfg"
    EXECUTABLE_FIELD = "sim_tritonloose_executable"

    def declare(self) -> base.Descriptor:
        """DR-1's values for ``tritonloose``.

        A fresh ``Descriptor`` that states the license, masked-cell, footprint and prebuilt fields itself, so no
        value is inherited from ``triton`` by copy.
        """
        return base.Descriptor(
            key=KEY,
            label=LABEL,
            # It invokes TRITON and, through pyswmm in its flooding runoff source, stock EPA SWMM.
            license_declaration=LicenseDeclaration((TRITON_LICENSE, SWMM_LICENSE)),
            # TRITON does not honour a nodata cell (dem_utils.h:153, triton-custom 5557064).
            realizes_masked_cells=False,
            footprint_treatments=_triton_family.FOOTPRINT_TREATMENTS,
            # It takes no prebuilt model directory: stage_prebuilt_surface rewrites the literal triton_cfg.
            prebuilt_contents=frozenset(),
            # The loose adapter reads the initial water depth through the same h_infile cfg key (DR-5).
            reads_initial_water_surface=True,
            launch_capabilities=base.LaunchCapabilities(
                frozenset(
                    {
                        base.ParallelForm.SERIAL,
                        base.ParallelForm.OPENMP,
                        base.ParallelForm.MPI,
                        base.ParallelForm.GPU,
                    }
                )
            ),
            # Surface products only, so the descriptor is not coupled.
            accepted_scenario_inputs=frozenset({base.ScenarioInput.SURFACE_PRODUCTS}),
            translated_swmm_sections={},
            consolidated_groups={"peak_flood_depth": "/triton_loose/surface/summary"},
            tree_family="triton_loose",
            output_dir="out_tritonloose",
            hotstart_cfg_dir="cfg",
            in_sif_executable="triton_only.exe",
            writes_checkpoints=True,
            compile_refusal="TRITON-only has not been compiled",
            performance_summary_path="output_tritonloose_performance_summary",
            performance_summary_reader="TRITON_loose_performance_summary",
            performance_summary_mode="triton_loose_performance",
            compilation_success_attr="compilation_triton_only_successful",
            compilation_label="TRITON-only",
            gpu_compile_path_attr="TRITON_build_dir_gpu",
            software_source="triton",
            resource_reader=_triton_family.resource_evidence,
            defect_triggers=frozenset({"resumed_any", "always"}),
            resume_schedule_evidence="count",
        )

    def build_inputs(self, scenario) -> None:
        """Write ``TRITON_loose.cfg`` for ``scenario`` through the DR-6 cfg writer, and nothing else.

        The source count is the row count of the loose locations file and carries no hydrology-toggle gate,
        because the flooding source is not gated by that toggle (DR-3); a dry event's file holds the header
        only, so the count reads 0 there.
        """
        scen_paths = scenario.scen_paths
        scenario._write_surface_triton_cfg(
            KEY,
            cfg_attr="tritonloose_cfg",
            hyg_timeseries_attr="hyg_loose_timeseries",
            hyg_locs_attr="hyg_loose_locs",
            case_suffix="_triton_loose",
            n_sources=len(pd.read_csv(scen_paths.hyg_loose_locs)),
        )


def scenario_paths(
    *, sim_folder, processed_output_folder, out_type: str, system, enabled: bool
) -> registry.AdapterScenarioPaths:
    """DR-5's per-scenario paths for ``tritonloose``, gated like ``triton``'s: every field is ``None`` when off."""
    names = (
        "out_tritonloose",
        "tritonloose_cfg",
        "sim_tritonloose_executable",
        "output_tritonloose_timeseries",
        "output_tritonloose_summary",
        "output_tritonloose_performance_timeseries",
        "output_tritonloose_performance_summary",
        "swmm_loose_inp",
        "swmm_loose_rpt_file",
        "swmm_loose_out_file",
        "hyg_loose_timeseries",
        "hyg_loose_locs",
    )
    if not enabled:
        return registry.AdapterScenarioPaths(fields=dict.fromkeys(names))
    out_tritonloose = sim_folder / "out_tritonloose"
    return registry.AdapterScenarioPaths(
        fields={
            "out_tritonloose": out_tritonloose,
            "tritonloose_cfg": sim_folder / "TRITON_loose.cfg",
            "sim_tritonloose_executable": sim_folder / "build_tritonloose" / "triton.exe",
            "output_tritonloose_timeseries": processed_output_folder / f"TRITON_loose_tseries.{out_type}",
            "output_tritonloose_summary": processed_output_folder / f"TRITON_loose_summary.{out_type}",
            "output_tritonloose_performance_timeseries": processed_output_folder
            / f"TRITON_loose_perf_tseries.{out_type}",
            "output_tritonloose_performance_summary": processed_output_folder / f"TRITON_loose_perf_summary.{out_type}",
            "swmm_loose_inp": sim_folder / "swmm_loose" / "loose.inp",
            "swmm_loose_rpt_file": sim_folder / "swmm_loose" / "loose.rpt",
            "swmm_loose_out_file": sim_folder / "swmm_loose" / "loose.out",
            "hyg_loose_timeseries": sim_folder / "strmflow_loose" / "tseries.hyg",
            "hyg_loose_locs": sim_folder / "strmflow_loose" / "loc.txt",
        },
        directories=(out_tritonloose,),
    )


registry.register(TritonLooseAdapter())

#: What this adapter reads and writes in a scenario, declared here beside the key (DR-3). The export methods are
#: thin methods over the TRITON-only bodies (DR-6).
_triton_family.register(
    _triton_family.TritonFamily(
        key=KEY,
        raw_out_dir_attr="out_tritonloose",
        series_attr="output_tritonloose_timeseries",
        summary_attr="output_tritonloose_summary",
        summary_path_name="output_tritonloose_summary",
        performance_attr="output_tritonloose_performance_timeseries",
        mode="triton_loose",
        export_method="_export_TRITON_loose_outputs",
        performance_method="_export_TRITON_loose_performance_tseries",
        performance_summary_method="_export_TRITON_loose_performance_summary",
        summary_note="TRITON (loose)",
        series_attrs=("output_tritonloose_timeseries", "output_tritonloose_performance_timeseries"),
        performance_summary_attr="output_tritonloose_performance_summary",
        summary_stems=("TRITON_loose_summary", "TRITON_loose_perf_summary"),
    )
)
