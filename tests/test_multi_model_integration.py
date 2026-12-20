"""
Tests for multi-model integration (TRITON-only, SWMM-only, and TRITON-SWMM).

These tests verify that the toolkit can handle:
1. TRITON-only simulations (no SWMM coupling)
2. SWMM-only simulations (standalone EPA SWMM)
3. All three models enabled concurrently
4. Model-specific compilation, execution, and output paths
"""

import pytest

import tests.utils_for_testing as tut
from hhemt.scenario import TRITONSWMM_scenario
from tests.fixtures.test_case_catalog import Local_TestCases

pytestmark = [
    pytest.mark.slow,
    pytest.mark.usefixtures("tritonswmm_cpu_compiled"),
    pytest.mark.skipif(
        tut.compile_toolchain_unavailable(),
        reason=(
            "TRITON-SWMM CPU compile toolchain (cmake + mpic++) not on PATH. "
            "The surviving tests call prepare_scenario(), whose CPU gate at "
            "scenario.py:1274-1279 requires a successful compile; run them "
            "under the hhemt conda env. NOTE: this reason names only the "
            "toolchain gate. The tritonswmm_cpu_compiled fixture this module "
            "also requests can skip for a SECOND reason, "
            "swmm_stack_version_mismatch() (utils_for_testing.py:87), and the "
            "first truthy skipif supplies the junit message — so a "
            "pyswmm-version skip of this module reports a toolchain reason."
        ),
    ),
]
# ESCALATION-SHADOWING, LATENT NOT LIVE: tritonswmm_cpu_compiled escalates to
# pytest.fail under HHEMT_REQUIRE_COMPILE_TIER=1 rather than skipping, and a
# collection-time module skipif pre-empts fixture setup entirely, bypassing that
# anti-masking gate. Measured 2026-09-06: compile-tests.yml's explicit allowlist
# does NOT include this module, so nothing is masked today. It becomes live the
# moment this file is added to that allowlist — read this comment before doing so.


class TestSWMMOnlyIntegration:
    """Tests for SWMM-only (standalone EPA SWMM) workflows."""

    @pytest.fixture
    def swmm_only_case(self):
        """Retrieve SWMM-only test case."""
        return Local_TestCases.retrieve_synth_swmm_only_test_case(start_from_scratch=True)

    def test_swmm_only_paths_created(self, swmm_only_case):
        """Test that SWMM-only creates correct paths.

        Simulation-bearing because: its fixture builds a real SWMM-only system whose scenario paths it reads.
        """
        system = swmm_only_case.system
        analysis = system.analysis

        # Create a scenario
        scenario = TRITONSWMM_scenario(event_iloc=0, analysis=analysis)

        # Verify SWMM paths are set
        assert scenario.scen_paths.swmm_full_inp is not None

        # Verify TRITON paths are None
        assert scenario.scen_paths.triton_cfg is None
        assert scenario.scen_paths.out_triton is None
        assert scenario.scen_paths.sim_triton_executable is None

        # Verify model-specific log paths are set
        # log_run_triton / log_run_tritonswmm / log_run_swmm retired: they declared paths
        # nothing writes (see paths.py::ScenarioPaths). Asserting a dead field is not None
        # is what made the convention look real. The live per-sim log path is asserted by
        # tests/test_coupled_resume_validity.py::test_model_logfile_method_delegates_to_free_function.
