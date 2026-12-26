"""Review of the flood head limit in the toolkit: what reads ``domain_balance.csv`` after the reader.

With ``swmm_flood_head_cap`` on, the balance carries ``swmm_spill_return_m3`` and the solver includes it in the
residual. The consolidation vocabulary gate, the M1 ledger and the M4 budget all take the reader's output.
"""

from __future__ import annotations

import pytest

from hhemt.adapters import registry
from hhemt.cf_conventions import known_variable_names
from hhemt.coupling_diagnostics import read_domain_balance
from hhemt.verification.agreement import surface_budget
from hhemt.verification.ledger import domain_ledger

GROUP = "tritonswmm/coupling_diagnostics/domain_balance"
OUTFALL = ("outfall_backflow_m3", "outfall_backflow_deficit_m3")


def _balance(path, *, outfall: bool, **values: float):
    """A one-interval balance read by the real reader; every term not named in ``values`` is zero."""
    columns = [
        "t_end",
        "d_storage_m3",
        "runoff_m3",
        "inflow_m3",
        "extbc_m3",
        "clamp_m3",
        "swmm_exchange_m3",
        *(OUTFALL if outfall else ()),
        "swmm_spill_return_m3",
        "edge_west_m3",
        "edge_east_m3",
        "edge_south_m3",
        "edge_north_m3",
        "residual_m3",
    ]
    row = ",".join(str(values.get(name, 0.0)) for name in columns)
    path.write_text("%" + ", ".join(columns) + "\n" + row + "\n")
    return read_domain_balance(path)


@pytest.mark.parametrize("outfall", [False, True])
def test_consolidation_accepts_every_column_of_a_head_limited_balance(tmp_path, outfall):
    """``_consolidate_coupling_diagnostics`` refuses a variable outside this set and writes nothing."""
    ds = _balance(tmp_path / "domain_balance.csv", outfall=outfall)
    unknown = sorted(set(map(str, ds.data_vars)) - known_variable_names(registry.owner_of_group(GROUP)))
    assert unknown == []


def test_the_ledger_closes_a_balance_whose_storage_holds_returned_water(tmp_path):
    ds = _balance(
        tmp_path / "domain_balance.csv",
        outfall=False,
        d_storage_m3=-7.0,
        swmm_exchange_m3=-10.0,
        swmm_spill_return_m3=3.0,
    )
    ledger = domain_ledger(ds, family="coupled", abs_tol_m3=1e-9, rel_tol=0.0)
    assert ledger.residual_m3 == pytest.approx(0.0)


def test_the_surface_budget_accounts_for_returned_water(tmp_path):
    coupled = _balance(
        tmp_path / "coupled.csv",
        outfall=False,
        d_storage_m3=-7.0,
        swmm_exchange_m3=-10.0,
        swmm_spill_return_m3=3.0,
    )
    triton_only = coupled.drop_vars(["swmm_exchange_m3", "swmm_spill_return_m3"]).assign(
        d_storage_m3=coupled["d_storage_m3"] * 0.0
    )
    budget = surface_budget(coupled, triton_only, abs_tol_m3=1e-9, rel_tol=0.0)
    assert budget.max_abs_interval_residual_m3 == pytest.approx(0.0)
