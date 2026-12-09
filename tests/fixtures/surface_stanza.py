"""The explicit ``surface_preparation`` stanza a one-source test system carries.

Every test config that used to name ``DEM_fullres`` names one source instead. The stanza reproduces what
the retired code did: the source is aggregated onto the target grid, a target cell beyond the source's
bounds keeps the legacy masked average and takes the fill value after aggregation, and no cell is burned
outside the watershed.
"""

from __future__ import annotations


def surface_stanza(
    dem,
    *,
    horizontal_epsg: int = 3857,
    vertical_epsg: int = 5703,
    outside: str = "fill_after_aggregation",
    roughness_unsupported: dict | None = None,
) -> dict:
    """One-source stanza over ``dem`` whose cells outside the source take the legacy fill, or refuse.

    ``roughness_unsupported`` is written only when given: a system that configures a land cover raster must state it.
    """
    outside_sources = {"method": "refuse"} if outside == "refuse" else {"method": outside, "value": -9999}
    stanza = {
        "sources": [
            {
                "name": "dem",
                "path": str(dem),
                "horizontal_epsg": horizontal_epsg,
                "vertical_epsg": vertical_epsg,
                # The synthetic DEM carries one fixed calendar year, so no mixed-year acknowledgement is owed.
                "data_year": "2019/2019",
            }
        ],
        "missing_values": {
            "inside_source": {"method": "refuse"},
            "between_sources": {"method": "refuse"},
            "outside_sources": outside_sources,
        },
        "outside_watershed": {"treatment": "open"},
    }
    if roughness_unsupported is not None:
        stanza["roughness_unsupported"] = roughness_unsupported
    return stanza


def stand_in_surface(dem):
    """The stanza a ``SimpleNamespace`` system stand-in carries: one local source, no footprints, no wall."""
    from pathlib import Path
    from types import SimpleNamespace

    return SimpleNamespace(
        sources=[SimpleNamespace(path=Path(dem), name="dem")],
        footprints=None,
        outside_watershed=SimpleNamespace(treatment="open", wall_elevation=None),
    )
