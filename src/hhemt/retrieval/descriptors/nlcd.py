"""NLCD 2021 CONUS land-cover classes from the MRLC WCS.

The server coverage is EPSG:3857 at 30 m, not the original national Albers
product. Request its native grid and nearest-neighbor interpolation so land-cover
class integers are not interpolated. Metadata/terms read 2026-12-01:
https://www.mrlc.gov/geoserver/mrlc_display/wcs (DescribeCoverage).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from hhemt.retrieval.base import BBox, SourceDescriptor
from hhemt.retrieval.descriptors import download
from hhemt.retrieval.registry import register

WCS_URL = "https://www.mrlc.gov/geoserver/mrlc_display/wcs"
COVERAGE = "mrlc_display:NLCD_2021_Land_Cover_L48"
METADATA_URL = "https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/metadata/nlcd_2021_land_cover_l48_20230630.xml"


def fetch(bbox_4326: BBox, dest_dir: Path, options: Mapping[str, Any]) -> list[Path]:
    """Download the requested box as categorical GeoTIFF on the server grid."""
    from pyproj import Transformer

    bounds = Transformer.from_crs(4326, 3857, always_xy=True).transform_bounds(*bbox_4326)
    query = urlencode(
        {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": COVERAGE,
            "crs": "EPSG:3857",
            "response_crs": "EPSG:3857",
            "bbox": ",".join(map(str, bounds)),
            "resx": 30,
            "resy": 30,
            "format": "GeoTIFF",
        }
    )

    path = download(f"{WCS_URL}?{query}", dest_dir / "nlcd_2021.tif")
    with path.open("rb") as raster:
        if raster.read(4) not in (b"II\x2a\x00", b"MM\x00\x2a", b"II\x2b\x00", b"MM\x00\x2b"):
            raise ValueError("MRLC returned a non-TIFF response (possibly a WCS service exception)")
    return [path]


DESCRIPTOR = SourceDescriptor(
    key="nlcd",
    label="NLCD 2021 CONUS land cover (MRLC server grid)",
    layer="land_cover",
    horizontal_epsg=3857,
    vertical_epsg=None,
    coverage=(
        "POLYGON ((-130.2328 21.7423, -63.6722 21.7423, -63.6722 52.8510, -130.2328 52.8510, -130.2328 21.7423))"
    ),
    native_cell_size=30,
    data_year="2021/2021",
    license_statements=(
        {
            "url": METADATA_URL,
            "read_date": "2026-12-01",
            "text": (
                "The goal of this project is to provide the Nation with complete, current, and consistent "
                "public domain information on its land use and land cover."
            ),
        },
    ),
    license_applied="Public domain",
    license_reason=None,
    fetch=fetch,
)
register(DESCRIPTOR)
