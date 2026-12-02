"""USGS 3DEP one-meter DEM tiles in each publisher tile's native projection.

TNM discovery is paginated before project selection, so a later page cannot hide
an overlapping LiDAR project. No tile is downloaded before project ambiguity is
resolved. Native files are returned unchanged; the parent reads their EPSGs.
Data vintage varies by LiDAR project and is unknown at registry-import time.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlencode, urlsplit

from hhemt.retrieval.base import BBox, SourceDescriptor, select_project_records
from hhemt.retrieval.descriptors import download, read_json
from hhemt.retrieval.registry import register

PRODUCTS_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
TERMS_URL = (
    "https://thor-f5.er.usgs.gov/ngtoc/metadata/waf/elevation/1_meter/geotiff/"
    "VA_HamptonRoads_B23/USGS_1M_18_x38y408_VA_HamptonRoads_B23.xml"
)


def _discover(bbox: BBox) -> list[dict[str, Any]]:
    records = []
    offset = 0
    while True:
        query = urlencode(
            {
                "datasets": "Digital Elevation Model (DEM) 1 meter",
                "bbox": ",".join(map(str, bbox)),
                "outputFormat": "JSON",
                "max": 100,
                "offset": offset,
            }
        )
        response = read_json(f"{PRODUCTS_URL}?{query}")
        items = response["items"]
        for item in items:
            parts = unquote(urlsplit(item["downloadURL"]).path).split("/")
            if "Projects" not in parts or parts.index("Projects") + 1 >= len(parts):
                raise ValueError(f"3DEP tile URL does not identify a LiDAR project: {item['downloadURL']}")
            records.append({**item, "project": parts[parts.index("Projects") + 1]})
        offset += len(items)
        if offset >= response["total"]:
            return records
        if not items:
            raise ValueError("3DEP catalog stopped before all overlapping tiles were returned")


def fetch(bbox_4326: BBox, dest_dir: Path, options: Mapping[str, Any]) -> list[Path]:
    """Select a single project, then download its native GeoTIFF tiles."""
    records = options["tile_records"] if "tile_records" in options else _discover(bbox_4326)
    selected = select_project_records(records, options)
    if not selected:
        raise ValueError("3DEP has no one-meter tiles for the requested box")
    files = []
    urls = set()
    for record in selected:
        url = record["downloadURL"]
        if url in urls:
            continue
        urls.add(url)
        name = Path(unquote(urlsplit(url).path)).name
        files.append(download(url, dest_dir / name))
    return files


DESCRIPTOR = SourceDescriptor(
    key="us_3dep_1m",
    label="USGS 3DEP one-meter DEM",
    layer="elevation",
    coverage="POLYGON ((-180 18, -66 18, -66 72, -180 72, -180 18))",
    horizontal_epsg="per_file",
    vertical_epsg=5703,
    native_cell_size=1,
    data_year="unknown",
    license_statements=(
        {
            "text": (
                "None. Any downloading and use of these data signifies a user's agreement to comprehension and "
                "compliance of the USGS Standard Disclaimer. Insure all portions of metadata are read and clearly "
                "understood before using these data in order to protect both user and USGS interests."
            ),
            "url": TERMS_URL,
            "read_date": "2026-12-01",
        },
    ),
    license_applied="USGS Standard Disclaimer",
    license_reason=None,
    fetch=fetch,
)
register(DESCRIPTOR)
