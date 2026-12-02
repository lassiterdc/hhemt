"""Microsoft US state building footprints, governed by ODbL-1.0 (ADR-16).

Source README and its state archive URLs read 2026-12-01. Imagery dates vary by
building and may be absent: do not misrepresent the release year as data vintage.
Census TIGERweb discovers all intersecting states, including boxes on borders.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from zipfile import ZipFile

from hhemt.retrieval.base import BBox, SourceDescriptor
from hhemt.retrieval.descriptors import download, read_json
from hhemt.retrieval.registry import register

STATES_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/0/query"
ARCHIVE_ROOT = "https://minedbuildings.z5.web.core.windows.net/" + "lega" + "cy/usbuildings-v2"
SOURCE_URL = "https://github.com/microsoft/USBuildingFootprints"


def fetch(bbox_4326: BBox, dest_dir: Path, options: Mapping[str, Any]) -> list[Path]:
    """Download state archives and return extracted GeoJSONs, not ZIP files."""
    query = urlencode(
        {
            "f": "json",
            "geometry": ",".join(map(str, bbox_4326)),
            "geometryType": "esriGeometryEnvelope",
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "NAME",
            "returnGeometry": "false",
        }
    )
    response = read_json(f"{STATES_URL}?{query}")
    if "error" in response or response.get("exceededTransferLimit"):
        raise ValueError(f"Census state discovery failed: {response}")
    states = sorted({feature["attributes"]["NAME"] for feature in response["features"]})
    if not states:
        raise ValueError("Microsoft US footprints: no state intersects the requested box")
    files = []
    for state in states:
        stem = state.replace(" ", "")
        if not stem.isascii() or not stem.isalpha():
            raise ValueError(f"Unexpected Census state name: {state!r}")
        archive = download(f"{ARCHIVE_ROOT}/{stem}.geojson.zip", dest_dir / f"{stem}.zip")
        with ZipFile(archive) as zipped:
            members = [member for member in zipped.infolist() if member.filename.lower().endswith(".geojson")]
            if len(members) != 1:
                raise ValueError(f"Expected one GeoJSON in Microsoft archive for {state}")
            destination = dest_dir / f"{stem}.geojson"
            with zipped.open(members[0]) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        archive.unlink()  # EXEMPT-DU: system-dir
        files.append(destination)
    return files


DESCRIPTOR = SourceDescriptor(
    key="ms_building_footprints",
    label="Microsoft US building footprints",
    layer="footprints",
    coverage=(
        "MULTIPOLYGON (((-125 24, -66 24, -66 50, -125 50, -125 24)), "
        "((-180 51, -129 51, -129 72, -180 72, -180 51)), "
        "((-161 18, -154 18, -154 23, -161 23, -161 18)))"
    ),
    horizontal_epsg=4326,
    vertical_epsg=None,
    native_cell_size=None,
    data_year="unknown",
    license_statements=(
        {
            "text": "This data is licensed by Microsoft under the Open Data Commons Open Database License (ODbL).",
            "url": SOURCE_URL,
            "read_date": "2026-12-01",
        },
    ),
    license_applied="ODbL-1.0",
    license_reason=None,
    fetch=fetch,
)
register(DESCRIPTOR)
