"""NOAA Coastal Relief Models: explicitly selected publisher products.

Product table and Older Versions table read 2026-12-01 at SOURCE_URL. Their
horizontal labels "WGS84" / "NAD83" map to 4326 / 4269; "EGM 2008" and
"Mean Sea Level" / "Sea Level" map to 3855 and 5714. Dates below quote each
row's Year, not the retrieval date. All 20 page products have a variant.

Download the published NetCDF volume unchanged, not a regridded WCS extraction.
The WCS capabilities supplies its geographic footprint so requesting a different
coast cannot silently return the wrong volume. The parent reads the downloaded
file's native header and refuses missing or conflicting CRS information, even
for an older volume. Large whole-volume downloads are intentional: retrieval
never changes source bytes or converts the publisher's grid.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib import request
from xml.etree import ElementTree

from hhemt.retrieval.base import BBox, SourceDescriptor, SourceVariant, select_variant
from hhemt.retrieval.descriptors import download
from hhemt.retrieval.registry import register

SOURCE_URL = "https://www.ncei.noaa.gov/products/coastal-relief-model"
FILE_ROOT = "https://www.ngdc.noaa.gov/thredds/fileServer/crm/"
# Exact page-product rows: (key, horizontal EPSG, vertical EPSG, Year, catalog file).
PRODUCTS = (
    ("vol1_2023", 4326, 3855, 2023, "cudem/crm_vol1_2023.nc"),
    ("vol2_2023", 4326, 3855, 2023, "cudem/crm_vol2_2023.nc"),
    ("vol3_2023", 4326, 3855, 2023, "cudem/crm_vol3_2023.nc"),
    ("vol4_2023", 4326, 3855, 2023, "cudem/crm_vol4_2023.nc"),
    ("vol5_2023", 4326, 3855, 2023, "cudem/crm_vol5_2023.nc"),
    ("vol6_2003", 4269, 5714, 2003, "crm_vol6.nc"),
    ("vol7_2025", 4326, 3855, 2025, "cudem/crm_vol7_2025.nc"),
    ("vol8_2025", 4326, 3855, 2025, "cudem/crm_vol8_2025.nc"),
    ("vol9_2023", 4326, 5714, 2023, "cudem/crm_vol9_2023.nc"),
    ("vol10_2023", 4326, 5714, 2023, "cudem/crm_vol10_2023.nc"),
    ("socal_1as_2013", 4269, 5714, 2013, "crm_socal_1as_vers2.nc"),
    ("socal_3as_2013", 4269, 5714, 2013, "crm_socal_3as_vers2.nc"),
    ("southak_2009", 4326, 5714, 2009, "crm_southak.nc"),
    ("vol1_1998", 4269, 5714, 1998, "crm_vol1.nc"),
    ("vol2_1998", 4269, 5714, 1998, "crm_vol2.nc"),
    ("vol3_2001", 4269, 5714, 2001, "crm_vol3.nc"),
    ("vol4_2001", 4269, 5714, 2001, "crm_vol4.nc"),
    ("vol5_2001", 4269, 5714, 2001, "crm_vol5.nc"),
    ("vol9_2004", 4326, 5714, 2004, "crm_vol9.nc"),
    ("vol10_2004", 4326, 5714, 2004, "crm_vol10.nc"),
)
VARIANTS: dict[str, SourceVariant] = {
    key: {
        "horizontal_epsg": horizontal,
        "vertical_epsg": vertical,
        "data_year": f"{year}/{year}",
        "url": FILE_ROOT + filename,
    }
    for key, horizontal, vertical, year, filename in PRODUCTS
}


def fetch(bbox_4326: BBox, dest_dir: Path, options: Mapping[str, Any]) -> list[Path]:
    """Refuse a missing product choice or a box outside that product's bounds."""
    select_variant(DESCRIPTOR, options)
    variant = VARIANTS[options["variant"]]
    url = variant["url"]
    capabilities = url.replace("/fileServer/", "/wcs/") + "?service=WCS&version=1.0.0&request=GetCapabilities"
    with request.urlopen(capabilities, timeout=120) as response:
        root = ElementTree.parse(response)
    ns = {"wcs": "http://www.opengis.net/wcs", "gml": "http://www.opengis.net/gml"}
    positions = root.findall(".//wcs:lonLatEnvelope/gml:pos", ns)
    if len(positions) != 2:
        raise ValueError(f"NOAA product {options['variant']!r} has no unambiguous geographic coverage")
    west, south = map(float, (positions[0].text or "").split())
    east, north = map(float, (positions[1].text or "").split())
    if not (west <= bbox_4326[0] < bbox_4326[2] <= east and south <= bbox_4326[1] < bbox_4326[3] <= north):
        raise ValueError(f"bbox is outside coverage of NOAA variant {options['variant']!r}; no fallback is available")
    return [download(url, dest_dir / Path(url).name)]


DESCRIPTOR = SourceDescriptor(
    key="noaa_crm",
    label="NOAA Coastal Relief Models (explicit volume and edition required)",
    layer="bathymetry",
    coverage="POLYGON ((-180 15, -60 15, -60 72, -180 72, -180 15))",
    horizontal_epsg=4326,
    vertical_epsg=3855,
    native_cell_size=None,
    data_year="unknown",
    license_statements=(
        {"text": "The U.S. CRM cannot be used for navigation.", "url": SOURCE_URL, "read_date": "2026-12-01"},
        {
            "text": (
                "Products derived primarily from NCEI data are not subject to copyright protection in the "
                "United States (see copyright). Use the citations tab to acknowledge NCEI as a source."
            ),
            "url": SOURCE_URL,
            "read_date": "2026-12-01",
        },
    ),
    license_applied="Public domain (United States)",
    license_reason=(
        "Apply the page's public-domain statement together with its navigation prohibition and source acknowledgement."
    ),
    variants=VARIANTS,
    fetch=fetch,
)
register(DESCRIPTOR)
