"""Source-owned discovery and downloads for DR-11.

Modules register their immutable metadata on first use. Fetches run only in the
submitting process. The parent fetcher owns staging, atomic publication and the
checksum/license manifest; helpers here never write to the published cache.

``nlcd`` retrieves the MRLC-served 2021 CONUS land-cover coverage (EPSG:3857,
30 meter server grid). ``ms_building_footprints`` discovers intersecting states
through Census TIGERweb, then extracts Microsoft's state GeoJSON archives. The
latter downloads whole states, not bbox-clipped geometries; downstream footprint
preparation selects the geometries intersecting the prepared grid.

``us_3dep_1m`` discovers all TNM pages and requires ``options.project`` when
projects overlap; tiles retain their own header projections and NAVD88 heights.
``noaa_crm`` requires ``options.variant`` from its closed product mapping, with
no default edition or volume. It downloads whole published NetCDF volumes,
checking the selected product's footprint before the potentially large download.
No retrieval reprojects, resamples or relabels a source header. A source vintage
that depends on a project or building is ``unknown`` until supplied by the study.

Published manifests map each relative file name to ``{sha256, horizontal_epsg,
horizontal_epsg_origin: "read"}``. CRS values come from native headers:
rasterio for rasters, xarray CF metadata for NetCDF bathymetry (independent of
optional GDAL netCDF/HDF5 drivers), and pyogrio for vectors. Explicit NetCDF
grid mappings take precedence over CF latitude/longitude axes in degrees, whose
default geographic CRS is WGS84. Coordinate names without those CF attributes
are not enough. Fixed declarations are checked against the result too.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib import request


def read_json(url: str) -> dict:
    """Read one source catalog response, propagating transport/source failures."""
    with request.urlopen(url, timeout=120) as response:
        return json.load(response)


def download(url: str, destination: Path) -> Path:
    """Stream a source file to a private staging path without buffering it all."""
    with request.urlopen(url, timeout=120) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    return destination
