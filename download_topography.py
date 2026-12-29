# -*- coding: utf-8 -*-
"""
download_topography.py
=======================

Downloads topography/bathymetry (a single grid, as requested -- useful
for coastal/volcanic areas such as the Canary Islands, where the
velocity model may need to cover both land and sea) from a public
repository, cropped to the requested area [lon_min, lon_max] x
[lat_min, lat_max], and saves it as a GeoTIFF ready for
`topo_io.read_topography_geotiff` (see the rest of the Forward/Inverse/
PostProc package).

Data source
-----------
GEBCO (General Bathymetric Chart of the Oceans), global grid at 15
arc-seconds (~450 m at the equator), with topography AND bathymetry in
the SAME file (elevation values: positive above sea level, negative
below). It is the same source used by the official GEBCO WMS service
(https://www.gebco.net), but here the global Cloud-Optimized GeoTIFF
(COG) is read directly, instead of the WMS (which only serves rendered
images, not the elevation values): the reading is "windowed" via HTTP
range requests (GDAL `/vsicurl/`), so it NEVER downloads the whole
global file, only the blocks covering the requested area.

[NOTE] The COG is published on Source Cooperative (https://source.coop),
a free public mirror (no registration/API key required) maintained by
the geospatial community, not an official GEBCO endpoint: the default
URL points to the current release at the time of writing
(`gebco_2026.tif`). If the file name changes in the future (new GEBCO
release), it is enough to update `DEFAULT_SOURCE_URL` below or to pass
explicit `--source-url`/`source_url=`. Verified to exist and be
reachable at the time of writing; however the network of THIS sandbox
environment blocks the domain (only package registries/GitHub are
whitelisted), so the download was not tested end-to-end here: it must
be tried from your machine.

If a finer resolution is needed in the future ONLY for the emerged part
(GEBCO is global but "coarse", 450 m), the natural alternative is
Copernicus DEM GLO-30 (30 m, land only, no bathymetry), also public
without an API key on AWS Open Data: not implemented here to stay
focused on the request (topography+bathymetry in a single file), but
the same technique (windowed reading via `/vsicurl/`) applies
identically.

Command-line usage
------------------
    python3 download_topography.py \\
        --lon-min -16.9 --lon-max -16.4 --lat-min 28.0 --lat-max 28.4 \\
        -o tenerife_topo.tif

Usage as a library
------------------
    from download_topography import download_topography
    path = download_topography(lon_min=-16.9, lon_max=-16.4,
                                lat_min=28.0, lat_max=28.4,
                                output_path="tenerife_topo.tif")
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

# : current global GEBCO COG, public mirror on Source Cooperative
# : (no API key required). See the module note if not reachable.
DEFAULT_SOURCE_URL = (
    "https://data.source.coop/giswqs/gebco-bathymetry/gebco_2026/gebco_2026.tif"
)


def download_topography(lon_min: float, lon_max: float,
                         lat_min: float, lat_max: float,
                         output_path: str,
                         source_url: str = DEFAULT_SOURCE_URL,
                         margin_deg: float = 0.02,
                         max_retry: int = 3) -> str:
    """Downloads (crops) GEBCO topography/bathymetry for the requested
    area and saves it as a GeoTIFF in `output_path`.

    Parameters
    ----------
    lon_min, lon_max, lat_min, lat_max : float
        Requested area, in decimal degrees (WGS84). `lon_min < lon_max`
        and `lat_min < lat_max` are required (no support for areas
        crossing the antimeridian at +/-180, a case not relevant for
        the Canary Islands or most intended uses).
    output_path : str
        Path of the output GeoTIFF (created/overwritten).
    source_url : str
        URL of the GEBCO COG to read from (see `DEFAULT_SOURCE_URL` and
        the module note). It can be replaced by another compatible COG
        (same convention: band 1 = elevation in metres, positive above
        sea level).
    margin_deg : float
        Margin (in degrees) added to the sides of the requested area
        before cropping [ASSUMPTION]: it guarantees that the resulting
        GeoTIFF fully covers the local grid that
        `topo_io.read_topography_geotiff` resamples onto it (which
        could otherwise protrude slightly beyond the edges because of
        the Cartesian projection <-> lon/lat rounding).
        Default 0.02 degrees (~2 km in latitude).
    max_retry : int
        Number of GDAL attempts in case of a transient network error
        (timeout, interrupted connection) while reading via HTTP.

    Returns
    -------
    str
        `output_path`, for convenience of chaining.

    Raises
    ------
    ValueError
        If the requested area is not valid, or if the resulting crop
        is entirely nodata (area outside the source coverage, a case
        that should never occur with GEBCO, which is global, but is
        checked for safety).
    """
    if not (lon_min < lon_max):
        raise ValueError(f"lon_min ({lon_min}) must be < lon_max ({lon_max})")
    if not (lat_min < lat_max):
        raise ValueError(f"lat_min ({lat_min}) must be < lat_max ({lat_max})")
    if not (-180.0 <= lon_min and lon_max <= 180.0):
        raise ValueError("lon_min/lon_max must be in [-180, 180]")
    if not (-90.0 <= lat_min and lat_max <= 90.0):
        raise ValueError("lat_min/lat_max must be in [-90, 90]")

    # safety margin, clipped to the valid limits
    req_lon_min = max(lon_min - margin_deg, -180.0)
    req_lon_max = min(lon_max + margin_deg, 180.0)
    req_lat_min = max(lat_min - margin_deg, -90.0)
    req_lat_max = min(lat_max + margin_deg, 90.0)

    # GDAL options for robust and efficient HTTP reading of a
    # Cloud-Optimized GeoTIFF: no directory listing (the COG is a
    # single file), automatic retry on transient network errors,
    # cache of the blocks read (useful if the same window is read
    # several times, e.g. while debugging).
    gdal_opts = dict(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY=str(max_retry),
        GDAL_HTTP_RETRY_DELAY="2",
        VSI_CACHE="TRUE",
    )

    vsi_url = source_url if source_url.startswith("/vsicurl/") else f"/vsicurl/{source_url}"

    with rasterio.Env(**gdal_opts):
        try:
            with rasterio.open(vsi_url) as src:
                window = from_bounds(req_lon_min, req_lat_min, req_lon_max, req_lat_max,
                                      transform=src.transform)
                # round to whole pixels and constrain to the limits of the source
                # raster (the requested area is anyway inside [-180,180]x
                # [-90,90], hence inside the global coverage of GEBCO)
                window = window.round_lengths().round_offsets()
                window = window.intersection(Window(0, 0, src.width, src.height))
                if window.width <= 0 or window.height <= 0:
                    raise ValueError(
                        f"The requested area (lon=[{lon_min},{lon_max}], "
                        f"lat=[{lat_min},{lat_max}]) does not intersect "
                        f"the source {source_url!r}."
                    )

                data = src.read(1, window=window)
                transform = src.window_transform(window)
                nodata = src.nodata

                profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    height=data.shape[0],
                    width=data.shape[1],
                    transform=transform,
                    compress="deflate",
                    tiled=True,
                )
        except rasterio.errors.RasterioIOError as e:
            raise RuntimeError(
                f"Unable to read the source {source_url!r} (network problem or "
                "URL no longer valid: see the module note on "
                "DEFAULT_SOURCE_URL). Original detail: "
                f"{e}"
            ) from e

    if nodata is not None:
        valid = data != nodata
    else:
        valid = np.isfinite(data)
    if not np.any(valid):
        raise ValueError(
            f"The crop for the requested area is entirely 'nodata': "
            f"lon=[{lon_min},{lon_max}], lat=[{lat_min},{lat_max}] seems "
            "to be outside the source coverage."
        )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data, 1)

    print(
        f"Downloaded {output_path!r}: {data.shape[1]}x{data.shape[0]} px, "
        f"elevation min={np.nanmin(data[valid]):.1f} m, "
        f"max={np.nanmax(data[valid]):.1f} m "
        f"({100.0 * np.sum(valid) / valid.size:.1f}% valid cells)."
    )
    return output_path


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Downloads GEBCO topography/bathymetry (GeoTIFF) for a "
                    "rectangular lon/lat area, to be used as `topography` in the "
                    "velocity model TOML file."
    )
    p.add_argument("--lon-min", type=float, required=True, help="Minimum longitude (degrees)")
    p.add_argument("--lon-max", type=float, required=True, help="Maximum longitude (degrees)")
    p.add_argument("--lat-min", type=float, required=True, help="Minimum latitude (degrees)")
    p.add_argument("--lat-max", type=float, required=True, help="Maximum latitude (degrees)")
    p.add_argument("-o", "--output", required=True, help="Path of the output GeoTIFF")
    p.add_argument("--source-url", default=DEFAULT_SOURCE_URL,
                   help="URL of the source COG (default: GEBCO mirror on Source Cooperative)")
    p.add_argument("--margin-deg", type=float, default=0.02,
                   help="Margin added to the sides of the requested area, in degrees (default 0.02)")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = _parse_args(argv)
    try:
        download_topography(
            lon_min=args.lon_min, lon_max=args.lon_max,
            lat_min=args.lat_min, lat_max=args.lat_max,
            output_path=args.output, source_url=args.source_url,
            margin_deg=args.margin_deg,
        )
    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
