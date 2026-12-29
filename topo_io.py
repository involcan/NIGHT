# -*- coding: utf-8 -*-
"""
topo_io.py
==========

Reading of topography/bathymetry from a GeoTIFF file (the format
suggested to the author: it is the direct export of most DEM repositories,
e.g. SRTM, Copernicus DEM, GEBCO, OpenTopography) and conversion into
the regular grid (`topo_x`, `topo_y`, `topo_z`) required by the
`VelocityModel` constructor.

Conventions
-----------
- The raster is assumed to contain the ELEVATION above sea level
  (positive upward): same meaning as the "elevation" column of
  `StationList.from_csv` (metres, WGS84 as implicit vertical reference
  -- the typical SRTM/Copernicus DEM/GEBCO case). The conversion to `z`
  (depth, positive downward, as in the rest of the package) is
  therefore `z = -elevation`, identical to the one already used in
  `stations.py`. GEBCO (bathymetry) uses negative values under water:
  the same formula works without a special case (negative elevation ->
  positive z, i.e. below sea level).
- The local (x, y) grid is that of the tangent plane centred on
  (ref_lon, ref_lat) -- the same local Transverse Mercator projection
  as `StationList` (see `stations.py`): the same `reference` of the
  `[projection]` section of the configuration file therefore serves
  both for stations/hypocentres and for the topography, so the whole
  model stays in a single, consistent coordinate system.
- [ASSUMPTION] The spacing of the local grid that interpolates the
  raster (`spacing`, default 100 m) is independent of the native
  resolution of the GeoTIFF file (which may be in degrees, for a raster
  in EPSG:4326 such as typically SRTM): the raster is simply resampled
  by bilinear interpolation at the points of the requested local grid.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

try:
    import rasterio
except ImportError:  # pragma: no cover
    rasterio = None

try:
    import pyproj
except ImportError:  # pragma: no cover
    pyproj = None


def _require_rasterio():
    if rasterio is None:
        raise ImportError(
            "The 'rasterio' package is required to read topography "
            "from GeoTIFF. Install it with: pip install rasterio"
        )


def _require_pyproj():
    if pyproj is None:
        raise ImportError(
            "The 'pyproj' package is required for the "
            "geographic->Cartesian projection. Install it with: pip install pyproj"
        )


def _build_local_projection(ref_lon: float, ref_lat: float):
    """Same local projection as `StationList._build_projection`
    (Transverse Mercator centred on (ref_lon, ref_lat)). Duplicated here
    (instead of importing it from `stations.py`) to avoid an unnecessary
    circular/import dependency; if the `StationList` projection
    changes, this one must be updated as well.
    """
    _require_pyproj()
    return pyproj.Proj(
        proj="tmerc", lon_0=ref_lon, lat_0=ref_lat,
        k=1.0, x_0=0.0, y_0=0.0, ellps="WGS84", units="m",
    )


def read_topography_geotiff(path: str, ref_lon: float, ref_lat: float,
                             xmin: float, xmax: float,
                             ymin: float, ymax: float,
                             spacing: float = 100.0,
                             band: int = 1,
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reads a topography/bathymetry GeoTIFF and resamples it onto the
    local (x, y) grid required by `VelocityModel`.

    Parameters
    ----------
    path : str
        Path of the GeoTIFF file.
    ref_lon, ref_lat : float
        Reference point (degrees, WGS84) of the local projection
        (`[projection]` section of the configuration): it must be the
        same one used for the stations and the hypocentres, so that the
        whole model is in a single, consistent Cartesian system.
    xmin, xmax, ymin, ymax : float
        Requested horizontal extent (local Cartesian coordinates,
        metres), typically `Xvol`/`Yvol` of the configuration.
    spacing : float
        Step of the local topography grid produced as output
        (default 100 m). Independent of the native resolution of the
        raster (see module note).
    band : int
        Raster band to use (default 1: most single-band DEMs).

    Returns
    -------
    topo_x, topo_y : ndarray, shape (nx,), (ny,)
        Axes of the local grid (increasing), step `spacing`, covering at
        least [xmin, xmax] x [ymin, ymax].
    topo_z : ndarray, shape (nx, ny)
        Depth (z, positive downward) of the topography on that grid --
        ready for `VelocityModel(topo_x=topo_x,
        topo_y=topo_y, topo_z=topo_z, ...)`.

    Raises
    ------
    ValueError
        If the raster does not fully cover the requested area
        [xmin, xmax] x [ymin, ymax] (as explicitly requested:
        "if it does not, it must give an error message").
    """
    _require_rasterio()
    local_proj = _build_local_projection(ref_lon, ref_lat)

    with rasterio.open(path) as ds:
        raster_crs = ds.crs
        data = ds.read(band).astype(float)
        nodata = ds.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        transform = ds.transform
        height, width = data.shape

        if transform.b != 0 or transform.d != 0:
            raise ValueError(
                f"{path!r}: the raster has a rotated/skewed transform, "
                "which is not supported (a GeoTIFF with axes aligned to rows/columns is required)."
            )

        # coordinates (in the raster CRS) of the cell centres, along the
        # two axes ("north-up" raster: pixel_height typically < 0).
        cols = np.arange(width)
        rows = np.arange(height)
        raster_x = transform.c + (cols + 0.5) * transform.a
        raster_y = transform.f + (rows + 0.5) * transform.e

        # RegularGridInterpolator requires increasing axes.
        if raster_x[-1] < raster_x[0]:
            raster_x = raster_x[::-1]
            data = data[:, ::-1]
        if raster_y[-1] < raster_y[0]:
            raster_y = raster_y[::-1]
            data = data[::-1, :]

        # data has shape (height, width) = (rows=y, columns=x); the
        # interpolator needs (x, y) -> transposed.
        data_xy = data.T  # (width, height) ordered as (raster_x, raster_y)

        interp = RegularGridInterpolator(
            (raster_x, raster_y), data_xy,
            method="linear", bounds_error=True,
        )

        # requested local grid, then reprojected to lon/lat (WGS84)
        # and finally to the raster CRS.
        nx = int(np.ceil((xmax - xmin) / spacing)) + 1
        ny = int(np.ceil((ymax - ymin) / spacing)) + 1
        topo_x = xmin + np.arange(nx) * spacing
        topo_y = ymin + np.arange(ny) * spacing
        topo_x[-1] = max(topo_x[-1], xmax)
        topo_y[-1] = max(topo_y[-1], ymax)

        Xl, Yl = np.meshgrid(topo_x, topo_y, indexing="ij")
        lon, lat = local_proj(Xl, Yl, inverse=True)

        if raster_crs is not None and not raster_crs.to_epsg() == 4326:
            transformer = pyproj.Transformer.from_crs(
                "EPSG:4326", raster_crs, always_xy=True
            )
            rx, ry = transformer.transform(lon, lat)
        else:
            rx, ry = lon, lat

        # coverage validation: all points of the requested local grid
        # must fall inside the raster extent.
        in_bounds = (
            (rx >= raster_x.min()) & (rx <= raster_x.max()) &
            (ry >= raster_y.min()) & (ry <= raster_y.max())
        )
        if not np.all(in_bounds):
            raise ValueError(
                f"{path!r}: the topography does not cover the requested area "
                f"(Xvol=[{xmin},{xmax}], Yvol=[{ymin},{ymax}]). "
                f"{np.sum(~in_bounds)}/{in_bounds.size} grid points "
                "fall outside the raster extent."
            )

        pts = np.column_stack([rx.ravel(), ry.ravel()])
        elevation = interp(pts).reshape(Xl.shape)
        if np.any(np.isnan(elevation)):
            raise ValueError(
                f"{path!r}: the raster has nodata/invalid cells inside the "
                "requested area (Xvol/Yvol): incomplete topography."
            )

        topo_z = -elevation  # elevation (up) -> depth (down), see module note
        return topo_x, topo_y, topo_z


class TopographySampler:
    """Elevation sampler from a GeoTIFF at arbitrary (x, y) points of the
    local Cartesian system, used for the EXTENDED topography of the
    Bouguer reduction (see `gravity_bouguer.py`).

    Unlike `read_topography_geotiff`, which requires complete coverage
    of the model area, here the raster may cover the requested region
    only in part: outside the coverage (and on nodata) the returned
    value is NaN, and the caller decides what to do (the reduction
    skips those cells and reports the extent actually covered).

    The raster is read only once at initialization. The elevation is
    returned in metres above sea level, positive upward (negative at
    sea, like GEBCO).
    """

    def __init__(self, path: str, ref_lon: float, ref_lat: float, band: int = 1):
        _require_rasterio()
        self.path = path
        self._proj = _build_local_projection(ref_lon, ref_lat)
        with rasterio.open(path) as ds:
            self._crs = ds.crs
            data = ds.read(band).astype(float)
            nodata = ds.nodata
            if nodata is not None:
                data = np.where(data == nodata, np.nan, data)
            t = ds.transform
            if t.b != 0 or t.d != 0:
                raise ValueError(
                    f"{path!r}: the raster has a rotated/skewed transform, "
                    "which is not supported (a GeoTIFF with axes aligned to rows/columns is required)."
                )
            h, w = data.shape
            rx = t.c + (np.arange(w) + 0.5) * t.a
            ry = t.f + (np.arange(h) + 0.5) * t.e
        if rx[-1] < rx[0]:
            rx = rx[::-1]
            data = data[:, ::-1]
        if ry[-1] < ry[0]:
            ry = ry[::-1]
            data = data[::-1, :]
        self._interp = RegularGridInterpolator((rx, ry), data.T, method="linear",
                                               bounds_error=False, fill_value=np.nan)
        self._transformer = None
        if self._crs is not None and self._crs.to_epsg() != 4326:
            _require_pyproj()
            self._transformer = pyproj.Transformer.from_crs("EPSG:4326", self._crs,
                                                            always_xy=True)

    def __call__(self, X, Y) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        lon, lat = self._proj(X.ravel(), Y.ravel(), inverse=True)
        if self._transformer is not None:
            lon, lat = self._transformer.transform(lon, lat)
        return self._interp(np.column_stack([lon, lat])).reshape(X.shape)
