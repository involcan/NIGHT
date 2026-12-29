# -*- coding: utf-8 -*-
"""
stations.py
===========

List of the seismic stations used as observation points by the
observables of the `Forward` class (travel times, dispersion curves,
H/V, teleseismic delays, ...).

The stations are defined once, at the beginning, through a CSV file
with name, latitude, longitude (and possibly elevation).
The geographic coordinates are converted to Cartesian ones (consistent
with the reference system of the `VelocityModel`) through a local
Transverse Mercator projection ("local UTM"), centred on the reference
point (ref_lon, ref_lat) specified in the constructor: this point
projects exactly to (x=0, y=0). It is the same principle as UTM
(Transverse Mercator), but with the central meridian and the origin
chosen ad hoc instead of the standard zones: at the scale of a local
network (a few tens/hundreds of km) the scale error introduced is
negligible, and one obtains a convenient Cartesian system, with the
origin where needed, instead of at the arbitrary point of a standard
UTM zone.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

try:
    import pyproj
except ImportError:  # pragma: no cover
    pyproj = None


def _require_pyproj():
    if pyproj is None:
        raise ImportError(
            "The 'pyproj' package is required for the "
            "geographic->Cartesian projection. Install it with: pip install pyproj"
        )


@dataclass
class Station:
    """A seismic station.

    Parameters
    ----------
    name : str
        Station code (e.g. 'TEID', 'PPLM').
    x, y, z : float
        Cartesian coordinates, in the same reference system as the
        `VelocityModel` (z = depth, positive downward, consistent with
        `velocity_model.py`). x, y are obtained from the local
        projection of (lon, lat) defined by the `StationList` the
        station belongs to.
    lon, lat : float, optional
        Original geographic coordinates (degrees, WGS84), kept
        for reference/debugging. `None` if the station was created
        directly in Cartesian coordinates.
    elevation : float, optional
        Original elevation above sea level (m), if available in the
        input file. `None` otherwise.
    """
    name: str
    x: float
    y: float
    z: float
    lon: Optional[float] = None
    lat: Optional[float] = None
    elevation: Optional[float] = None

    def distance_to(self, x: float, y: float, z: float) -> float:
        """Euclidean distance from the station to the point (x, y, z)."""
        return float(np.sqrt((self.x - x) ** 2 + (self.y - y) ** 2 + (self.z - z) ** 2))


class StationList:
    """Set of stations, indexed by name, with a common local Cartesian
    coordinate system (Transverse Mercator projection centred on the
    reference point passed to the constructor).

    Typically built with `StationList.from_csv(path, ref_lon, ref_lat)`.

    Parameters
    ----------
    ref_lon, ref_lat : float
        Longitude and latitude (degrees, WGS84) of the reference point
        on which the local projection is centred: this point
        corresponds to (x=0, y=0). It should be chosen close to the
        centre of the network/velocity model (e.g. the geometric centre
        xc, yc of the `VelocityModel`, expressed in lat/lon) to
        minimize scale distortions at the edges.
    stations : dict, optional
        Already built stations (internal/advanced use); normally
        `from_csv` is used instead of passing this argument.
    """

    def __init__(self, ref_lon: float, ref_lat: float,
                 stations: Optional[Dict[str, Station]] = None):
        self.ref_lon = float(ref_lon)
        self.ref_lat = float(ref_lat)
        self._proj = self._build_projection(self.ref_lon, self.ref_lat)
        self._stations: Dict[str, Station] = dict(stations) if stations else {}

    @staticmethod
    def _build_projection(ref_lon: float, ref_lat: float):
        """Local Transverse Mercator: central meridian = ref_lon,
        latitude of origin = ref_lat, scale factor k=1, false
        easting/northing = 0 -> (ref_lon, ref_lat) projects to (0, 0).
        """
        _require_pyproj()
        return pyproj.Proj(
            proj="tmerc", lon_0=ref_lon, lat_0=ref_lat,
            k=1.0, x_0=0.0, y_0=0.0, ellps="WGS84", units="m",
        )

    def project(self, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        """Converts longitude/latitude (degrees, WGS84) into Cartesian
        (x, y) (metres) in the local projection of this
        `StationList`. Vectorized: lon, lat can be scalars or
        array_like of the same shape.
        """
        lon_arr = np.asarray(lon, dtype=float)
        lat_arr = np.asarray(lat, dtype=float)
        x, y = self._proj(lon_arr, lat_arr)
        return x, y

    def unproject(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse transformation: from Cartesian (x, y) (metres) to
        (lon, lat) (degrees, WGS84)."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        lon, lat = self._proj(x_arr, y_arr, inverse=True)
        return lon, lat

    @classmethod
    def from_csv(cls, path: str, ref_lon: float, ref_lat: float,
                 name_col: str = "name", lon_col: str = "lon",
                 lat_col: str = "lat", elevation_col: Optional[str] = "elevation",
                 z_convention: str = "elevation",
                 delimiter: str = ",") -> "StationList":
        """Reads the stations from a CSV file with geographic coordinates
        and converts them to local Cartesian ones.

        The CSV must have a header with (at least) the columns
        `name_col`, `lon_col`, `lat_col` (default: 'name','lon','lat').
        The `elevation_col` column (default 'elevation') is optional:
        if absent from the file, or if `elevation_col=None`, the
        elevation is assumed to be 0 for all stations. Any other
        columns present are ignored.

        Parameters
        ----------
        path : str
            Path of the CSV file.
        ref_lon, ref_lat : float
            Reference point of the local projection, see
            `StationList.__init__`.
        name_col, lon_col, lat_col : str
            Names of the columns in the CSV header.
        elevation_col : str or None
            Name of the elevation column (elevation above sea level,
            in metres). If None, or if the column is missing from the
            file, elevation 0 is assumed for all stations.
        z_convention : {'elevation', 'depth'}
            How to interpret the elevation column to compute z
            (consistent with the z-positive-downward convention of
            `VelocityModel`):
              - 'elevation' (default): the column is the elevation
                above sea level (positive upward) -> z = -elevation.
              - 'depth': the column is already a depth (positive
                downward) -> z = value, without changing sign.
        delimiter : str
            CSV delimiter (default ',').

        Returns
        -------
        StationList
        """
        if z_convention not in ("elevation", "depth"):
            raise ValueError(
                f"z_convention must be 'elevation' or 'depth', not {z_convention!r}"
            )

        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            fieldnames = set(reader.fieldnames or [])
            missing = {name_col, lon_col, lat_col} - fieldnames
            if missing:
                raise ValueError(
                    f"Missing columns in the CSV: {missing}. "
                    f"Columns found: {reader.fieldnames}"
                )
            has_elevation = elevation_col is not None and elevation_col in fieldnames

            names, lons, lats, elevs = [], [], [], []
            for row in reader:
                name = row[name_col].strip()
                if not name:
                    continue
                if name in names:
                    raise ValueError(f"Duplicate station in the CSV: {name!r}")
                names.append(name)
                lons.append(float(row[lon_col]))
                lats.append(float(row[lat_col]))
                elevs.append(float(row[elevation_col]) if has_elevation else 0.0)

        if not names:
            raise ValueError(f"No station read from {path!r}")

        result = cls(ref_lon, ref_lat)
        lons_arr = np.asarray(lons, dtype=float)
        lats_arr = np.asarray(lats, dtype=float)
        elevs_arr = np.asarray(elevs, dtype=float)
        x_arr, y_arr = result.project(lons_arr, lats_arr)
        z_arr = -elevs_arr if z_convention == "elevation" else elevs_arr

        stations: Dict[str, Station] = {}
        for name, lon, lat, elev, x, y, z in zip(
            names, lons_arr, lats_arr, elevs_arr, x_arr, y_arr, z_arr
        ):
            stations[name] = Station(
                name=name, x=float(x), y=float(y), z=float(z),
                lon=float(lon), lat=float(lat),
                elevation=float(elev) if has_elevation else None,
            )
        result._stations = stations
        return result

    @classmethod
    def from_csv_cartesian(cls, path: str, ref_lon: float, ref_lat: float,
                            name_col: str = "name", x_col: str = "x",
                            y_col: str = "y", z_col: str = "z",
                            delimiter: str = ",") -> "StationList":
        """Reads the stations from a CSV that already contains Cartesian
        coordinates (x, y, z), without going through the geographic
        projection. `ref_lon`/`ref_lat` are needed only to be able
        to call `unproject` later; if the Cartesian coordinates are
        not in the corresponding local projection, `unproject`/`project`
        on these stations will not be consistent (the x, y, z values
        read remain correct nonetheless, and they are the only thing
        used by `Forward`).
        """
        stations: Dict[str, Station] = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            missing = {name_col, x_col, y_col, z_col} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Missing columns in the CSV: {missing}. "
                    f"Columns found: {reader.fieldnames}"
                )
            for row in reader:
                name = row[name_col].strip()
                if not name:
                    continue
                if name in stations:
                    raise ValueError(f"Duplicate station in the CSV: {name!r}")
                stations[name] = Station(
                    name=name,
                    x=float(row[x_col]), y=float(row[y_col]), z=float(row[z_col]),
                )
        if not stations:
            raise ValueError(f"No station read from {path!r}")
        return cls(ref_lon, ref_lat, stations)

    def __getitem__(self, name: str) -> Station:
        try:
            return self._stations[name]
        except KeyError:
            raise KeyError(
                f"Station {name!r} not present in the list "
                f"({len(self._stations)} known stations)"
            )

    def __contains__(self, name: str) -> bool:
        return name in self._stations

    def __iter__(self) -> Iterator[Station]:
        return iter(self._stations.values())

    def __len__(self) -> int:
        return len(self._stations)

    @property
    def names(self):
        return list(self._stations.keys())

    def to_dict(self) -> Dict[str, Station]:
        return dict(self._stations)

    def __repr__(self):
        return (f"StationList(ref=({self.ref_lon:.4f},{self.ref_lat:.4f}), "
                f"{len(self)} stations: {', '.join(self.names[:6])}"
                f"{'...' if len(self) > 6 else ''})")


# ---------------------------------------------------------------------
# Usage example / self-test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile, os

    csv_path = os.path.join(tempfile.gettempdir(), "stations_demo.csv")
    with open(csv_path, "w") as f:
        f.write("name,lon,lat,elevation\n")
        f.write("STA1,-16.6000,28.2700,3600\n")   # ~summit of Teide
        f.write("STA2,-16.6200,28.2500,2200\n")
        f.write("STA3,-16.5800,28.2900,1800\n")

    # reference: approximately the centre of the network
    stations = StationList.from_csv(csv_path, ref_lon=-16.6000, ref_lat=28.2700)
    print(stations)
    for st in stations:
        print(f"  {st.name}: lon={st.lon:.4f} lat={st.lat:.4f} elev={st.elevation:.0f} m "
              f"-> x={st.x:8.1f} y={st.y:8.1f} z={st.z:8.1f}")

    # the reference point must project exactly to (0, 0)
    x0, y0 = stations.project(-16.6000, 28.2700)
    print(f"project(ref) = ({x0:.6f}, {y0:.6f})  (expected: (0, 0))")

    # round-trip project/unproject
    lon_rt, lat_rt = stations.unproject(stations["STA2"].x, stations["STA2"].y)
    print(f"unproject(STA2) = ({lon_rt:.6f}, {lat_rt:.6f}), "
          f"original = ({stations['STA2'].lon:.6f}, {stations['STA2'].lat:.6f})")


def adjust_stations_to_topography(stations: "StationList", model, verbose: bool = True) -> list:
    """Brings back to the topography (in-place) the stations that turn out to be
    above it, so that the velocity at their position is defined. `z` is
    positive downward: "above the topography" means `z < top(x, y)`, with
    `top` = `model.getTopography`. Returns the list of the modified stations as
    (name, shift_m) with shift_m > 0 the lowering in metres.

    The stations outside the horizontal domain of the model (nan topography)
    cannot be adjusted: they are reported with a warning (typical causes: lon and
    lat swapped in the CSV, or `Xvol`/`Yvol` too small), because every seismic
    computation at their position will fail.
    """
    import warnings
    changed, outside = [], []
    for st in stations:
        top = float(model.getTopography(st.x, st.y))
        if not np.isfinite(top):
            outside.append(st)
        elif st.z < top:
            changed.append((st.name, top - st.z))
            st.z = top
    if changed and verbose:
        shown = ", ".join(f"{n} ({d:.1f} m)" for n, d in changed[:12])
        more = f", ... (+{len(changed) - 12})" if len(changed) > 12 else ""
        warnings.warn(f"{len(changed)} station(s) above the topography of the model, "
                      f"moved down to the surface: {shown}{more}", stacklevel=2)
    if outside:
        def desc(st):
            geo = f"lon={st.lon:.5f}, lat={st.lat:.5f}, " if st.lon is not None else ""
            return f"{st.name} ({geo}x={st.x:.0f} m, y={st.y:.0f} m)"
        lim = (f"x in [{model.xmin:.0f}, {model.xmax:.0f}] m, y in [{model.ymin:.0f}, {model.ymax:.0f}] m")
        shown = "; ".join(desc(st) for st in outside[:8])
        more = f"; ... (+{len(outside) - 8})" if len(outside) > 8 else ""
        warnings.warn(f"{len(outside)} station(s) outside the horizontal domain of the model "
                      f"({lim}), they cannot be adjusted to the topography: {shown}{more}. "
                      "Check that the CSV columns are in the order the header declares "
                      "(name,lon,lat,elevation: a lon/lat swap sends the station thousands of km away) "
                      "and that [volume] Xvol/Yvol cover the stations.", stacklevel=2)
    return changed
