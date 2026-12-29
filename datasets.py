# -*- coding: utf-8 -*-
"""
datasets.py
===========

Datasets of the observables used by the `Forward` class. Contains
`EarthquakeDataset` (seismic phases of earthquakes), `DispersionDataset`
(dispersion curves of surface waves between pairs of stations),
`HVDataset` (H/V ratios = Rayleigh ellipticity at the stations),
`TeleseismicDataset` (teleseismic arrival-time differences) and
`GravimetryDataset` (gravity differences).

Each type of observable can have several distinct datasets (e.g. two
earthquake catalogues read from different sources), each with its own
uncertainty parameter `sigma` -- to be used during the inversion to
weight the contribution of the residuals of that dataset to the cost
function (typically a term in 1/sigma**2). The handling of "several
named datasets, each with its own sigma" is factored once and for all
in `DatasetRegistry`, so that the same logic does not have to be
rewritten for every new type of observable.
"""

from __future__ import annotations

import contextlib
import csv as _csv
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Generic, Iterator, List, Optional, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.core.event import Catalog, Origin
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from parallel import effective_n_jobs, pmap
from phase_io import read_phase_file
from stations import StationList

try:
    import pyekfmm as _pyekfmm
except ImportError:  # pragma: no cover
    _pyekfmm = None

try:
    import disba as _disba
except ImportError:  # pragma: no cover
    _disba = None

try:
    import matplotlib.pyplot as _plt
except ImportError:  # pragma: no cover
    _plt = None


def _require_matplotlib():
    if _plt is None:
        raise ImportError(
            "The 'matplotlib' package is required for plotRay(). "
            "Install it with: pip install matplotlib"
        )


def _require_pyekfmm():
    if _pyekfmm is None:
        raise ImportError(
            "The 'pyekfmm' package is required for updateTT()/locateHypo() "
            "(point-source fast marching). Install it with: "
            "pip install pyekfmm"
        )


def _require_disba():
    if _disba is None:
        raise ImportError(
            "The 'disba' package is required for updateGroupVelocityMaps() / "
            "updateEllipticity() (dispersion curves, H/V). Install it with: "
            "pip install disba"
        )


# : Threshold above which a travel time returned by pyekfmm is
# : considered an "unreachable point" (obstacle, v=0 above the topography
# : or outside the domain) instead of a valid time. pyekfmm does not produce
# : nan for these points but a very large conventional value (~1e16).
_TT_UNREACHABLE = 1.0e10


def _nlloc_hyp_datetime(t: UTCDateTime) -> Tuple[str, str]:
    """(date, time) in the format required by the SIGNATURE lines of an
    NLLOC_HYP file: date='%d%b%Y' (e.g. '21Jun2013'), time='%Hh%Mm%S'
    (e.g. '12h53m34'), as expected by `obspy.io.nlloc.core.read_nlloc_hyp`.
    """
    dt = t.datetime
    return dt.strftime("%d%b%Y"), dt.strftime("%Hh%Mm%S")


def _nlloc_hyp_phase_line(station: str, phase: str, pick_time: UTCDateTime,
                           sigma_i: float) -> str:
    """A PHASE line of the NLLOC_HYP block, in the "old" format
    (nlloc_file_format_version=1) expected by `read_nlloc_hyp`: the only
    fields the parser actually reads are station, phase, pick date/time
    and ErrMag (used as the pick uncertainty); the others
    (TTpred, Res, Weight, StaLoc, SDist, SAzim, RAz, RDip, Tcorr) are
    informative values not computed here (RQual=0 disables the reading
    of the takeoff angle, which is not needed by the rest of the pipeline).
    """
    date = pick_time.strftime("%Y%m%d")
    hourminute = pick_time.strftime("%H%M")
    seconds = pick_time.second + pick_time.microsecond * 1e-6
    return (
        f"{station:<6s} ?    ?    ?    {phase:<6s} ? {date} {hourminute}"
        f" {seconds:7.4f} GAU {sigma_i:9.2e} -1 -1 -1 >"
        # TTpred Res Weight StaLocX StaLocY StaLocZ SDist SAzim RAz RDip RQual Tcorr
        f" 0.0000 0.0000 1.0000 0.0000 0.0000 0.0000 0.0000 0.0 0.0 0.0 0 0.0000"
    )


def _nlloc_hyp_block(event_index: int, result: "HypocenterResult",
                      rows: List[Tuple[str, str, UTCDateTime, float]],
                      stations: StationList) -> str:
    """A complete NLLOC/END_NLLOC block (one location), ready to be
    concatenated into a multi-event NLLOC_HYP file and read back with
    `obspy.io.nlloc.core.read_nlloc_hyp` / `read_events(...,
    format='NLLOC_HYP')`. See `EarthquakeDataset.writeHypo`.
    """
    lon, lat = stations.unproject(result.x, result.y)
    lon, lat = float(lon), float(lat)
    depth_km = result.z / 1000.0
    date, time = _nlloc_hyp_datetime(result.origin_time)
    yr, mon, day, hour, minute = (
        result.origin_time.year, result.origin_time.month, result.origin_time.day,
        result.origin_time.hour, result.origin_time.minute,
    )
    seconds = result.origin_time.second + result.origin_time.microsecond * 1e-6

    n = len(rows)
    dists_km = [
        stations[s].distance_to(result.x, result.y, result.z) / 1000.0
        for s, _, _, _ in rows
    ]
    min_dist, max_dist = min(dists_km), max(dists_km)
    med_dist = float(np.median(dists_km))

    lines = [
        f'NLLOC "EarthquakeDataset.locateHypo event {event_index}" "LOCATED" "Location completed."',
        f'SIGNATURE "Forward.EarthquakeDataset NLLoc:v1.0 {date} {time}"',
        f'COMMENT "event {event_index}, misfit={result.misfit:.6g}"',
        f'PUBLIC_ID event_{event_index}',
        f'GEOGRAPHIC  OT {yr:04d} {mon:02d} {day:02d}  {hour:02d} {minute:02d} {seconds:.6f}'
        f'  Lat {lat:.6f} Long {lon:.6f} Depth {depth_km:.5f}',
        # covariance matrix not estimated: diagonal set to a small
        # but non-zero value (avoids errors when the fields are read
        # back as standard deviations).
        'STATISTICS  ExpectX 0 Y 0 Z 0  CovXX 1e-06 XY 0 XZ 0 YY 1e-06 YZ 0 ZZ 1e-06',
        f'QML_OriginQuality  assocPhCt {n}  usedPhCt {n}  assocStaCt -1  usedStaCt -1'
        f'  depthPhCt -1  stdErr {result.misfit:.6g}  azGap -1  secAzGap -1  gtLevel -'
        f'  minDist {min_dist:.6f} maxDist {max_dist:.6f} medDist {med_dist:.6f}',
        'QML_OriginUncertainty  horUnc -1  minHorUnc -1  maxHorUnc -1  azMaxHorUnc -1',
        'PHASE ID Ins Cmp On Pha  FM Date     HrMn   Sec     Err  ErrMag    Coda      '
        'Amp       Per  >   TTpred    Res       Weight    StaLoc(X  Y         Z)        '
        'SDist    SAzim  RAz  RDip RQual    Tcorr',
    ]
    for station, phase, pick_time, sigma_i in rows:
        lines.append(_nlloc_hyp_phase_line(station, phase, pick_time, sigma_i))
    lines.append("END_PHASE")
    lines.append("END_NLLOC")
    return "\n".join(lines) + "\n"


T = TypeVar("T")


@dataclass
class DatasetEntry(Generic[T]):
    """A registered dataset, with its own `sigma_D`.

    [CHANGE] Until the generalization for the inversion, `sigma_D`
    lived as an attribute on the dataset itself (`dataset.sigma_D`) and
    this entry only exposed it as a convenience. Now that the inversion
    (`Inversion` class) treats `sigma_D` as a PARAMETER of the inversion
    (perturbable like the model parameters), it no longer makes sense
    for it to live on the dataset: the datasets (`EarthquakeDataset`,
    `DispersionDataset`, `GravimetryDataset`) no longer have a `sigma_D`
    attribute. This entry is therefore the only source of the sigma of a
    registered dataset: an independent field, no longer a proxy.
    """
    dataset: T
    sigma: float = 1.0


class DatasetRegistry(Generic[T]):
    """Set of datasets of the same type (e.g. all `EarthquakeDataset`),
    indexed by name, each with its own `sigma_D` (standard deviation of
    the dataset, used during the inversion to weight the contribution of
    its residuals to the misfit function). The sigma lives here (in
    `DatasetEntry.sigma`), not on the dataset -- see the note on
    `DatasetEntry`.

    It is not instantiated directly by the user: `Forward` creates an
    instance for each type of observable (`forward.earthquakes`,
    `forward.dispersion`, `forward.gravimetry`, and in the future
    `forward.explosions`, ...), passing the "factory" that knows how to
    build an empty dataset of that type (normally already hooked to the
    stations of the `Forward`).

    Parameters
    ----------
    factory : callable
        Function without arguments that returns a new empty dataset of
        the type handled by this registry (e.g.
        `lambda: EarthquakeDataset(stations, velocity_model)`).
    """

    def __init__(self, factory: Callable[[], T]):
        self._factory = factory
        self._entries: Dict[str, DatasetEntry[T]] = {}

    def add(self, name: str, sigma: float) -> T:
        """Creates a new empty dataset, registers it with the name `name`
        and the given sigma, and returns it (ready to be populated,
        e.g. with `.load(...)`).
        """
        if name in self._entries:
            raise ValueError(f"A dataset called {name!r} already exists")
        dataset = self._factory()
        self._entries[name] = DatasetEntry(dataset=dataset, sigma=float(sigma))
        return dataset

    def remove(self, name: str) -> None:
        """Removes the dataset `name` from the registry."""
        try:
            del self._entries[name]
        except KeyError:
            raise KeyError(f"No dataset called {name!r} ({self.names()})")

    def __getitem__(self, name: str) -> T:
        """The dataset registered as `name` (not the entry: only the dataset)."""
        try:
            return self._entries[name].dataset
        except KeyError:
            raise KeyError(f"No dataset called {name!r} ({self.names()})")

    def sigma(self, name: str) -> float:
        """The uncertainty parameter (`sigma_D`) of the dataset `name`."""
        try:
            return self._entries[name].sigma
        except KeyError:
            raise KeyError(f"No dataset called {name!r} ({self.names()})")

    def set_sigma(self, name: str, sigma: float) -> None:
        """Updates the sigma of the dataset `name`."""
        try:
            self._entries[name].sigma = float(sigma)
        except KeyError:
            raise KeyError(f"No dataset called {name!r} ({self.names()})")

    def names(self) -> List[str]:
        return list(self._entries.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[Tuple[str, DatasetEntry[T]]]:
        """Iterates over (name, DatasetEntry(dataset, sigma))."""
        return iter(self._entries.items())

    def __repr__(self):
        return f"DatasetRegistry({len(self)} dataset: {self.names()})"


@dataclass
class HypocenterResult:
    """Result of the localization of a hypocentre (see `locateHypo`)."""
    x: float
    y: float
    z: float
    origin_time: UTCDateTime
    misfit: float
    n_phases: int
    converged: bool
    method: str


class EarthquakeDataset:
    """Collection of earthquakes with their phases (picks) at the known
    stations, with localization of the hypocentres.

    Internally the data remain an `obspy.core.event.Catalog`
    (`self.catalog`): everything ObsPy offers to work on
    events/origins/phases therefore remains directly available. The
    class adds on top: loading from file through the plugin registry of
    `phase_io`, validation of the station names against the
    `StationList`, a convenient tabular extraction (`to_dataframe`) for
    the rest of the `Forward` pipeline, and the localization of the
    hypocentres (`updateTT`, `locateHypo`, `writeHypo`).

    Parameters
    ----------
    stations : StationList
        The known stations, used to validate the station names in the
        loaded picks and as sources for the travel-time tables.
    velocity_model : VelocityModel
        Velocity model associated with this dataset, used by
        `updateTT` to compute the travel times. It is kept only "for
        reference": if the model is modified (e.g. during the
        inversion) or replaced (by reassigning `self.velocity_model`),
        the travel-time tables are NOT updated by themselves -- call
        `updateTT()` explicitly.
    phases : sequence of str
        Phases for which to build the travel-time tables in `updateTT`
        (only 'P' and 'S' are supported: they use Vp and
        Vs = Vp / (Vp/Vs) of the velocity model, respectively).
        Default ('P','S').
    auto_build_tt : bool
        If True (default), calls `updateTT()` once in the constructor,
        as requested: the tables are therefore ready even before loading
        phases with `load()`. Set to False to build the dataset without
        computing the tables immediately (useful for tests, or if you
        want to change `phases`/`stations` first).

    Note on sigma_D [CHANGE]: it is no longer an attribute of this
    class. In the inversion (see `Inversion` in `inversion.py`) it is
    treated as a parameter of the inversion itself (one per registered
    dataset, perturbable like the model parameters), and therefore lives
    in `Forward.earthquakes` (the `DatasetRegistry` this dataset belongs
    to), not here. Consequently `locateHypo` receives `sigma_D` as an
    explicit argument instead of reading it from `self`.
    """

    def __init__(self, stations: StationList, velocity_model,
                 phases: Tuple[str, ...] = ("P", "S"),
                 auto_build_tt: bool = True):
        self.stations = stations
        self.velocity_model = velocity_model
        self.catalog = Catalog()
        self.hypocenters: Dict[int, HypocenterResult] = {}
        # processes for updateTT (one table per process) and for locateHypo
        # on several events (1 = serial, <=0 = all CPUs); set by
        # Forward/Inversion through `n_jobs`
        self.n_jobs: int = 1
        # minimum number of events to parallelize locateHypo: below it, the
        # cost of creating the processes exceeds the gain
        self.locate_parallel_min_events: int = 200
        self._tt_stack: Optional[np.ndarray] = None   # (n_tables, nx, ny, nz)
        self._tt_stack_keys: Dict[Tuple[str, str], int] = {}

        self._tt_phases = tuple(phases)
        self._tt_grid: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._tt_interp: Dict[Tuple[str, str], RegularGridInterpolator] = {}

        if auto_build_tt:
            self.updateTT()

    def load(self, path: str, format: Optional[str] = None,
             warn_unknown_stations: bool = True) -> int:
        """Loads a phase file (in a format registered in
        `phase_io`, explicit or auto-detected) and adds its events
        to the dataset.

        Parameters
        ----------
        path : str
            Path of the file.
        format : str, optional
            Name of the format (see `phase_io.available_formats()`).
            If omitted, it is auto-detected.
        warn_unknown_stations : bool
            If True (default), reports (without interrupting) the picks
            on stations not present in the `StationList`.

        Returns
        -------
        int
            Number of events added.
        """
        new_catalog = read_phase_file(path, format=format)

        if warn_unknown_stations:
            unknown = set()
            for ev in new_catalog:
                for pick in ev.picks:
                    code = pick.waveform_id.station_code
                    if code not in self.stations:
                        unknown.add(code)
            if unknown:
                warnings.warn(
                    f"{path}: picks on {len(unknown)} stations not present "
                    f"in the StationList: {sorted(unknown)}"
                )

        self.catalog.extend(new_catalog)
        return len(new_catalog)

    def __len__(self) -> int:
        return len(self.catalog)

    def to_dataframe(self) -> pd.DataFrame:
        """Flat tabular representation of all the picks, one
        row per (event, station, phase).

        Columns:
        - event_index : index of the event in `self.catalog`
        - origin_time : UTCDateTime of the preferred origin
        - longitude, latitude, depth : hypocentre as per the standard
          ObsPy model (always present, even if not used)
        - x, y, z : hypocentre in the Cartesian system of the
          `VelocityModel`, if the reading plugin provided them
          directly (e.g. `simple_csv`); otherwise `nan` -- the
          conversion from lat/lon/depth to x/y/z (local projection)
          is a later step, deliberately not implemented here yet,
          because it depends on which local projection/origin you use
          for your model.
        - station : station code
        - phase : phase (e.g. 'P', 'S')
        - pick_time : UTCDateTime of the pick
        - travel_time : pick_time - origin_time, in seconds (if
          origin_time is known)
        """
        rows = []
        for i_ev, ev in enumerate(self.catalog):
            origin = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
            origin_time = origin.time if origin is not None else None

            x = y = z = np.nan
            if origin is not None and getattr(origin, "extra", None):
                extra = origin.extra
                if {"x", "y", "z"} <= set(extra.keys()):
                    x = float(extra["x"]["value"])
                    y = float(extra["y"]["value"])
                    z = float(extra["z"]["value"])

            for pick in ev.picks:
                travel_time = (pick.time - origin_time) if origin_time is not None else np.nan
                rows.append({
                    "event_index": i_ev,
                    "origin_time": origin_time,
                    "longitude": getattr(origin, "longitude", np.nan),
                    "latitude": getattr(origin, "latitude", np.nan),
                    "depth": getattr(origin, "depth", np.nan),
                    "x": x, "y": y, "z": z,
                    "station": pick.waveform_id.station_code,
                    "phase": pick.phase_hint,
                    "pick_time": pick.time,
                    "travel_time": travel_time,
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Travel-time tables (station, phase) -> regular grid
    # ------------------------------------------------------------------

    def updateTT(self, phases: Optional[Tuple[str, ...]] = None,
                 order: int = 2, verb: int = 0) -> None:
        """(Re)generates the travel-time tables from each station to each
        point of a regular grid, with spacing equal to the parameter
        `DB` of the associated `velocity_model`, using pyekfmm
        (point-source fast marching, see module `pyekfmm`).

        It exploits the reciprocity of the travel time in an isotropic
        medium (T(station->point) = T(point->station)): the FMM is
        launched with the station as source, so a single call per
        (station, phase) gives the travel time towards any trial
        hypocentre on the grid, which is then needed by `locateHypo`.

        The grid covers the whole horizontal extent of the model
        (xmin..xmax, ymin..ymax) and the depth from 0 to zmax (the
        volume above the topography, where `getVel` returns nan, is
        treated as an obstacle: velocity set to 0, which pyekfmm
        translates into a very large conventional travel time instead
        of an error).
        Inside a cell, the time is then interpolated linearly
        (`scipy.interpolate.RegularGridInterpolator`), since pyekfmm
        returns only the nodal values of the grid.

        Parameters
        ----------
        phases : sequence of str, optional
            Phases to (re)compute (subset of those passed to the
            constructor). If omitted, recomputes all the phases of the
            constructor (`self._tt_phases`).
        order, verb :
            Passed directly to `pyekfmm.eikonal` (accuracy order of the
            FMM scheme, verbosity level).
        """
        _require_pyekfmm()
        vm = self.velocity_model
        db = float(vm.DB)

        # [FIX] explicit check that all the stations fall inside
        # Xvol/Yvol: if a station is outside the horizontal domain of the
        # model, the source passed to pyekfmm.eikonal is entirely
        # outside the grid (not only in z, see the fix below for that
        # case) and the travel-time table for that station is
        # invalid EVERYWHERE (not at an isolated point): a typical symptom
        # is that the grid search of `locateHypo` finds NO
        # point reachable from all the phases of the event, because the
        # "out-of-domain" station is invalid everywhere, not only at the edges.
        # Previously it failed many steps later (in locateHypo) with an
        # unclear error; here the real cause is reported immediately.
        out_of_domain = [
            st.name for st in self.stations
            if not (vm.xmin <= st.x <= vm.xmax and vm.ymin <= st.y <= vm.ymax)
        ]
        if out_of_domain:
            raise ValueError(
                f"updateTT: {len(out_of_domain)} station(s) outside the horizontal "
                f"domain of the model (Xvol=[{vm.xmin},{vm.xmax}], "
                f"Yvol=[{vm.ymin},{vm.ymax}]): {out_of_domain}. The travel-time tables "
                "for these stations would be invalid everywhere. "
                "Widen Xvol/Yvol, move the projection reference point, "
                "or exclude these stations."
            )

        # [FIX] the grid of the travel-time tables always started from
        # z=0 (np.arange(0.0, vm.zmax+db/2, db)): correct for flat
        # terrain (z=0 at the surface), but with real topography and stations
        # placed exactly at ground elevation (negative z for
        # a station above the z=0 level, see the author's request not to use the
        # fictitious z any more) a station at altitude could have
        # z < 0, i.e. OUTSIDE the grid on which the fast marching is launched
        # (`az=[z_axis[0], db, nz]` starts from 0.0): the pyekfmm source
        # was outside the computed volume, producing invalid travel
        # times (>= _TT_UNREACHABLE -> NaN) over a large part of the domain
        # for that station, then propagated up to `locateHypo` (see there the
        # explicit check added for this). The grid now extends upward
        # (negative z) to cover both the highest point of the topography in
        # the domain (`vm.min_topo_z()`) and the highest station, so
        # the source is always inside the grid whatever the real elevation
        # of the station.
        z_top = min(0.0, vm.min_topo_z(),
                    *(float(st.z) for st in self.stations)) if self.stations else min(0.0, vm.min_topo_z())
        # +1 cell of margin: pyekfmm requires the source not to be
        # exactly on the edge of the grid (neighbouring cells are needed in
        # every direction to initialize the fast marching scheme);
        # verified empirically -- without the margin, a source exactly on
        # the highest node of the grid produces invalid travel times
        # (>= _TT_UNREACHABLE) everywhere.
        n_above = int(np.ceil((0.0 - z_top) / db)) + 1 if z_top < 0.0 else 0
        z_start = -n_above * db

        x_axis = np.arange(vm.xmin, vm.xmax + db / 2, db)
        y_axis = np.arange(vm.ymin, vm.ymax + db / 2, db)
        z_axis = np.arange(z_start, vm.zmax + db / 2, db)
        nx, ny, nz = x_axis.size, y_axis.size, z_axis.size

        Xg, Yg, Zg = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
        vp, vpvs = vm.getVel(Xg, Yg, Zg)
        vs = vp / vpvs
        vel_by_phase = {"P": vp, "S": vs}

        phases_to_build = tuple(phases) if phases is not None else self._tt_phases
        unknown = set(phases_to_build) - set(vel_by_phase)
        if unknown:
            raise ValueError(f"Phases not supported in updateTT: {unknown} (only 'P','S')")

        self._tt_grid = (x_axis, y_axis, z_axis)

        # [FIX] stations for which the tables are really needed: with an
        # already loaded catalogue, only those that have at least one pick
        # (in an island-scale case: ~10 seismic stations instead of all
        # 61, including the 50 gravimetry ones, which do not record phases). Each
        # table costs a complete fast marching and at every forward
        # of the inversion (every partial derivative!) these are all recomputed:
        # this saves ~6x in time and memory. If the
        # catalogue is empty (e.g. constructor, or generation of synthetic
        # data in forward_run) they are built for all the stations
        # as before. After loading new picks on other stations it is enough
        # to call updateTT() again (as already required elsewhere).
        picked = set()
        for ev in self.catalog:
            for pk in ev.picks:
                picked.add(pk.waveform_id.station_code)
        stations_to_build = [st for st in self.stations
                             if not picked or st.name in picked]
        # tables of stations no longer needed (e.g. catalogue changed)
        for key in [k for k in self._tt_interp
                    if k[1] in phases_to_build and k[0] not in
                    {st.name for st in stations_to_build}]:
            del self._tt_interp[key]

        # [FIX] pyekfmm.eikonal (v0.0.9) leaks a reference to the input
        # velocity array at EVERY call (C extension `eikonalc`:
        # the refcount of the input grows by 1 per call, verified with
        # sys.getrefcount), and the python wrapper creates a new copy of it
        # each time (`flatten().astype('float32')`): ~2.7 MB lost per
        # call at this grid, never freed. With ~120 tables per
        # forward and tens of forwards per linearized step the memory
        # rose to many GB until the system killed the process
        # ("Killed", code 137) after the first linearized step,
        # before the Monte Carlo chain could start. The C extension is
        # therefore called directly, ALWAYS passing the same flat
        # array (one per phase, reused for all the stations): the
        # lost reference is always to the same object, so the
        # memory does not grow. If the extension cannot be imported (other
        # version of pyekfmm) it falls back to the official wrapper.
        try:
            from eikonalc import eikonalc_oneshot as _eik_oneshot
        except ImportError:  # pragma: no cover
            _eik_oneshot = None

        # above the topography (nan) / outside the domain -> obstacle (v=0)
        # (Fortran order: the flat view `vel_flat` shares the
        # memory, so the local modifications below are visible there too).
        # A single flat array per phase, reused for all the stations
        # (see the note on the pyekfmm memory above).
        vel_clean_by_phase = {}
        vel_flat_by_phase = {}
        for phase in phases_to_build:
            vel = vel_by_phase[phase]
            vc = np.asfortranarray(np.where(np.isnan(vel), 0.0, vel).astype("float32"))
            vel_clean_by_phase[phase] = vc
            vel_flat_by_phase[phase] = vc.reshape(-1, order="F")

        def compute_table(task):
            """Travel-time table for a (phase, station) pair.
            The tables are independent of each other, so they can be
            computed in parallel (`parallel.pmap`): each worker operates on a
            copy-on-write copy of `vel_clean` (the local patch below modifies
            the array and then restores it). Returns the (nx,ny,nz) array
            of the times, with nan where not reachable."""
            phase, station = task
            vel_clean = vel_clean_by_phase[phase]
            vel_flat = vel_flat_by_phase[phase]
            src = np.array([station.x, station.y, station.z], dtype=float)

            # [FIX] the station is placed on the TRUE topography
            # (finely interpolated, see adjust_stations_to_topography),
            # but the FMM grid node (step DB, typically much
            # coarser than the topography resolution) closest to it can fall
            # at a point where the local ground is significantly lower (e.g. a
            # steep slope/ravine next to a station on a ridge):
            # in that case that node turns out to be "above the LOCAL topography
            # of the node" (obstacle, v=0) even though the station itself is
            # perfectly valid. The pyekfmm source would thus fall
            # isolated in a cell/zone of zero velocity, and the
            # fast marching cannot propagate from there: the travel
            # time turns out invalid (>= _TT_UNREACHABLE) over
            # the WHOLE domain for that (station, phase), not only
            # locally (observed symptom: even the time towards the
            # station itself was NaN). A small neighbourhood of 1 cell
            # around the nearest node is therefore "dug out",
            # assigning to it the REAL velocity at the exact position
            # of the station (already guaranteed finite, verified right
            # below), so the source always has a valid
            # starting point for the fast marching. Outside this
            # small neighbourhood, the obstacle remains the true one
            # (no change to the physics of the model elsewhere).
            ix = int(np.clip(round((station.x - x_axis[0]) / db), 0, nx - 1))
            iy = int(np.clip(round((station.y - y_axis[0]) / db), 0, ny - 1))
            iz = int(np.clip(round((station.z - z_axis[0]) / db), 0, nz - 1))

            patch_slice = None
            if vel_clean[ix, iy, iz] <= 0.0:
                vp_src, vpvs_src = vm.getVel(
                    np.array([station.x]), np.array([station.y]), np.array([station.z])
                )
                v_src = float(vp_src[0]) if phase == "P" else float(vp_src[0] / vpvs_src[0])
                if not np.isfinite(v_src):
                    raise RuntimeError(
                        f"updateTT: station {station.name!r} does not have a "
                        f"valid velocity at its exact position "
                        f"(phase {phase!r}): check its position "
                        "with respect to the model/topography."
                    )
                i0, i1 = max(0, ix - 1), min(nx, ix + 2)
                j0, j1 = max(0, iy - 1), min(ny, iy + 2)
                k0, k1 = max(0, iz - 1), min(nz, iz + 2)
                patch_slice = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
                saved_block = vel_clean[patch_slice].copy()
                vel_clean[patch_slice] = v_src   # in-place, restored below

            if _eik_oneshot is not None:
                times_flat = _eik_oneshot(
                    vel_flat, float(src[0]), float(src[1]), float(src[2]),
                    float(x_axis[0]), float(y_axis[0]), float(z_axis[0]),
                    db, db, db, nx, ny, nz, order,
                )
            else:  # pragma: no cover
                times_flat = _pyekfmm.eikonal(
                    vel_clean, src,
                    ax=[float(x_axis[0]), db, nx],
                    ay=[float(y_axis[0]), db, ny],
                    az=[float(z_axis[0]), db, nz],
                    order=order, verb=verb,
                )
            if patch_slice is not None:
                vel_clean[patch_slice] = saved_block
            times = np.asarray(times_flat, dtype=float).reshape((nx, ny, nz), order="F")
            times[times >= _TT_UNREACHABLE] = np.nan
            return times

        tasks = [(phase, station) for phase in phases_to_build
                 for station in stations_to_build]
        tables = pmap(compute_table, tasks, self.n_jobs)
        for (phase, station), times in zip(tasks, tables):
            self._tt_interp[(station.name, phase)] = RegularGridInterpolator(
                (x_axis, y_axis, z_axis), times,
                method="linear", bounds_error=False, fill_value=np.nan,
            )

    def travel_time(self, station_name: str, phase: str, x: float, y: float, z: float) -> float:
        """Travel time (s), interpolated from the table
        (`station_name`, `phase`) generated by `updateTT`, at the point
        (x, y, z). Returns `nan` if the point is outside the grid
        or not reachable (above the topography).
        """
        key = (station_name, phase)
        if key not in self._tt_interp:
            raise KeyError(
                f"No travel-time table for (station={station_name!r}, "
                f"phase={phase!r}). Available tables: {sorted(self._tt_interp)}. "
                "Call updateTT() again with the requested phase."
            )
        pt = np.array([[x, y, z]], dtype=float)
        return float(self._tt_interp[key](pt)[0])

    # ------------------------------------------------------------------
    # Localization of the hypocentres
    # ------------------------------------------------------------------

    def _event_picks(self, event) -> List[Tuple[str, str, UTCDateTime, float]]:
        """(station, phase, observed arrival time, sigma_i) for
        each pick of an event. sigma_i is read from
        `pick.time_errors.uncertainty` if present, otherwise it is 1.0.
        """
        rows = []
        for pick in event.picks:
            sigma_i = 1.0
            if pick.time_errors is not None and pick.time_errors.uncertainty is not None:
                sigma_i = float(pick.time_errors.uncertainty)
            rows.append((pick.waveform_id.station_code, pick.phase_hint, pick.time, sigma_i))
        return rows

    def locateHypo(self, event_index: Optional[int] = None,
                   sigma_D: float = 1.0,
                   initial: Union[str, Tuple[float, float, float]] = "station",
                   method: str = "L-BFGS-B",
                   grid_search_step: Optional[float] = None,
                   bounds: Optional[List[Tuple[float, float]]] = None,
                   minimize_kwargs: Optional[dict] = None
                   ) -> Union[HypocenterResult, Dict[int, HypocenterResult]]:
        """Locates the hypocentre (x, y, z) and the origin time of one or
        all the events of the dataset.

        For each hypocentre, minimizes the misfit function on the
        differences of travel time between pairs of phases (thus
        eliminating the dependence on the origin time during the search
        of the position):

            M(x,y,z) = (1/sigma_D) * sum_{i<j} [
                (t_i^obs - t_j^obs) - (t_i^calc(x,y,z) - t_j^calc(x,y,z))
            ]^2 / sigma_ij^2

        with sigma_ij = sqrt(sigma_i^2 + sigma_j^2), sigma_i the
        uncertainty of pick i (from `pick.time_errors.uncertainty`,
        default 1.0), and t_i^calc read from the tables of `updateTT`
        (which therefore requires the observed phases to have a
        corresponding table).

        Once the hypocentre is found, the origin time is computed by
        least squares:

            t0 = eta^-1 * sum_i (t_i^obs - t_i^calc) / sigma_i^2,
            eta = sum_i sigma_i^-2

        The resulting origin (hypocentre + origin time) is added as the
        new preferred origin of the event in the catalogue, so
        `to_dataframe()` sees it automatically.

        Note on convergence and network geometry: as in any
        hypocentral location, with a network of only surface
        stations (z=0) and few phases (in particular only P, without
        any S) the depth is weakly constrained and can
        trade off with the origin time/the horizontal position,
        creating shallow local minima in which 'L-BFGS-B' can
        stop while reporting convergence. Including the S phases where
        available, using stations at different elevations, and/or starting from
        `initial='grid_search'` (more expensive but explores the whole
        volume) mitigates the problem: it is not a limitation of the
        implementation but of the physics of the location problem itself.

        Parameters
        ----------
        event_index : int, optional
            Index of the event to locate (position in
            `self.catalog`). If omitted, locates ALL the events of the
            dataset and returns a dict {event_index: HypocenterResult}.
        sigma_D : float
            Standard deviation of the dataset (see the misfit equation
            above). [CHANGE] It is no longer an attribute of
            `EarthquakeDataset` (see the note in the class docstring):
            it must be passed explicitly here. Whoever uses the class
            inside an `Inversion` receives this value from the
            `DatasetRegistry` (`forward.earthquakes.sigma(name)`); for
            standalone use, the default 1.0 reproduces the previous
            behaviour, everything else being equal.
        initial : 'station', 'grid_search', or (x0, y0, z0)
            Initial hypocentre:
              - 'station' (default): horizontal coordinates of the first
                station that recorded a phase, depth =
                zmax/2 of the associated velocity model.
              - 'grid_search': preliminary search on a coarse-mesh grid
                (step `grid_search_step`, default 4*DB), the point of
                minimum misfit is chosen. If NO point of this grid is
                reachable from all the phases of the event (it can
                happen by pure alignment, with complex topography, even
                if valid points exist at finer resolution), it is
                automatically retried once on the native grid of the
                travel-time tables (step DB, already computed by
                `updateTT`, no additional FMM cost): only if this also
                fails is a `RuntimeError` raised.
              - an explicit triple (x0, y0, z0).
        method : str
            Algorithm of `scipy.optimize.minimize`. Default 'L-BFGS-B':
            quasi-Newton, takes the gradient into account (here computed
            by finite differences, cheap because based on precomputed
            tables) without being as sensitive to small local
            roughness as a pure gradient method. Any other method
            supported by `minimize` can be passed (e.g.
            'Nelder-Mead' if the gradient is not to be used).
        bounds : list of (min, max), optional
            Limits for (x, y, z); default the limits of the velocity
            model (xmin/xmax, ymin/ymax, 0/zmax).
        minimize_kwargs : dict, optional
            Additional arguments passed to `scipy.optimize.minimize`.

        Returns
        -------
        HypocenterResult, or dict[int, HypocenterResult] if `event_index` is None.
        """
        kw = dict(sigma_D=sigma_D, initial=initial, method=method,
                  grid_search_step=grid_search_step, bounds=bounds,
                  minimize_kwargs=minimize_kwargs)
        if event_index is None:
            n_ev = len(self.catalog)
            self._ensure_tt_stack()   # before the fork: the workers inherit it
            if n_ev >= self.locate_parallel_min_events and effective_n_jobs(self.n_jobs) > 1:
                # One contiguous block of events per process. The workers
                # only read the tables (shared copy-on-write: memory
                # does not grow) and return ONLY the small
                # HypocenterResult; the catalogue and `self.hypocenters` are
                # updated here, in the main process.
                n_blk = min(effective_n_jobs(self.n_jobs) * 4, n_ev)
                blocks = [list(b) for b in np.array_split(np.arange(n_ev), n_blk) if len(b)]
                out = pmap(lambda blk: [self._locate_event(int(i), **kw) for i in blk],
                           blocks, self.n_jobs)
                results = {int(i): r for blk, res in zip(blocks, out)
                           for i, r in zip(blk, res)}
            else:
                results = {i: self._locate_event(i, **kw) for i in range(n_ev)}
            for i in range(n_ev):
                self.hypocenters[i] = results[i]
                self._update_event_origin(self.catalog[i], results[i])
            return results

        result = self._locate_event(event_index, **kw)
        self.hypocenters[event_index] = result
        self._update_event_origin(self.catalog[event_index], result)
        return result

    # ------------------------------------------------------------------
    # Fast trilinear interpolation on the travel-time tables
    # ------------------------------------------------------------------

    def _ensure_tt_stack(self) -> None:
        """Stacks all the tables of `_tt_interp` into a single 4D array
        (n_tables, nx, ny, nz) and recreates the interpolators on views of
        it (scipy does not copy: no additional memory, the original arrays
        are freed). It is needed to evaluate in a single vectorized operation the
        times of all the phases of an event at a trial hypocentre
        (see `_locate_event`), instead of one call to
        `RegularGridInterpolator` per phase (~100x slower). It
        rebuilds itself if `updateTT` has replaced the tables."""
        keys = list(self._tt_interp)
        st = self._tt_stack
        if (st is not None and len(keys) == len(self._tt_stack_keys)
                and all(k in self._tt_stack_keys
                        and self._tt_interp[k].values.base is st for k in keys)):
            return
        if not keys:
            self._tt_stack = None
            self._tt_stack_keys = {}
            return
        st = np.stack([np.asarray(self._tt_interp[k].values, dtype=float) for k in keys])
        self._tt_stack = st
        self._tt_stack_keys = {k: i for i, k in enumerate(keys)}
        for i, k in enumerate(keys):
            self._tt_interp[k] = RegularGridInterpolator(
                tuple(self._tt_grid), st[i], method="linear",
                bounds_error=False, fill_value=np.nan)

    def _locate_event(self, event_index: int, sigma_D: float, initial, method: str,
                      grid_search_step, bounds, minimize_kwargs) -> HypocenterResult:
        """Locates a single event and returns the `HypocenterResult`
        WITHOUT modifying the catalogue or `self.hypocenters` (that is done by
        `locateHypo`): so it can run in a worker. See `locateHypo`
        for the parameters and the method."""
        event = self.catalog[event_index]
        rows = self._event_picks(event)
        if len(rows) < 2:
            raise ValueError(
                f"Event {event_index}: at least 2 phases are needed for the "
                f"double-difference location (found {len(rows)})"
            )

        stations_ph = [(s, p) for s, p, _, _ in rows]
        missing = [sp for sp in stations_ph if sp not in self._tt_interp]
        if missing:
            raise KeyError(
                f"Event {event_index}: missing travel-time tables for "
                f"{missing}. Call updateTT() again with the corresponding phases."
            )

        t_obs = np.array([t.timestamp for _, _, t, _ in rows])
        sigma_i = np.array([sig for *_, sig in rows])
        n = len(rows)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        dt_obs = np.array([t_obs[i] - t_obs[j] for i, j in pairs])
        sigma_ij2 = np.array([sigma_i[i] ** 2 + sigma_i[j] ** 2 for i, j in pairs])

        self._ensure_tt_stack()
        stack = self._tt_stack
        sp_idx = np.array([self._tt_stack_keys[sp] for sp in stations_ph])
        gx, gy, gz = self._tt_grid
        nx_, ny_, nz_ = len(gx), len(gy), len(gz)
        _corner = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])

        def calc_times(x: float, y: float, z: float) -> np.ndarray:
            """Times of all the phases of the event at the point (x,y,z):
            trilinear interpolation identical to that of
            `RegularGridInterpolator` (nan outside the grid; a nan corner
            makes the result nan), but with indices and weights computed
            only once for all the phases."""
            if not (gx[0] <= x <= gx[-1] and gy[0] <= y <= gy[-1] and gz[0] <= z <= gz[-1]):
                return np.full(sp_idx.size, np.nan)
            i = min(max(int(np.searchsorted(gx, x, side="right")) - 1, 0), nx_ - 2)
            j = min(max(int(np.searchsorted(gy, y, side="right")) - 1, 0), ny_ - 2)
            k = min(max(int(np.searchsorted(gz, z, side="right")) - 1, 0), nz_ - 2)
            fx = (x - gx[i]) / (gx[i + 1] - gx[i])
            fy = (y - gy[j]) / (gy[j + 1] - gy[j])
            fz = (z - gz[k]) / (gz[k + 1] - gz[k])
            wx = (1.0 - fx, fx); wy = (1.0 - fy, fy); wz = (1.0 - fz, fz)
            vals = np.zeros(sp_idx.size)
            for a, b, c in _corner:
                vals += (wx[a] * wy[b] * wz[c]) * stack[sp_idx, i + a, j + b, k + c]
            return vals

        def misfit(v: np.ndarray) -> float:
            t_calc = calc_times(*v)
            if np.any(np.isnan(t_calc)):
                return 1.0e12  # trial hypocentre not reachable from a phase
            dt_calc = np.array([t_calc[i] - t_calc[j] for i, j in pairs])
            resid = dt_obs - dt_calc
            return float(np.sum(resid ** 2 / sigma_ij2) / sigma_D)

        def misfit_grid(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
            """Like `misfit`, but vectorized over a whole set (M,)
            of trial hypocentres (used by initial='grid_search': a
            single interpolation per (station, phase) over all the points
            of the grid, instead of M separate scalar calls).
            """
            pts = np.column_stack([xx, yy, zz])
            t_calc = np.column_stack([
                self._tt_interp[sp](pts) for sp in stations_ph
            ])  # (M, n_picks)
            m_out = np.full(xx.shape, 1.0e12)
            valid = ~np.any(np.isnan(t_calc), axis=1)
            if np.any(valid):
                dt_calc = np.stack(
                    [t_calc[valid, i] - t_calc[valid, j] for i, j in pairs], axis=1
                )  # (M_valid, n_pairs)
                resid = dt_obs[None, :] - dt_calc
                m_out[valid] = np.sum(resid ** 2 / sigma_ij2[None, :], axis=1) / sigma_D
            return m_out

        def _grid_search_x0() -> np.ndarray:
            step = grid_search_step if grid_search_step is not None else 4.0 * vm.DB
            xs = np.arange(vm.xmin, vm.xmax + step / 2, step)
            ys = np.arange(vm.ymin, vm.ymax + step / 2, step)
            zs = np.arange(0.0, vm.zmax + step / 2, step)
            Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
            m_grid = misfit_grid(Xg.ravel(), Yg.ravel(), Zg.ravel())
            i_best = int(np.argmin(m_grid))
            if m_grid.ravel()[i_best] >= 1.0e12:
                # [FIX] a wide-step search grid (default 4*DB)
                # can MISS, by pure alignment, a narrow valid zone
                # (e.g. a corridor free of topographic obstacles visible
                # from all the stations of the event, but thinner than the
                # step used), even when valid points exist: in that
                # case "no point reachable on THIS grid" does not
                # mean "no point reachable in the domain". Before
                # giving up, it is retried once on the NATIVE grid
                # of the travel-time tables (step DB, the same one
                # already computed by updateTT: no additional FMM cost,
                # only interpolation), the finest resolution available.
                x_axis, y_axis, z_axis = self._tt_grid
                Xf, Yf, Zf = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
                m_fine = misfit_grid(Xf.ravel(), Yf.ravel(), Zf.ravel())
                i_fine = int(np.argmin(m_fine))
                if m_fine.ravel()[i_fine] >= 1.0e12:
                    raise RuntimeError(
                        f"Event {event_index}: no point is reachable from "
                        f"all the phases {stations_ph}, neither on the search grid "
                        f"(step={step}) nor on the native grid of the "
                        f"travel-time tables (step={float(vm.DB)}, the "
                        "finest available). Check the travel-time tables "
                        "(updateTT) and the station/model geometry for this "
                        "event: it is likely that no point of the domain is "
                        "in direct line of sight from ALL these stations together "
                        "(e.g. ridges/reliefs shadowing different stations "
                        "from different sides), not a problem of grid "
                        "resolution."
                    )
                return np.array([Xf.ravel()[i_fine], Yf.ravel()[i_fine], Zf.ravel()[i_fine]])
            return np.array([Xg.ravel()[i_best], Yg.ravel()[i_best], Zg.ravel()[i_best]])

        vm = self.velocity_model
        if isinstance(initial, str):
            if initial == "station":
                first_station = self.stations[stations_ph[0][0]]
                x0 = np.array([first_station.x, first_station.y, vm.zmax / 2.0])
                if misfit(x0) >= 1.0e12:
                    # [FIX] the "naive" starting point (horizontal position of the
                    # first station, depth = zmax/2) is not necessarily
                    # reachable from ALL the phases of the event (e.g. because of
                    # the topography/local geometry): if the misfit there
                    # is the sentinel value 1e12 (at least one phase with NaN
                    # travel time), the finite-difference gradient
                    # used by 'L-BFGS-B' is flat from the first step
                    # and the optimizer stays stuck exactly on x0 without
                    # moving, then producing the same final NaN (see the
                    # explicit check further below). Instead of leaving it
                    # stuck, it automatically falls back to a grid search
                    # (like 'grid_search') to find a valid starting
                    # point from which the gradient step can
                    # actually move.
                    x0 = _grid_search_x0()
            elif initial == "grid_search":
                x0 = _grid_search_x0()
            else:
                raise ValueError(
                    f"initial={initial!r} not valid: use 'station', "
                    "'grid_search', or a triple (x0,y0,z0)"
                )
        else:
            x0 = np.asarray(initial, dtype=float)

        if bounds is None:
            bounds = [(vm.xmin, vm.xmax), (vm.ymin, vm.ymax), (0.0, vm.zmax)]

        res = minimize(misfit, x0, method=method, bounds=bounds,
                        **(minimize_kwargs or {}))
        x_hat, y_hat, z_hat = res.x

        t_calc = calc_times(x_hat, y_hat, z_hat)
        if np.any(np.isnan(t_calc)):
            # [FIX] the hypocentre found by the optimizer is outside the
            # coverage of one or more travel-time tables (the
            # RegularGridInterpolator of updateTT have bounds_error=False,
            # fill_value=np.nan: they do not raise an exception, they silently
            # return NaN). Without this check, the NaN
            # propagated up to t0 = np.sum(...)/eta and UTCDateTime(nan)
            # failed with a cryptic and misleading TypeError ("'float'
            # object cannot be interpreted as an integer", from inside
            # obspy) far from the real cause. 'misfit()' already had
            # this check (it returns 1e12 for a point not reachable
            # from a phase, so the optimizer avoids it), but only during
            # the search: if the final optimum returned by `minimize` falls
            # anyway in an uncovered zone (e.g. at the margins of the domain,
            # where the sampling step of updateTT may not
            # reach exactly xmax/ymax/zmax), the final value
            # was no longer checked. Here a clear error is raised with
            # the context to diagnose the cause (typically: bounds
            # wider than the real coverage of the tables, or an event/
            # station whose geometry leads the search to the edges of the
            # domain).
            bad = [sp for sp, t in zip(stations_ph, t_calc) if np.isnan(t)]
            raise RuntimeError(
                f"Event {event_index}: the optimized hypocentre "
                f"(x={x_hat:.1f}, y={y_hat:.1f}, z={z_hat:.1f}) is not "
                f"reachable (NaN travel time) for the phases "
                f"{bad} -- probably outside the coverage of the "
                f"travel-time table computed by updateTT() (edge "
                f"of the domain, or bounds wider than the grid). "
                f"Try initial='grid_search', narrow 'bounds', or "
                f"check that DB/DSH/DSV cover the whole Xvol/Yvol/Zvol."
            )
        eta = np.sum(1.0 / sigma_i ** 2)
        t0 = np.sum((t_obs - t_calc) / sigma_i ** 2) / eta

        result = HypocenterResult(
            x=float(x_hat), y=float(y_hat), z=float(z_hat),
            origin_time=UTCDateTime(float(t0)), misfit=float(res.fun),
            n_phases=n, converged=bool(res.success), method=method,
        )
        return result

    def _update_event_origin(self, event, result: HypocenterResult) -> None:
        """Adds a new origin (the hypocentre just located) and
        sets it as preferred, so `to_dataframe()` uses it
        automatically. The previous origins (e.g. a known starting
        position, if present in the original phase file)
        remain in the `event.origins` list, they are not deleted.
        """
        origin = Origin(
            time=result.origin_time,
            longitude=0.0, latitude=0.0, depth=result.z,
        )
        origin.extra = {
            "x": {"value": result.x, "namespace": "forward"},
            "y": {"value": result.y, "namespace": "forward"},
            "z": {"value": result.z, "namespace": "forward"},
        }
        event.origins.append(origin)
        event.preferred_origin_id = origin.resource_id

    def writeHypo(self, path: str, format: str = "csv") -> None:
        """Writes the located hypocentres (see `locateHypo`) to a file.

        Parameters
        ----------
        path : str
            Path of the output file.
        format : str
            - 'csv' (default): own tabular format, one row per
              located event, columns: event_index, origin_time
              (ISO8601), x, y, z, misfit, n_phases, converged.
            - 'nlloc_hyp': NonLinLoc Hypocenter-Phase format (NLLOC_HYP),
              the same that NonLinLoc writes after a location.
              ObsPy can READ this format (`read_nlloc_hyp`) but not
              write it: here it is generated "by hand" following exactly
              the structure required by the ObsPy parser (see
              `_nlloc_hyp_block`), so the file can be read back with
              `obspy.read_events(path, format='NLLOC_HYP')`. All the
              located events go into a single file (NonLinLoc
              supports several NLLOC/END_NLLOC blocks per file, as in the
              typical concatenated "sum" files). The Cartesian coordinates
              (x, y) are converted to lon/lat for the GEOGRAPHIC line
              through `self.stations.unproject` (the same local projection
              used to read the stations, see `stations.py`).
            - any other value is passed directly to
              `obspy.core.event.Catalog.write` (e.g. 'QUAKEML'), which
              writes the whole catalogue (phases + origins, including the
              located ones) in the requested ObsPy format.
        """
        fmt = format.lower()
        if fmt in ("csv", "simple_csv"):
            with open(path, "w", newline="") as f:
                writer = _csv.writer(f)
                writer.writerow(["event_index", "origin_time", "x", "y", "z",
                                  "misfit", "n_phases", "converged"])
                for idx, r in sorted(self.hypocenters.items()):
                    writer.writerow([idx, r.origin_time.isoformat(), r.x, r.y, r.z,
                                      r.misfit, r.n_phases, r.converged])
        elif fmt in ("nlloc_hyp", "nonlinloc", "nlloc"):
            blocks = []
            for idx, r in sorted(self.hypocenters.items()):
                event = self.catalog[idx]
                rows = self._event_picks(event)
                blocks.append(_nlloc_hyp_block(idx, r, rows, self.stations))
            with open(path, "w") as f:
                f.write("\n".join(blocks))
        else:
            self.catalog.write(path, format=format)

    def __repr__(self):
        return (f"EarthquakeDataset({len(self.catalog)} events, "
                f"{len(self.hypocenters)} located, "
                f"{len(self.stations)} known stations)")


# =============================================================================
# DispersionDataset: dispersion curves (surface waves) between pairs
# of stations.
# =============================================================================
#
# [ASSUMPTION] The input CSV has the header
#     sta1,sta2,freq,ray_group,ray_group_unc,love_group,love_group_unc
# "sta1" and "sta2" are interpreted as the CODES of the two stations
# of the pair (to be matched with the names in `StationList`), not
# numerical coordinates -- it is the only reading compatible with a
# `StationList` already defined elsewhere (as for `sta1`/`sta2` in a
# typical ambient-noise cross-correlation dataset). The order
# of sta1/sta2 is irrelevant (the phenomenon is isotropic: the travel
# time from A to B is equal to that from B to A).
# One of the two pairs (ray_group, ray_group_unc) or (love_group,
# love_group_unc) may be missing for a given row (empty cell/NaN in the
# CSV): it is kept as NaN in `self.data`, without discarding the row
# (the other observable of the same row remains valid).
#
# [ASSUMPTION] Units of measurement: consistently with the rest of the
# package (`VelocityModel`), distances are in metres, velocities
# in m/s. The density (see the generalization of `VelocityModel` to
# include it) is assumed to be in kg/m^3. `disba` (like the surf96 format
# it is inspired by) wants instead km, km/s, g/cm^3: the conversions are
# done internally, so that the API of `DispersionDataset` remains
# in the same units as the rest of the package.


@contextlib.contextmanager
def _quiet():
    """Silences stdout/stderr (also at file-descriptor level, hence
    also the `print` of numba-compiled code), warnings and logging
    during the calls to `disba`: when the root search fails
    (e.g. no fundamental mode at a given period) a message is printed
    for each cell and period, flooding the screen. The outcome is
    handled by the caller (nan) and summarized in a single warning by
    `_warn_uncomputable`."""
    import io, logging, os, sys, warnings
    try:
        import ctypes
        libc = ctypes.CDLL(None)
    except Exception:  # pragma: no cover
        libc = None

    def flush_all():
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        if libc is not None:
            try:
                libc.fflush(None)
            except Exception:
                pass

    flush_all()
    saved = []
    devnull = None
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        for fd in (1, 2):
            saved.append((fd, os.dup(fd)))
            os.dup2(devnull, fd)
    except OSError:  # pragma: no cover
        pass
    prev = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(prev)
        flush_all()  # dump the still-full C buffer to /dev/null
        for fd, dup in saved:
            os.dup2(dup, fd)
            os.close(dup)
        if devnull is not None:
            os.close(devnull)


def _cell_layered_model(velocity_model, x: float, y: float
                         ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """1D layered profile below the point (x, y), sampled from the
    local topography down to `zmax` with step `velocity_model.DSV`,
    ready for `disba` (units km / km/s / g/cm^3).

    Each block has thickness DSV (except for the exact edges at the
    interfaces of the model layers, see below; the last is a half-space,
    thickness 0), with Vp, Vs and density sampled at the midpoint of the
    block (standard "blocky" approximation for plane-layered dispersion
    problems). Returns None if the point is outside the model
    domain (topography not defined there).

    Returns
    -------
    (thickness_km, vp_km_s, vs_km_s, rho_g_cm3) or None.
    """
    topz = velocity_model.getTopography(x, y)
    if not np.isfinite(topz):
        return None
    zmax = velocity_model.zmax
    dsv = float(velocity_model.DSV)

    z_edges = np.arange(topz, zmax + dsv / 2.0, dsv)
    if z_edges.size < 2:
        z_edges = np.array([topz, zmax])
    if z_edges[-1] < zmax:
        z_edges = np.append(z_edges, zmax)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])

    vp, vpvs = velocity_model.getVel(
        np.full_like(z_mid, x), np.full_like(z_mid, y), z_mid
    )
    vs = vp / vpvs
    rho = velocity_model.getDensity(
        np.full_like(z_mid, x), np.full_like(z_mid, y), z_mid
    )
    if np.any(~np.isfinite(vp)) or np.any(~np.isfinite(rho)):
        return None

    thickness = np.diff(z_edges)
    # final half-space: zero thickness, properties = last sampled layer
    thickness = np.append(thickness, 0.0)
    vp = np.append(vp, vp[-1])
    vs = np.append(vs, vs[-1])
    rho = np.append(rho, rho[-1])

    return (thickness / 1000.0, vp / 1000.0, vs / 1000.0, rho / 1000.0)


class DispersionDataset:
    """Dispersion curves (group velocity of surface waves,
    Rayleigh and Love) measured between pairs of stations, with
    computation of the predicted travel time given a `VelocityModel`.

    Analogous to `EarthquakeDataset` in the general setup: a dataset
    `sigma_D`, a reference `velocity_model` (kept "for reference", not
    auto-synchronized: after modifying or replacing it call
    `updateGroupVelocityMaps()` explicitly), data loading from file and a
    `travel_time` method analogous to that of `EarthquakeDataset`.

    The forward algorithm (see `updateGroupVelocityMaps` and
    `travel_time`):
      1. The model is divided into horizontal cells, spaced by
         `velocity_model.DSH`; in each one, a layered vertical profile
         with step `velocity_model.DSV`.
      2. For each cell, the group velocity (Rayleigh and Love)
         is computed with `disba`, on a log-spaced period axis
         between the minimum and maximum period present in the dataset
         (`freq` -> `1/freq`), so that it can then be correctly
         interpolated at any observed frequency.
      3. The result is an (x, y) map of group velocity for each
         period.
      4. The travel time between two stations, at a given
         frequency, is obtained with a shortest path (Dijkstra) on a
         graph whose nodes are the cells of the horizontal grid and
         whose edges weigh (distance between adjacent cells) / (mean
         group velocity of the two nodes, at the requested frequency).
      5. The distance between adjacent cells is the real 3D one,
         taking into account the topography elevation difference between
         the two cells (not the horizontal distance alone): the path
         therefore follows the topographic surface, not a plane.

    Parameters
    ----------
    stations : StationList
        The known stations (the names must appear in the
        sta1/sta2 columns of the loaded data).
    velocity_model : VelocityModel
        Reference velocity (and density) model, used by
        `updateGroupVelocityMaps` to compute the local dispersion
        curves. See the note on `EarthquakeDataset` about the fact that
        it is not auto-synchronized.
    n_periods : int
        Number of periods (log-spaced) at which the dispersion curves
        are computed in `updateGroupVelocityMaps`. Default 30.
    connectivity : int
        Connectivity of the shortest-path graph: 4 (orthogonal
        neighbours only) or 8 (default, includes the diagonals: more
        realistic paths, at the expense of a somewhat denser graph).
    auto_build_maps : bool
        If True (default) and there is already loaded data, calls
        `updateGroupVelocityMaps()` in the constructor. Normally the
        data are however loaded AFTER construction (with `load`),
        so in practice it must be called explicitly after having
        loaded the data (see the example at the end of the module).

    Note on sigma_D [CHANGE]: as for `EarthquakeDataset`, it is no
    longer an attribute of this class: it lives in the `DatasetRegistry`
    (`Forward.dispersion`) this dataset belongs to, as a parameter of
    the inversion.
    """

    def __init__(self, stations: StationList, velocity_model,
                 n_periods: int = 30,
                 connectivity: int = 8, auto_build_maps: bool = False):
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.stations = stations
        self.velocity_model = velocity_model
        self.n_periods = int(n_periods)
        self.connectivity = int(connectivity)
        # processes for the computation of the dispersion maps (1 = serial,
        # <=0 = all CPUs); set by the Inversion through `n_jobs`
        self.n_jobs: int = 1

        self.data = pd.DataFrame(columns=[
            "sta1", "sta2", "freq",
            "ray_group", "ray_group_unc", "love_group", "love_group_unc",
        ])

        # group velocity maps (populated by updateGroupVelocityMaps)
        self._grid_x: Optional[np.ndarray] = None
        self._grid_y: Optional[np.ndarray] = None
        self._grid_topo: Optional[np.ndarray] = None       # (nx, ny)
        self._periods: Optional[np.ndarray] = None          # (n_periods,)
        self._group_vel: Dict[str, np.ndarray] = {}         # wave -> (nx, ny, n_periods), m/s
        self._dist_csr: Optional[csr_matrix] = None          # geometric graph (nx*ny nodes)
        self._node_xy: Optional[np.ndarray] = None           # (n_nodes, 2)

        if auto_build_maps and len(self.data):
            self.updateGroupVelocityMaps()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load(self, path: str, delimiter: str = ",",
             warn_unknown_stations: bool = True) -> int:
        """Loads a CSV file of dispersion curves (header
        sta1,sta2,freq,ray_group,ray_group_unc,love_group,love_group_unc)
        and adds its rows to the dataset (concatenated to those already
        present, if any, e.g. from previous calls to `load`).

        Parameters
        ----------
        path : str
            Path of the CSV file.
        delimiter : str
            CSV delimiter (default ',').
        warn_unknown_stations : bool
            If True (default), reports (without interrupting) the pairs
            involving stations not present in the `StationList`.

        Returns
        -------
        int
            Number of rows added.
        """
        required = {"sta1", "sta2", "freq", "ray_group", "ray_group_unc",
                    "love_group", "love_group_unc"}
        df = pd.read_csv(path, delimiter=delimiter)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Missing columns in {path!r}: {missing}. "
                f"Columns found: {list(df.columns)}"
            )
        df = df[list(required)].copy()
        df["sta1"] = df["sta1"].astype(str).str.strip()
        df["sta2"] = df["sta2"].astype(str).str.strip()
        for col in ("freq", "ray_group", "ray_group_unc", "love_group", "love_group_unc"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if warn_unknown_stations:
            unknown = (set(df["sta1"]) | set(df["sta2"])) - set(self.stations.names)
            if unknown:
                warnings.warn(
                    f"{path}: {len(unknown)} stations not present in the "
                    f"StationList: {sorted(unknown)}"
                )

        # concat with an empty DataFrame (initial state) generates a pandas
        # FutureWarning: in that case df is assigned directly.
        if len(self.data) == 0:
            self.data = df.reset_index(drop=True)
        else:
            self.data = pd.concat([self.data, df], ignore_index=True)
        return len(df)

    def to_dataframe(self) -> pd.DataFrame:
        """The loaded data (see `load`), as they are."""
        return self.data

    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------------
    # Group velocity maps (disba, per horizontal cell)
    # ------------------------------------------------------------------

    def updateGroupVelocityMaps(self, waves: Tuple[str, ...] = ("rayleigh", "love"),
                                 n_periods: Optional[int] = None,
                                 mode: int = 0, verb: bool = False) -> None:
        """(Re)computes the group velocity maps (one per period,
        per wave type) on a horizontal grid spaced by
        `velocity_model.DSH`, as described in the class docstring.

        The period axis is determined by the data already loaded
        (`self.data['freq']`): T = 1/freq, then `n_periods` log-spaced
        values between min(T) and max(T). It therefore requires the data
        to have already been loaded with `load()` before calling this
        method.

        Parameters
        ----------
        waves : tuple of str
            Wave types to compute, among 'rayleigh' and 'love'. Default
            both.
        n_periods : int, optional
            Overrides `self.n_periods` for this call.
        mode : int
            Dispersion mode (0 = fundamental, default; see
            `disba.GroupDispersion`).
        verb : bool
            If True, prints progress (useful on large grids,
            since the computation is per-cell and may take time).
        """
        _require_disba()
        if len(self.data) == 0:
            raise ValueError(
                "No data loaded: call load() before "
                "updateGroupVelocityMaps() (the period axis is "
                "determined by the frequencies observed in the dataset)."
            )
        unknown_waves = set(waves) - {"rayleigh", "love"}
        if unknown_waves:
            raise ValueError(f"invalid waves: {unknown_waves} (only 'rayleigh','love')")

        n_per = int(n_periods) if n_periods is not None else self.n_periods
        freqs = self.data["freq"].to_numpy(dtype=float)
        freqs = freqs[np.isfinite(freqs) & (freqs > 0)]
        if freqs.size == 0:
            raise ValueError("No valid frequency in self.data['freq']")
        periods_obs = 1.0 / freqs
        t_min, t_max = float(periods_obs.min()), float(periods_obs.max())
        if t_min <= 0 or not np.isfinite(t_min) or not np.isfinite(t_max):
            raise ValueError("Invalid period range (check 'freq' in the dataset)")
        periods = np.logspace(np.log10(t_min), np.log10(t_max), n_per)

        vm = self.velocity_model
        dsh = float(vm.DSH)
        x_axis = np.arange(vm.xmin, vm.xmax + dsh / 2.0, dsh)
        y_axis = np.arange(vm.ymin, vm.ymax + dsh / 2.0, dsh)
        nx, ny = x_axis.size, y_axis.size

        topo = np.full((nx, ny), np.nan)
        group_vel = {w: np.full((nx, ny, n_per), np.nan) for w in waves}

        def compute_row(ix):
            """One row of cells (fixed x, all y): independent of the
            others, hence parallelizable (see `parallel.pmap`)."""
            x = x_axis[ix]
            topo_row = np.full(ny, np.nan)
            gv_row = {w: np.full((ny, n_per), np.nan) for w in waves}
            for iy, y in enumerate(y_axis):
                topo_row[iy] = vm.getTopography(x, y)
                profile = _cell_layered_model(vm, x, y)
                if profile is None:
                    continue
                thickness, vp, vs, rho = profile
                # homogeneous half-space (no contrast of Vp, Vs, rho with
                # depth): Love waves do not exist
                homogeneous = (np.ptp(vp) == 0.0 and np.ptp(vs) == 0.0
                               and np.ptp(rho) == 0.0)
                try:
                    with _quiet():
                        disp = _disba.GroupDispersion(thickness, vp, vs, rho)
                except Exception:
                    continue
                for w in waves:
                    if w == "love" and homogeneous:
                        continue
                    try:
                        with _quiet():
                            curve = disp(periods, mode=mode, wave=w)
                    except Exception:
                        continue
                    t_out = np.asarray(curve.period, dtype=float)
                    v_out = np.asarray(curve.velocity, dtype=float) * 1000.0  # km/s -> m/s
                    if t_out.size == 0:
                        continue
                    if t_out.size == periods.size and np.allclose(t_out, periods):
                        gv_row[w][iy, :] = v_out
                    else:
                        f = interp1d(np.log(t_out), v_out, kind="linear",
                                     bounds_error=False, fill_value=np.nan)
                        gv_row[w][iy, :] = f(np.log(periods))
            return topo_row, gv_row

        if verb:
            print(f"updateGroupVelocityMaps: {nx * ny} cells, n_jobs={self.n_jobs}")
        rows = pmap(compute_row, range(nx), self.n_jobs)
        for ix, (topo_row, gv_row) in enumerate(rows):
            topo[ix, :] = topo_row
            for w in waves:
                group_vel[w][ix, :, :] = gv_row[w]

        self._grid_x, self._grid_y = x_axis, y_axis
        self._grid_topo = topo
        self._periods = periods
        self._group_vel = group_vel
        self._warn_uncomputable(waves, topo)
        self._build_geo_graph()

    def _warn_uncomputable(self, waves, topo) -> None:
        """A single summary warning per wave type if in some cells/periods
        the group velocity is not computable (e.g. Love waves in a
        homogeneous model): the corresponding data remain empty."""
        inside = np.isfinite(topo)[:, :, None]
        total = int(inside.sum() * len(self._periods))
        for w in waves:
            n_bad = int((np.isnan(self._group_vel[w]) & inside).sum())
            if n_bad:
                import warnings
                warnings.warn(
                    f"{w} waves: group velocity not computable in {n_bad} of "
                    f"{total} values (cells x periods); the corresponding data "
                    f"remain empty. Love waves do not exist in a "
                    f"homogeneous medium.", RuntimeWarning, stacklevel=3)

    def _build_geo_graph(self) -> None:
        """Builds (once and for all, independently of the period)
        the geometric graph of the nodes of the horizontal grid: one node
        per cell (index i = ix*ny+iy), edge between neighbouring cells (4 or 8
        connected according to `self.connectivity`) weighted with the real
        3D distance (taking into account the topography elevation difference
        between the two cells, so that the shortest path follows the
        topographic surface). The cells outside the domain (topography not
        defined, `nan`) remain isolated (no edges).
        """
        x_axis, y_axis, topo = self._grid_x, self._grid_y, self._grid_topo
        nx, ny = x_axis.size, y_axis.size
        n_nodes = nx * ny

        Xg, Yg = np.meshgrid(x_axis, y_axis, indexing="ij")
        self._node_xy = np.column_stack([Xg.ravel(), Yg.ravel()])

        if self.connectivity == 4:
            offsets = [(1, 0), (0, 1)]
        else:
            offsets = [(1, 0), (0, 1), (1, 1), (1, -1)]

        rows, cols, dists = [], [], []
        for dix, diy in offsets:
            ix0 = max(0, -dix); ix1 = nx - max(0, dix)
            iy0 = max(0, -diy); iy1 = ny - max(0, diy)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            ix_a, iy_a = np.meshgrid(np.arange(ix0, ix1), np.arange(iy0, iy1), indexing="ij")
            ix_b, iy_b = ix_a + dix, iy_a + diy

            node_a = (ix_a * ny + iy_a).ravel()
            node_b = (ix_b * ny + iy_b).ravel()

            dx = Xg[ix_a, iy_a].ravel() - Xg[ix_b, iy_b].ravel()
            dy = Yg[ix_a, iy_a].ravel() - Yg[ix_b, iy_b].ravel()
            dz = topo[ix_a, iy_a].ravel() - topo[ix_b, iy_b].ravel()
            d3 = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

            valid = np.isfinite(d3)
            rows.append(node_a[valid]); cols.append(node_b[valid]); dists.append(d3[valid])
            # symmetric edge (undirected graph)
            rows.append(node_b[valid]); cols.append(node_a[valid]); dists.append(d3[valid])

        rows = np.concatenate(rows); cols = np.concatenate(cols); dists = np.concatenate(dists)
        self._dist_csr = csr_matrix((dists, (rows, cols)), shape=(n_nodes, n_nodes))

    def _nearest_node(self, x: float, y: float) -> int:
        """Index of the node of the horizontal grid closest to (x, y)."""
        d2 = (self._node_xy[:, 0] - x) ** 2 + (self._node_xy[:, 1] - y) ** 2
        return int(np.argmin(d2))

    def _velocity_map_at_period(self, wave: str, period: float) -> np.ndarray:
        """(nx, ny) map of group velocity interpolated at the
        requested period (log-period, linear in velocity, values outside
        the computed range clamped to the nearest extreme value
        -- the group velocity is assumed to vary slowly beyond the
        sampled interval, instead of being unknown: it is an explicit
        compromise, alternatively the period range can be widened by
        passing data with more extreme freq).
        """
        periods = self._periods
        vel = self._group_vel[wave]  # (nx, ny, n_periods)
        nx, ny, n_per = vel.shape
        flat = vel.reshape(-1, n_per)
        log_p = np.log(periods)
        log_t = np.log(period)

        out = np.full(flat.shape[0], np.nan)
        valid_rows = ~np.all(np.isnan(flat), axis=1)
        if np.any(valid_rows):
            # vectorized interpolation on all the valid rows at once
            sub = flat[valid_rows]
            # np.interp works on a 1D array of y: I apply it row by row
            # exploiting the fact that the periods (x axis) are common; to avoid a
            # Python loop over all the cells, I use searchsorted to find
            # the interpolation index only once.
            idx = np.searchsorted(log_p, log_t)
            idx = np.clip(idx, 1, len(log_p) - 1)
            p0, p1 = log_p[idx - 1], log_p[idx]
            w1 = (log_t - p0) / (p1 - p0) if p1 > p0 else 0.0
            w1 = np.clip(w1, 0.0, 1.0)
            v0, v1 = sub[:, idx - 1], sub[:, idx]
            interp = v0 * (1 - w1) + v1 * w1
            # clamp outside the computed range (see note in the docstring)
            if log_t <= log_p[0]:
                interp = sub[:, 0]
            elif log_t >= log_p[-1]:
                interp = sub[:, -1]
            out[valid_rows] = interp

        return out.reshape(nx, ny)

    # ------------------------------------------------------------------
    # Predicted travel time (Dijkstra on the topographic graph)
    # ------------------------------------------------------------------

    def _check_maps_ready(self, wave: str) -> None:
        if self._dist_csr is None:
            raise RuntimeError(
                "No group velocity map available: "
                "call updateGroupVelocityMaps() first."
            )
        if wave not in self._group_vel:
            raise ValueError(
                f"wave={wave!r} not computed by updateGroupVelocityMaps "
                f"(available: {sorted(self._group_vel)})"
            )

    def _time_graph(self, wave: str, period: float) -> Tuple[csr_matrix, np.ndarray]:
        """Time graph (csr_matrix, weights = travel time between
        neighbouring cells) at the requested period, together with the
        group velocity map used to build it (flattened, (nx*ny,)).
        Factored out of `travel_time` and `plotRay` so as not to recompute
        the same logic twice.
        """
        vel_map = self._velocity_map_at_period(wave, period)  # (nx, ny), m/s
        vel_flat = vel_map.ravel()

        # weight of each edge = distance / mean velocity of the two nodes;
        # I reuse the sparse structure of the geometric graph (independent of
        # the period), replacing only the values.
        dist = self._dist_csr
        vi = vel_flat[dist.indices]
        # velocity of the "row" node: built by repeating each value for the
        # number of outgoing edges of that node (indptr gives the boundaries).
        row_of = np.repeat(np.arange(dist.shape[0]), np.diff(dist.indptr))
        vr = vel_flat[row_of]
        v_avg = 0.5 * (vi + vr)

        with np.errstate(divide="ignore", invalid="ignore"):
            time_data = np.where(v_avg > 0, dist.data / v_avg, np.inf)
        time_csr = csr_matrix((time_data, dist.indices, dist.indptr), shape=dist.shape)
        return time_csr, vel_flat

    def travel_time(self, sta1: str, sta2: str, freq: float,
                     wave: str = "rayleigh") -> float:
        """Predicted travel time (s) between the stations `sta1` and
        `sta2` at the frequency `freq` (Hz), for the wave type `wave`
        ('rayleigh' or 'love'), computed as the shortest path on the
        topographic graph of the horizontal cells (see the class
        docstring). Requires `updateGroupVelocityMaps()` to have already
        been called. Returns `nan` if one of the two stations
        falls in a cell without a valid group velocity at the requested
        period, or if there is no path between the two (disconnected
        region, e.g. separated by an area outside the domain).
        """
        self._check_maps_ready(wave)
        if sta1 not in self.stations or sta2 not in self.stations:
            raise KeyError(f"Unknown station among ({sta1!r}, {sta2!r})")

        period = 1.0 / float(freq)
        time_csr, vel_flat = self._time_graph(wave, period)

        s1 = self.stations[sta1]
        s2 = self.stations[sta2]
        src = self._nearest_node(s1.x, s1.y)
        dst = self._nearest_node(s2.x, s2.y)

        if not np.isfinite(vel_flat[src]) or not np.isfinite(vel_flat[dst]):
            return float("nan")

        dist_out = dijkstra(time_csr, directed=False, indices=src)
        return float(dist_out[dst])

    def _shortest_path_xy(self, wave: str, period: float,
                           sta1: str, sta2: str) -> Optional[np.ndarray]:
        """(x, y) coordinates of the grid nodes crossed by the
        shortest path between `sta1` and `sta2` at the given period (the
        same path used internally by `travel_time`), as an array
        (n_nodes, 2). None if one of the two stations is not reachable
        at that period or there is no path between the two.
        """
        time_csr, vel_flat = self._time_graph(wave, period)
        s1 = self.stations[sta1]
        s2 = self.stations[sta2]
        src = self._nearest_node(s1.x, s1.y)
        dst = self._nearest_node(s2.x, s2.y)
        if not np.isfinite(vel_flat[src]) or not np.isfinite(vel_flat[dst]):
            return None

        dist_out, predecessors = dijkstra(
            time_csr, directed=False, indices=src, return_predecessors=True
        )
        if not np.isfinite(dist_out[dst]):
            return None

        path = [dst]
        while path[-1] != src:
            prev = predecessors[path[-1]]
            if prev < 0:
                return None  # no path (should not happen if dist_out is finite)
            path.append(prev)
        path.reverse()
        return self._node_xy[path]

    def predict(self) -> pd.DataFrame:
        """Returns `self.data` with two additional columns,
        `ray_group_pred` and `love_group_pred`: the predicted travel
        time (see `travel_time`) for each row whose
        corresponding observed value (`ray_group`/`love_group`)
        is not NaN, otherwise NaN. Useful to compute the residuals
        during an inversion. Requires
        `updateGroupVelocityMaps()` to have already been called.
        """
        df = self.data.copy()
        ray_pred = np.full(len(df), np.nan)
        love_pred = np.full(len(df), np.nan)
        for i, row in df.iterrows():
            if np.isfinite(row["ray_group"]):
                ray_pred[i] = self.travel_time(row["sta1"], row["sta2"], row["freq"], "rayleigh")
            if np.isfinite(row["love_group"]):
                love_pred[i] = self.travel_time(row["sta1"], row["sta2"], row["freq"], "love")
        df["ray_group_pred"] = ray_pred
        df["love_group_pred"] = love_pred
        return df

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plotRay(self, wave: str = "rayleigh",
                pairs: Optional[List[Tuple[str, str]]] = None,
                ray_path: str = "straight",
                cmap: str = "viridis",
                out_dir: Optional[str] = None,
                filename_prefix: Optional[str] = None,
                dpi: int = 150, figsize: Tuple[float, float] = (7.0, 6.0),
                show_labels: bool = True) -> List:
        """For each period computed by `updateGroupVelocityMaps`,
        draws an (x, y) map with: the group velocity (`wave`)
        as a coloured background, the stations, and the rays joining the
        pairs of stations.

        Parameters
        ----------
        wave : str
            'rayleigh' or 'love': which group velocity map to
            use as background (it must have been computed by
            `updateGroupVelocityMaps`).
        pairs : list of (sta1, sta2), optional
            The pairs of stations to connect with a ray. If
            omitted (default), uses all the distinct pairs present in
            `self.data` (the order of sta1/sta2 in each pair is
            irrelevant, consistently with the rest of the class: pairs
            duplicated only by inverted order are not drawn twice).
        ray_path : {'straight', 'shortest'}
            How to draw the ray between the two stations:
              - 'straight' (default): straight segment between the two
                stations in plan view (x, y). It is the standard
                representation of a source-receiver "ray" in
                straight-ray surface tomography, and is the most
                readable one on a map with many pairs.
              - 'shortest': the shortest path actually used by
                `travel_time` for that pair at that period (it follows
                the grid and the topography, so it may not be
                straight). More expensive (one Dijkstra per pair per
                period) and useful to inspect the real path
                rather than the source-receiver geometry alone.
        cmap : str
            Name of a sequential Matplotlib colormap for the
            group velocity (default 'viridis': perceptually
            uniform and readable also in greyscale/by those who do not
            distinguish colours).
        out_dir : str, optional
            If given, each map is saved as a PNG in this
            folder (created if it does not exist) and the figure is closed
            immediately afterwards (so as not to accumulate open figures when
            the periods are many); the file name is
            f"{filename_prefix}_{wave}_period{idx:03d}_T{period:.4g}s.png".
            If omitted, the figures are returned open (useful in a
            notebook) and NOT saved.
        filename_prefix : str, optional
            Prefix of the file names when `out_dir` is given. Default
            "groupvel".
        dpi, figsize :
            Passed to `matplotlib.pyplot.subplots`/`savefig`.
        show_labels : bool
            If True (default), labels each station with its name.

        Returns
        -------
        list
            A list of `matplotlib.figure.Figure`, one per period,
            in the same order as `self._periods`. If `out_dir` is
            given the figures have already been closed (and saved to
            disk): the list still contains the references, but they
            must no longer be shown/modified (calling `plt.figure` on
            a closed object does not work).
        """
        _require_matplotlib()
        self._check_maps_ready(wave)
        if ray_path not in ("straight", "shortest"):
            raise ValueError("ray_path must be 'straight' or 'shortest'")

        if pairs is None:
            seen = set()
            pairs = []
            for s1, s2 in zip(self.data["sta1"], self.data["sta2"]):
                key = frozenset((s1, s2))
                if key not in seen:
                    seen.add(key)
                    pairs.append((s1, s2))

        if out_dir is not None:
            import os
            os.makedirs(out_dir, exist_ok=True)
        prefix = filename_prefix or "groupvel"

        x_axis, y_axis = self._grid_x, self._grid_y
        vmin = np.nanmin(self._group_vel[wave])
        vmax = np.nanmax(self._group_vel[wave])

        figures = []
        for i_p, period in enumerate(self._periods):
            vel_map = self._velocity_map_at_period(wave, float(period))  # (nx, ny)

            fig, ax = _plt.subplots(figsize=figsize)
            mesh = ax.pcolormesh(
                x_axis, y_axis, vel_map.T, shading="nearest",
                cmap=cmap, vmin=vmin, vmax=vmax,
            )
            cbar = fig.colorbar(mesh, ax=ax)
            cbar.set_label(f"Group velocity {wave} (m/s)")

            for s1_name, s2_name in pairs:
                if s1_name not in self.stations or s2_name not in self.stations:
                    continue  # pair with unknown station: silently ignored
                if ray_path == "straight":
                    s1, s2 = self.stations[s1_name], self.stations[s2_name]
                    xs, ys = [s1.x, s2.x], [s1.y, s2.y]
                else:
                    xy = self._shortest_path_xy(wave, float(period), s1_name, s2_name)
                    if xy is None:
                        continue
                    xs, ys = xy[:, 0], xy[:, 1]
                ax.plot(xs, ys, color="white", linewidth=1.5, alpha=0.9, zorder=2)
                ax.plot(xs, ys, color="black", linewidth=0.6, alpha=0.9, zorder=3)

            xs_sta = [self.stations[s].x for s in self.stations.names]
            ys_sta = [self.stations[s].y for s in self.stations.names]
            ax.scatter(xs_sta, ys_sta, marker="^", s=80, facecolor="orangered",
                       edgecolor="black", linewidth=0.8, zorder=4)
            if show_labels:
                for name in self.stations.names:
                    st = self.stations[name]
                    ax.annotate(name, (st.x, st.y), textcoords="offset points",
                                xytext=(5, 5), fontsize=8, color="black",
                                zorder=5)

            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_aspect("equal")
            freq = 1.0 / period
            ax.set_title(f"Group velocity {wave} -- T={period:.3g} s (f={freq:.3g} Hz)")
            fig.tight_layout()

            figures.append(fig)
            if out_dir is not None:
                fname = f"{prefix}_{wave}_period{i_p:03d}_T{period:.4g}s.png"
                fig.savefig(f"{out_dir}/{fname}", dpi=dpi)
                _plt.close(fig)

        return figures

    def __repr__(self):
        has_maps = self._dist_csr is not None
        return (f"DispersionDataset({len(self.data)} observations, "
                f"{len(self.stations)} known stations, "
                f"group velocity maps {'ready' if has_maps else 'not computed'})")


# =============================================================================
# HVDataset: H/V ratios (ellipticity of Rayleigh waves) at the stations.
# =============================================================================
#
# The input CSV has the header
#     sta,freq,hv,hv_unc
# "sta" is the station code (in the same `StationList` as the other
# datasets), "freq" the frequency (Hz), "hv" the ratio between the
# amplitude spectrum of the horizontal component and that of the vertical,
# "hv_unc" its uncertainty (same units as "hv", dimensionless).
#
# [ASSUMPTION] H/V is interpreted as the ELLIPTICITY of the fundamental
# mode of Rayleigh waves, |u_h / u_v| at the surface (absolute value: the
# amplitude spectrum carries no sign), computed with `disba.Ellipticity` on
# the 1D profile below the station (the same layered profile of
# `_cell_layered_model` used for the dispersion, from the local topography
# to `zmax`). The forward requires neither maps nor paths: each station is
# independent.


class HVDataset:
    """Observed H/V ratios at the stations and their prediction
    (ellipticity of the fundamental Rayleigh mode) from a `VelocityModel`.

    Like `DispersionDataset`, the `velocity_model` is kept "for
    reference", not auto-synchronized: after modifying it call
    `updateEllipticity()`.

    Parameters
    ----------
    stations : StationList
    velocity_model : VelocityModel
    mode : int
        Rayleigh mode (0 = fundamental, default).
    """

    def __init__(self, stations: StationList, velocity_model, mode: int = 0):
        self.stations = stations
        self.velocity_model = velocity_model
        self.mode = int(mode)
        # : processes for the computation (1 = serial, <=0 = all CPUs)
        self.n_jobs: int = 1
        self.data = pd.DataFrame(columns=["sta", "freq", "hv", "hv_unc"])
        # (station, frequency) -> predicted H/V (nan if not computable)
        self._pred: Dict[Tuple[str, float], float] = {}
        self._ready = False

    # -- loading ---------------------------------------------------------

    def load(self, path: str, delimiter: str = ",",
             warn_unknown_stations: bool = True) -> int:
        """Loads a CSV `sta,freq,hv,hv_unc` and adds its rows to the
        dataset. Returns the number of rows added."""
        required = ["sta", "freq", "hv", "hv_unc"]
        df = pd.read_csv(path, delimiter=delimiter)
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {path!r}: {missing}. "
                             f"Columns found: {list(df.columns)}")
        df = df[required].copy()
        df["sta"] = df["sta"].astype(str).str.strip()
        for col in ("freq", "hv", "hv_unc"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = ~(np.isfinite(df["freq"]) & (df["freq"] > 0))
        if bad.any():
            raise ValueError(f"{path!r}: {int(bad.sum())} rows with invalid 'freq' (must be > 0)")
        if warn_unknown_stations:
            unknown = set(df["sta"]) - set(self.stations.names)
            if unknown:
                warnings.warn(f"{path}: {len(unknown)} stations not present in the "
                              f"StationList: {sorted(unknown)}")
        self.data = df.reset_index(drop=True) if len(self.data) == 0 \
            else pd.concat([self.data, df], ignore_index=True)
        self._ready = False
        return len(df)

    def to_dataframe(self) -> pd.DataFrame:
        return self.data

    def __len__(self) -> int:
        return len(self.data)

    # -- forward ---------------------------------------------------------

    def _station_curve(self, sta: str, freqs: np.ndarray) -> np.ndarray:
        """Predicted H/V at the station `sta` for the frequencies `freqs` (nan
        where not computable: station outside the domain or without a root)."""
        out = np.full(len(freqs), np.nan)
        if sta not in self.stations:
            return out
        st = self.stations[sta]
        profile = _cell_layered_model(self.velocity_model, st.x, st.y)
        if profile is None:
            return out
        thickness, vp, vs, rho = profile
        with _quiet():
            try:
                ell = _disba.Ellipticity(thickness, vp, vs, rho)
            except Exception:
                return out
            for i, f in enumerate(freqs):
                try:
                    r = ell(np.array([1.0 / f]), mode=self.mode)
                    if len(r.ellipticity) == 1:
                        out[i] = abs(float(r.ellipticity[0]))
                except Exception:
                    pass
        return out

    def updateEllipticity(self, verb: bool = False) -> None:
        """(Re)computes the predicted H/V for all the rows of `self.data`
        with the current model (one call to disba per station and
        frequency, stations in parallel if `n_jobs` > 1)."""
        _require_disba()
        if len(self.data) == 0:
            raise ValueError("No data loaded: call load() before updateEllipticity()")
        freqs_by_sta: Dict[str, np.ndarray] = {
            sta: np.unique(g["freq"].to_numpy(dtype=float))
            for sta, g in self.data.groupby("sta")}
        names = sorted(freqs_by_sta)
        if verb:
            print(f"updateEllipticity: {len(names)} stations, n_jobs={self.n_jobs}")
        curves = pmap(lambda sta: self._station_curve(sta, freqs_by_sta[sta]), names, self.n_jobs)
        pred = {}
        for sta, vals in zip(names, curves):
            for f, v in zip(freqs_by_sta[sta], vals):
                pred[(sta, float(f))] = float(v)
        self._pred = pred
        self._ready = True
        n_bad = sum(1 for v in pred.values() if not np.isfinite(v))
        if n_bad:
            warnings.warn(f"H/V: ellipticity not computable for {n_bad} of {len(pred)} "
                          f"(station, frequency) pairs; the corresponding data remain empty.",
                          RuntimeWarning, stacklevel=2)

    def hv(self, sta: str, freq: float) -> float:
        """Predicted H/V at the station `sta` and frequency `freq` (nan if not
        computable). Requires `updateEllipticity()` to have already been called."""
        if not self._ready:
            raise RuntimeError("No predicted H/V available: call updateEllipticity() first.")
        return self._pred.get((sta, float(freq)), float("nan"))

    def predict(self) -> pd.DataFrame:
        """`self.data` with the additional column `hv_pred`."""
        df = self.data.copy()
        df["hv_pred"] = [self.hv(r.sta, r.freq) for r in df.itertuples()]
        return df

    def __repr__(self):
        return (f"HVDataset({len(self.data)} observations, {len(self.stations)} known stations, "
                f"predicted H/V {'ready' if self._ready else 'not computed'})")


# =============================================================================
# TeleseismicDataset: arrival-time differences of teleseismic phases between
# pairs of stations.
# =============================================================================
#
# The input CSV has the header
#     sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc
# with dt = t(sta1) - t(sta2) (RAW difference of the arrival times, in s),
# lat_e/lon_e (degrees) and dep_e (km) coordinates of the teleseism, phase the
# phase ('P' or 'S', also 'Pn', 'pP'... : the letter of the last leg counts,
# which selects Vp or Vs). The effect of the source and of the deep mantle
# anomalies is assumed to be eliminated by the difference between stations.
#
# [METHOD] Reciprocity + Huygens principle. Below the base of the model
# (z = zmax) the medium is assumed laterally homogeneous, so the front is
# a plane wave with horizontal slowness p_h (from TauP, model `earth_model`)
# and propagation direction u (station->source azimuth + 180 degrees):
#     t0(x, y) = p_h * (u . (x, y))     (up to a constant)
# The arrival time at station s is
#     T(s) = min_b [ t0(b) + tau_s(b) ]
# with b nodes of the base and tau_s the eikonal time with source at the
# station (one field per station and wave type, independent of the event,
# reused for all the events). The cost per (event, station)
# is only a minimum over the nodes of the base. For inclined rays the minimum
# falls at a horizontal distance <= zmax*tan(i_max) from the station
# (sin i = p*v_max): the eikonal is therefore solved in a box centred on each
# station (half-side ~ zmax*tan(i_max) + a few cells), even beyond the edges
# of the model; there the field is extrapolated with the kernels of the nodes,
# using the topography of the nearest edge point (`VelocityModel.getVelExtended`).
#
# The predicted dt is T(sta1) - T(sta2): the arbitrary additive constant of
# t0 is eliminated.

_EARTH_RADIUS_KM = 6371.0


class TeleseismicDataset:
    """Arrival-time differences of teleseisms between pairs of stations and
    their prediction from a `VelocityModel`.

    Parameters
    ----------
    stations : StationList
        Also provides the reference point (ref_lat, ref_lon) used
        as the receiver for TauP (ray parameter and azimuth).
    velocity_model : VelocityModel
        As for the other datasets: not auto-synchronized, after a
        modification call `updateTT()` again.
    earth_model : str
        1D Earth model for TauP (default 'iasp91').
    margin_extra_cells : int
        Additional cells in the half-side of the box per station (default 2).
    max_incidence : float
        Maximum angle of incidence (degrees from the vertical) at the base of the
        model, sin(i) = p_h * v_base. The teleseisms (event, phase) with a larger angle
        (typically regional events, closer than ~25-30 degrees) are ignored with a
        warning: the plane-wave approximation is poor for them and they are
        the ones that set the size of the eikonal box, which grows as
        tan(i_max)^2 (cost of every forward). Default 40; use 90 to keep all.
    """

    def __init__(self, stations: StationList, velocity_model,
                 earth_model: str = "iasp91", margin_extra_cells: int = 2,
                 max_incidence: float = 40.0):
        self.stations = stations
        self.velocity_model = velocity_model
        self.earth_model = earth_model
        self.margin_extra_cells = int(margin_extra_cells)
        self.max_incidence = float(max_incidence)
        # : processes for the tables (1 = serial, <=0 = all CPUs)
        self.n_jobs: int = 1
        self.data = pd.DataFrame(columns=["sta1", "sta2", "lat_e", "lon_e",
                                          "dep_e", "phase", "dt", "dt_unc"])
        # (wave, sta) -> (tau field on the base within the box, x, y axes)
        self._tau: Dict[Tuple[str, str], tuple] = {}   # (w, sta) -> (tau_base, x, y)
        # (lat,lon,dep,phase) -> (p_h [s/m], ux, uy) or None
        self._ray_cache: Dict[Tuple[float, float, float, str], Optional[Tuple[float, float, float]]] = {}
        # (lat,lon,dep,phase,sta) -> T (s, with arbitrary constant)
        self._T: Dict[Tuple[float, float, float, str, str], float] = {}
        self._ready = False
        self._taup = None

    # -- utilities -------------------------------------------------------

    @staticmethod
    def wave_type(phase: str) -> str:
        """'P' or 'S' from the last letter of the phase."""
        c = str(phase).strip()[-1:]
        if c in ("P", "p"):
            return "P"
        if c in ("S", "s"):
            return "S"
        raise ValueError(f"Teleseismic phase not recognized: {phase!r} "
                         "(the last letter must be P/p or S/s)")

    @staticmethod
    def read_events(path: str, delimiter: str = ",") -> pd.DataFrame:
        """Reads a CSV of teleseisms with columns `lat_e,lon_e,dep_e`."""
        df = pd.read_csv(path, delimiter=delimiter)
        req = ["lat_e", "lon_e", "dep_e"]
        missing = set(req) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {path!r}: {missing}. "
                             f"Columns found: {list(df.columns)}")
        df = df[req].apply(pd.to_numeric, errors="coerce")
        if df.isna().any().any():
            raise ValueError(f"{path!r}: non-numeric values in lat_e/lon_e/dep_e")
        return df.reset_index(drop=True)

    # -- loading ---------------------------------------------------------

    def load(self, path: str, delimiter: str = ",",
             warn_unknown_stations: bool = True) -> int:
        """Loads a CSV `sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc`."""
        required = ["sta1", "sta2", "lat_e", "lon_e", "dep_e", "phase", "dt", "dt_unc"]
        df = pd.read_csv(path, delimiter=delimiter)
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {path!r}: {missing}. "
                             f"Columns found: {list(df.columns)}")
        df = df[required].copy()
        for c in ("sta1", "sta2", "phase"):
            df[c] = df[c].astype(str).str.strip()
        for c in ("lat_e", "lon_e", "dep_e", "dt", "dt_unc"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[["lat_e", "lon_e", "dep_e", "dt", "dt_unc"]].isna().any(axis=1)
        if bad.any():
            raise ValueError(f"{path!r}: {int(bad.sum())} rows with non-numeric values")
        for ph in df["phase"].unique():
            self.wave_type(ph)
        if warn_unknown_stations:
            unknown = (set(df["sta1"]) | set(df["sta2"])) - set(self.stations.names)
            if unknown:
                warnings.warn(f"{path}: {len(unknown)} stations not present in the "
                              f"StationList: {sorted(unknown)}")
        self.data = df.reset_index(drop=True) if len(self.data) == 0 \
            else pd.concat([self.data, df], ignore_index=True)
        self._ready = False
        return len(df)

    def set_data(self, df: pd.DataFrame) -> None:
        """Directly sets the data table (used by the synthetic
        generator). It must have the columns of `load`."""
        self.data = df.reset_index(drop=True).copy()
        self._ready = False

    def to_dataframe(self) -> pd.DataFrame:
        return self.data

    def __len__(self) -> int:
        return len(self.data)

    # -- TauP ------------------------------------------------------------

    def _ray(self, lat_e: float, lon_e: float, dep_e: float, phase: str):
        """(p_h [s/m], ux, uy) for a teleseism; None if the phase does not exist.
        The receiver is the reference point of the projection."""
        key = (float(lat_e), float(lon_e), float(dep_e), phase)
        if key in self._ray_cache:
            return self._ray_cache[key]
        from obspy.geodetics import gps2dist_azimuth
        from obspy.taup import TauPyModel
        if self._taup is None:
            self._taup = TauPyModel(model=self.earth_model)
        st = self.stations
        res = None
        try:
            arr = self._taup.get_travel_times_geo(
                source_depth_in_km=float(dep_e),
                source_latitude_in_deg=float(lat_e),
                source_longitude_in_deg=float(lon_e),
                receiver_latitude_in_deg=st.ref_lat,
                receiver_longitude_in_deg=st.ref_lon,
                phase_list=[phase])
        except Exception:
            arr = []
        if arr:
            a = arr[0]
            p_h = float(a.ray_param) / _EARTH_RADIUS_KM / 1000.0   # s/rad -> s/m
            _, az, _ = gps2dist_azimuth(st.ref_lat, st.ref_lon, float(lat_e), float(lon_e))
            az = np.deg2rad(az)
            # the source is in the direction az: the wave travels in the opposite sense
            res = (p_h, -np.sin(az), -np.cos(az))
        self._ray_cache[key] = res
        return res

    # -- extended grid and fields per station ------------------------------

    def _events_unique(self) -> List[Tuple[float, float, float, str]]:
        d = self.data[["lat_e", "lon_e", "dep_e", "phase"]].drop_duplicates()
        return [(float(r.lat_e), float(r.lon_e), float(r.dep_e), str(r.phase))
                for r in d.itertuples()]

    def updateTT(self, order: int = 2, verb: int = 0) -> None:
        """(Re)computes the eikonal fields per station and, for each
        (teleseism, phase), the arrival time at all the stations involved
        with the current model."""
        _require_pyekfmm()
        if len(self.data) == 0:
            raise ValueError("No data: call load()/set_data() before updateTT()")
        vm = self.velocity_model
        db = float(vm.DB)

        # rays: maximum ray parameter -> grid margin
        events = self._events_unique()
        rays: Dict[Tuple[float, float, float, str], Tuple[float, float, float]] = {}
        n_missing = 0
        for ev in events:
            r = self._ray(*ev)
            if r is None:
                n_missing += 1
                continue
            rays[ev] = r
        if n_missing:
            miss = [ev for ev in events if self._ray_cache.get(ev) is None]
            warnings.warn(f"Teleseismic: {n_missing} (teleseism, phase) without a TauP arrival "
                          f"(distance outside the range of the phase, e.g. core shadow zone): "
                          f"corresponding data ignored. First: {miss[:5]}",
                          RuntimeWarning, stacklevel=2)

        used_stas = sorted((set(self.data["sta1"]) | set(self.data["sta2"]))
                           & set(self.stations.names))
        waves = sorted({self.wave_type(ev[3]) for ev in rays})

        # velocity at the base (laterally homogeneous below zmax): value at the centre
        # of the lower edge; for Vs Vp/(Vp/Vs) is used
        xc, yc = 0.5 * (vm.xmin + vm.xmax), 0.5 * (vm.ymin + vm.ymax)
        vpb, vpvsb = vm.getVelExtended(np.array([xc]), np.array([yc]), np.array([vm.zmax]))
        if not np.isfinite(vpb[0]):
            raise RuntimeError("Velocity at the base of the model not valid.")
        v_base = {"P": float(vpb[0]), "S": float(vpb[0] / vpvsb[0])}

        # events evanescent at the base: p_h * v >= 1
        ok_rays = {}
        for ev, (p_h, ux, uy) in rays.items():
            w = self.wave_type(ev[3])
            if p_h * v_base[w] >= 1.0:
                warnings.warn(f"Teleseismic: event {ev} evanescent at the base "
                              f"(p*v={p_h*v_base[w]:.3f}>=1): ignored.", RuntimeWarning,
                              stacklevel=2)
                continue
            ok_rays[ev] = (p_h, ux, uy)
        rays = ok_rays
        # events too close to the vertical-incidence regime of the plane-wave approximation
        sin_max = float(np.sin(np.deg2rad(min(self.max_incidence, 89.9))))
        too_oblique = {ev: r for ev, r in rays.items()
                       if r[0] * v_base[self.wave_type(ev[3])] > sin_max}
        if too_oblique:
            def _ang(ev):
                return np.degrees(np.arcsin(min(rays[ev][0] * v_base[self.wave_type(ev[3])], 1.0)))
            worst = sorted(too_oblique, key=_ang, reverse=True)[:5]
            warnings.warn(
                f"Teleseismic: {len(too_oblique)} (teleseism, phase) with angle of incidence at the "
                f"base > max_incidence={self.max_incidence:g} deg (regional events, plane-wave "
                f"approximation poor and large eikonal boxes): ignored. Largest: "
                + "; ".join(f"({ev[0]:.2f}, {ev[1]:.2f}) {ev[3]} {_ang(ev):.0f} deg" for ev in worst),
                RuntimeWarning, stacklevel=2)
            rays = {ev: r for ev, r in rays.items() if ev not in too_oblique}
        if not rays:
            raise ValueError("No usable teleseism (no valid TauP arrival).")

        # The tables are only needed at the base and around each station: the
        # minimum of t0 + tau falls within R = (zmax - z_top)*tan(i_max) in the
        # horizontal from the station (sin i = p*v, v maximum of the model).
        # The eikonal is therefore solved in a BOX centred on the
        # station of half-side Rb cells, on the lattice of step DB anchored
        # at xmin/ymin (not on a single extended grid): cost per station
        # ~ (2Rb+1)^2*nz instead of (nx+2m)(ny+2m)*nz.
        z_top = min(0.0, vm.min_topo_z(), *(float(self.stations[n].z) for n in used_stas))
        # maximum velocity sampled on a coarse grid (> v_base if
        # there are fast nodes or gradients)
        cx = np.linspace(vm.xmin, vm.xmax, 9)
        cy = np.linspace(vm.ymin, vm.ymax, 9)
        cz = np.linspace(max(z_top, 0.0), vm.zmax, 17)
        CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
        vpc, vpvsc = vm.getVelExtended(CX, CY, CZ)
        v_max = {"P": float(np.nanmax(vpc)), "S": float(np.nanmax(vpc / vpvsc))}
        tan_max = 0.0
        for ev, (p_h, ux, uy) in rays.items():
            s_i = min(p_h * max(v_max[self.wave_type(ev[3])], v_base[self.wave_type(ev[3])]), 0.95)
            tan_max = max(tan_max, s_i / np.sqrt(1.0 - s_i ** 2))
        n_cells = int(np.ceil((vm.zmax - z_top) * tan_max / db)) + self.margin_extra_cells + 1
        n_above = int(np.ceil((0.0 - z_top) / db)) + 1 if z_top < 0.0 else 0
        z_axis = np.arange(-n_above * db, vm.zmax + db / 2, db)
        nb = 2 * n_cells + 1
        nz = z_axis.size
        if verb:
            print(f"Teleseismic.updateTT: box {nb}x{nb}x{nz} per station, half-side {n_cells} cells, "
                  f"{len(used_stas)} stations, {len(waves)} wave types, {len(rays)} rays")

        try:
            from eikonalc import eikonalc_oneshot as _eik_oneshot
        except ImportError:  # pragma: no cover
            _eik_oneshot = None

        # persistent buffers (one per task and shape) passed to pyekfmm as
        # views: the C extension leaks a reference to the input array at
        # every call (see the note in EarthquakeDataset.updateTT), so
        # no new arrays are created at every forward.
        if not hasattr(self, "_vel_bufs"):
            self._vel_bufs = {}

        def compute_field(task):
            w, name = task
            station = self.stations[name]
            ic = int(round((station.x - vm.xmin) / db))
            jc = int(round((station.y - vm.ymin) / db))
            x_axis = vm.xmin + (ic + np.arange(-n_cells, n_cells + 1)) * db
            y_axis = vm.ymin + (jc + np.arange(-n_cells, n_cells + 1)) * db
            Xg, Yg, Zg = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
            vpb_, vpvsb_ = vm.getVelExtended(Xg, Yg, Zg)
            vel = vpb_ if w == "P" else vpb_ / vpvsb_
            vc = np.asfortranarray(np.where(np.isnan(vel), 0.0, vel).astype("float32"))
            buf = self._vel_bufs.get((w, name, nb, nz))
            if buf is None:
                buf = np.empty(nb * nb * nz, dtype="float32")
                self._vel_bufs[(w, name, nb, nz)] = buf
            buf[:] = vc.reshape(-1, order="F")
            vc = buf.reshape((nb, nb, nz), order="F")
            ix = int(np.clip(round((station.x - x_axis[0]) / db), 0, nb - 1))
            iy = int(np.clip(round((station.y - y_axis[0]) / db), 0, nb - 1))
            iz = int(np.clip(round((station.z - z_axis[0]) / db), 0, nz - 1))
            if vc[ix, iy, iz] <= 0.0:
                vp_s, vpvs_s = vm.getVel(np.array([station.x]), np.array([station.y]),
                                         np.array([station.z]))
                v_s = float(vp_s[0]) if w == "P" else float(vp_s[0] / vpvs_s[0])
                if not np.isfinite(v_s):
                    top = float(vm.getTopography(station.x, station.y))
                    raise RuntimeError(
                        f"Teleseismic: station {name!r} without a valid velocity at its position "
                        f"(x={station.x:.0f} m, y={station.y:.0f} m, z={station.z:.1f} m, "
                        f"topography z={top:.1f} m; model x in [{vm.xmin:.0f}, {vm.xmax:.0f}], "
                        f"y in [{vm.ymin:.0f}, {vm.ymax:.0f}], zmax={vm.zmax:.0f}). A nan topography "
                        "means that the station is outside the horizontal domain of the model "
                        "(lon/lat swapped in the CSV? Xvol/Yvol too small?); otherwise z is "
                        "above the topography or below zmax.")
                vc[max(0, ix - 1):ix + 2, max(0, iy - 1):iy + 2, max(0, iz - 1):iz + 2] = v_s
            if _eik_oneshot is not None:
                tf = _eik_oneshot(buf, float(station.x), float(station.y), float(station.z),
                                  float(x_axis[0]), float(y_axis[0]), float(z_axis[0]),
                                  db, db, db, nb, nb, nz, order)
            else:  # pragma: no cover
                tf = _pyekfmm.eikonal(vc, np.array([station.x, station.y, station.z]),
                                      ax=[float(x_axis[0]), db, nb],
                                      ay=[float(y_axis[0]), db, nb],
                                      az=[float(z_axis[0]), db, nz], order=order, verb=verb)
            t = np.asarray(tf, dtype=float).reshape((nb, nb, nz), order="F")
            t = t[:, :, -1].copy()              # only the base (z = zmax)
            t[t >= _TT_UNREACHABLE] = np.nan
            return t, x_axis, y_axis

        tasks = [(w, n) for w in waves for n in used_stas]
        fields = pmap(compute_field, tasks, self.n_jobs)
        self._tau = {t: f for t, f in zip(tasks, fields)}

        # arrival times: min over nodes of the base of t0 + tau
        T: Dict[Tuple[float, float, float, str, str], float] = {}
        for ev, (p_h, ux, uy) in rays.items():
            w = self.wave_type(ev[3])
            for n in used_stas:
                tau, xa, ya = self._tau[(w, n)]
                XB, YB = np.meshgrid(xa, ya, indexing="ij")
                tot = p_h * (ux * XB + uy * YB) + tau
                T[(*ev, n)] = float(np.nanmin(tot)) if np.isfinite(tot).any() else np.nan
        self._T = T
        self._ready = True

    def travel_time(self, lat_e: float, lon_e: float, dep_e: float,
                    phase: str, sta: str) -> float:
        """Predicted arrival time (s, up to a constant common to
        all the stations for the same teleseism) -- nan if not computable."""
        if not self._ready:
            raise RuntimeError("No predicted time: call updateTT() first.")
        return self._T.get((float(lat_e), float(lon_e), float(dep_e), phase, sta), float("nan"))

    def dt(self, sta1: str, sta2: str, lat_e: float, lon_e: float,
           dep_e: float, phase: str) -> float:
        """Predicted dt = T(sta1) - T(sta2) (nan if not computable)."""
        return (self.travel_time(lat_e, lon_e, dep_e, phase, sta1)
                - self.travel_time(lat_e, lon_e, dep_e, phase, sta2))

    def predict(self) -> pd.DataFrame:
        """`self.data` with the additional column `dt_pred`."""
        df = self.data.copy()
        df["dt_pred"] = [self.dt(r.sta1, r.sta2, r.lat_e, r.lon_e, r.dep_e, r.phase)
                         for r in df.itertuples()]
        return df

    def __repr__(self):
        return (f"TeleseismicDataset({len(self.data)} observations, "
                f"{len(self.stations)} known stations, "
                f"prediction {'ready' if self._ready else 'not computed'})")


# =============================================================================
# GravimetryDataset: gravity differences between (station, reference) pairs.
# =============================================================================
#
# [ASSUMPTION] The input CSV has the header
#     sta,ref,delta,unc
# "sta" and "ref" are station codes (in the same `StationList` used
# for the seismic data -- the coordinates are NOT in the dispersion file,
# consistently with `DispersionDataset`). "delta" is the observed
# gravity difference, delta = g(sta) - g(ref); "unc" its uncertainty.
# A station may appear both as "sta" and as "ref" in different
# rows (a typical gravimetric network has one or a few reference stations
# shared by many measurements).
#
# Units [CONFIRMED by the author]: consistently with the rest of the package
# the coordinates are in metres and the densities in kg/m^3 (SI); the
# gravity values (delta, unc, and what is computed by the forward) are
# instead always expressed in microGal (1 microGal = 1e-8 m/s^2), both in
# input and in output.
#
# [CHANGE OF APPROACH, agreed with the author] The forward NO LONGER computes
# the attraction of the absolute density of the model volume alone (which
# neglected all the mass outside the volume and the sea). The raw data
# is first reduced to RESIDUAL Bouguer anomalies with the extended
# topography, `seawater_density` and a mean density `reference_density`
# estimated with a robust L1 fit (see `gravity_bouguer.py`); the forward
# then computes ONLY the attraction of the density deviations
#     D_rho = rho(x,y,z) - reference_density
# inside the volume, with prisms (analytical formula, `gravity_prism.py`).
_G_NEWTON = 6.67430e-11    # universal gravitational constant, m^3 kg^-1 s^-2
_UGAL_PER_SI = 1.0e8       # 1 m/s^2 = 1e8 microGal


class GravimetryDataset:
    """Gravity anomalies (differences between station/reference pairs) and
    their prediction from the density field of the `VelocityModel`.

    The forward (see `updateDensityGrid` and `delta_g`):
      1. The volume is divided into exact cells of side ~`velocity_model.DG`
         (exact tessellation of [xmin,xmax] x [ymin,ymax] x
         [z_top_min,zmax]); in each one the part below the topography
         (cell cut by the surface) becomes a prism.
      2. The density (`VelocityModel.getDensity`, Vp/VpRho) is evaluated at
         the centre of the prism; the prism carries the CONTRAST
         D_rho = rho - reference_density (prisms with D_rho = 0 are
         discarded).
      3. g_z(P) is the analytical sum of the attractions of the prisms
         (`gravity_prism.prism_gz`, exact even at zero distance), in
         microGal. Outside the volume D_rho = 0 by construction.
      4. `delta_g(sta, ref)` = g_z(station) - g_z(reference); the g_z per
         station are computed only once per grid (cache).

    The observed data must first be brought to residual Bouguer
    anomalies (`gravity_bouguer.reduce_gravity_dataset`): the `delta`
    column of `self.data` is always the residual data compared with
    `delta_g`; the raw data, if reduced, remains in `delta_raw`.

    Parameters
    ----------
    stations : StationList
    velocity_model : VelocityModel
    auto_build_grid : bool
        If True calls `updateDensityGrid()` in the constructor.
    reference_density : float, optional
        Mean reference density rho0 (kg/m^3). If None, at the first
        `updateDensityGrid()` it is set to the mean density of the
        surface rocks of the model (100 m below the topography) with a
        warning, and then does NOT change any more (it must remain fixed
        during an inversion).
    """

    def __init__(self, stations: StationList, velocity_model,
                 auto_build_grid: bool = False,
                 reference_density: Optional[float] = None):
        self.stations = stations
        self.velocity_model = velocity_model
        self.reference_density = None if reference_density is None else float(reference_density)
        self.bouguer_reduction = None   # set by gravity_bouguer.reduce_gravity_dataset

        self.data = pd.DataFrame(columns=["sta", "ref", "delta", "unc"])

        # prisms of the density contrast (populated by updateDensityGrid)
        self._prisms: Optional[tuple] = None   # (x1, x2, y1, y2, z1, z2, drho)
        self._geom: Optional[tuple] = None
        self._geom_sig = None
        self._drho: Optional[np.ndarray] = None
        self._kernels: Dict[str, np.ndarray] = {}
        self._kernel_bytes = 0.0
        self._g_cache: Dict[str, float] = {}

        if auto_build_grid:
            self.updateDensityGrid()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load(self, path: str, delimiter: str = ",",
             warn_unknown_stations: bool = True) -> int:
        """Loads a CSV file of gravity differences (header
        sta,ref,delta,unc) and adds its rows to the dataset.

        Parameters
        ----------
        path : str
            Path of the CSV file.
        delimiter : str
            CSV delimiter (default ',').
        warn_unknown_stations : bool
            If True (default), reports (without interrupting) the rows
            involving stations not present in the `StationList`.

        Returns
        -------
        int
            Number of rows added.
        """
        required = {"sta", "ref", "delta", "unc"}
        df = pd.read_csv(path, delimiter=delimiter)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Missing columns in {path!r}: {missing}. "
                f"Columns found: {list(df.columns)}"
            )
        df = df[list(required)].copy()
        df["sta"] = df["sta"].astype(str).str.strip()
        df["ref"] = df["ref"].astype(str).str.strip()
        df["delta"] = pd.to_numeric(df["delta"], errors="coerce")
        df["unc"] = pd.to_numeric(df["unc"], errors="coerce")

        if warn_unknown_stations:
            unknown = (set(df["sta"]) | set(df["ref"])) - set(self.stations.names)
            if unknown:
                warnings.warn(
                    f"{path}: {len(unknown)} stations not present in the "
                    f"StationList: {sorted(unknown)}"
                )

        # concat with an empty DataFrame (initial state) generates a pandas
        # FutureWarning: in that case df is assigned directly.
        if len(self.data) == 0:
            self.data = df.reset_index(drop=True)
        else:
            self.data = pd.concat([self.data, df], ignore_index=True)
        return len(df)

    def to_dataframe(self) -> pd.DataFrame:
        """The loaded data (see `load`), as they are."""
        return self.data

    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------------
    # Density-contrast prisms (gravimetric forward)
    # ------------------------------------------------------------------

    # : maximum memory (bytes) for the cached K[station, prism] kernels; beyond it,
    # : the additional stations are computed directly (slower but without cache)
    max_kernel_bytes = 1.5e9

    def updateDensityGrid(self) -> None:
        """(Re)builds the density contrast on the prisms (see the
        class docstring) and empties the cache of the g_z per station.
        It must be called explicitly after having built/modified/
        replaced `self.velocity_model`.

        Optimization: the GEOMETRY of the prisms depends only on the volume,
        on DG and on the topography (immutable), not on the parameters of the
        model. As long as it does not change, the kernels K[station, prism]
        (attraction per unit density) remain in cache and g = K @ D_rho
        costs a few milliseconds: in the inversion only the evaluation of
        the density on the grid remains.
        """
        vm = self.velocity_model
        dg = float(vm.DG)
        nx = max(1, int(np.ceil((vm.xmax - vm.xmin) / dg - 1e-9)))
        ny = max(1, int(np.ceil((vm.ymax - vm.ymin) / dg - 1e-9)))
        wx = (vm.xmax - vm.xmin) / nx
        wy = (vm.ymax - vm.ymin) / ny
        xc = vm.xmin + (np.arange(nx) + 0.5) * wx
        yc = vm.ymin + (np.arange(ny) + 0.5) * wy
        Xg, Yg = np.meshgrid(xc, yc, indexing="ij")
        topz = vm.getTopography(Xg, Yg)  # (nx, ny)
        z_top_min = np.nanmin(topz)
        if not np.isfinite(z_top_min):
            raise ValueError(
                "Topography not defined over the whole horizontal grid: "
                "impossible to build the density grid."
            )
        nz = max(1, int(np.ceil((vm.zmax - z_top_min) / dg - 1e-9)))
        wz = (vm.zmax - z_top_min) / nz
        sig = (nx, ny, nz, wx, wy, wz, float(z_top_min), float(vm.xmin), float(vm.ymin),
               hash(topz.tobytes()))
        if self._geom is None or self._geom_sig != sig:
            zb = z_top_min + np.arange(nz) * wz           # upper edges of the cells
            # limits of the prisms (nx, ny, nz): part of the cell below the topography
            z1 = np.maximum(zb[None, None, :], topz[:, :, None])
            z2 = np.broadcast_to((zb + wz)[None, None, :], z1.shape)
            keep = (z2 - z1) > 1e-6
            Xc = np.broadcast_to(xc[:, None, None], z1.shape)[keep]
            Yc = np.broadcast_to(yc[None, :, None], z1.shape)[keep]
            z1k = z1[keep]
            z2k = z2[keep]
            self._geom = (Xc - wx / 2, Xc + wx / 2, Yc - wy / 2, Yc + wy / 2, z1k, z2k)
            self._geom_centers = (Xc, Yc, 0.5 * (z1k + z2k))
            self._geom_sig = sig
            self._kernels = {}
            self._kernel_bytes = 0.0
        Xc, Yc, Zm = self._geom_centers
        rho = vm.getDensity(Xc, Yc, Zm)
        valid = np.isfinite(rho)

        if self.reference_density is None:
            # mean density of the surface rocks (100 m below the topography):
            # it is what the Parasnis estimate measures, and the density of the "world"
            # outside the volume that minimizes the mass jump at the edge
            rho_s = np.asarray(vm.getDensity(Xg.ravel(), Yg.ravel(), topz.ravel() + 100.0))
            rho_s = rho_s[np.isfinite(rho_s)]
            if rho_s.size == 0:
                raise ValueError("Unable to derive the surface density of the model: "
                                 "specify reference_density.")
            self.reference_density = float(np.mean(rho_s))
            warnings.warn(
                f"reference_density not specified: set to the mean density of the surface "
                f"rocks of the current model ({self.reference_density:.1f} kg/m^3) "
                "and kept constant in the subsequent calls.")
        self._drho = np.where(valid, rho - self.reference_density, 0.0)
        self._prisms = self._geom + (self._drho,)   # compatibility (x1,x2,y1,y2,z1,z2,drho)
        self._g_cache = {}

    def _check_grid_ready(self) -> None:
        if self._prisms is None:
            raise RuntimeError(
                "No density grid available: call "
                "updateDensityGrid() first."
            )

    def gravity_at(self, x: float, y: float, z: float) -> float:
        """Vertical component (microGal) of the attraction of the density
        CONTRAST D_rho = rho - reference_density at the point (x, y, z).
        It is not the absolute gravity: it is the part of the signal that
        the model can explain (the rest is removed from the data with the
        Bouguer reduction). Useful only for differences, as `delta_g` does.
        """
        self._check_grid_ready()
        from gravity_prism import prism_gz
        nzr = self._drho != 0.0
        return float(prism_gz([x, y, z], *[a[nzr] for a in self._geom], self._drho[nzr])[0])

    def _station_g(self, names) -> None:
        """Computes (in a single batch) the g_z of the stations not yet in cache."""
        self._check_grid_ready()
        new = [n for n in dict.fromkeys(names) if n not in self._g_cache]
        if not new:
            return
        from gravity_prism import prism_gz, prism_gz_unit
        ncell = self._drho.size
        need_k = [n for n in new if n not in self._kernels]
        room = int((self.max_kernel_bytes - self._kernel_bytes) // (8 * max(ncell, 1)))
        build = need_k[:max(room, 0)]
        if build:
            P = np.array([[self.stations[n].x, self.stations[n].y, self.stations[n].z]
                          for n in build])
            K = prism_gz_unit(P, *self._geom)
            for n, row in zip(build, K):
                self._kernels[n] = row
                self._kernel_bytes += row.nbytes
        for n in new:
            if n in self._kernels:
                self._g_cache[n] = float(self._kernels[n] @ self._drho)
            else:   # cache memory exhausted: direct computation on the prisms with D_rho != 0
                st = self.stations[n]
                nzr = self._drho != 0.0
                self._g_cache[n] = float(prism_gz([st.x, st.y, st.z],
                                                  *[a[nzr] for a in self._geom],
                                                  self._drho[nzr])[0])

    def delta_g(self, sta: str, ref: str) -> float:
        """Predicted gravity difference (microGal) between the station
        `sta` and the reference station `ref`, due to the density
        contrast: `gravity_at(sta) - gravity_at(ref)`. Requires
        `updateDensityGrid()` to have already been called.
        """
        if sta not in self.stations or ref not in self.stations:
            raise KeyError(f"Unknown station among ({sta!r}, {ref!r})")
        self._station_g([sta, ref])
        return self._g_cache[sta] - self._g_cache[ref]

    def predict(self) -> pd.DataFrame:
        """Returns `self.data` with an additional column,
        `delta_pred`: the predicted gravity difference (see
        `delta_g`) for each row. Useful to compute the residuals during
        an inversion. Requires `updateDensityGrid()` to have already
        been called.
        """
        df = self.data.copy()
        self._station_g(list(df["sta"]) + list(df["ref"]))
        df["delta_pred"] = [self.delta_g(s, r) for s, r in zip(df["sta"], df["ref"])]
        return df

    def __repr__(self):
        has_grid = self._prisms is not None
        n_cells = self._prisms[0].size if has_grid else 0
        return (f"GravimetryDataset({len(self.data)} observations, "
                f"{len(self.stations)} known stations, "
                f"density prisms {'ready (' + str(n_cells) + ' prisms)' if has_grid else 'not computed'}, "
                f"reference_density={self.reference_density})")
