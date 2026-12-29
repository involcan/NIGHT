# -*- coding: utf-8 -*-
"""
forward_run.py
===============

"Forward" module (generation of synthetic data) of the suite described
by the author: starting from a TOML configuration file (see `config.py`) it
builds the `VelocityModel` and, for each declared `[[dataset]]`,
generates the corresponding synthetic data (seismic phases, dispersion
curves, H/V, gravity differences), with the requested noise, if any,
and the ray files, if any.

Entry point: `run_forward(config_path)`.

Explicit implementation notes (confirmed by the author where indicated,
[ASSUMPTION] otherwise because not specified in the original
document):

- Stations above the local topography: the elevation is adjusted to the
  level of the topography itself [CONFIRMED].
- [CLARIFIED by the author, point 1] A "native" NLLOC_OBS file contains a
  single event (see `phase_io.py`): with several hypocentres, each event
  is written as a separate file in a temporary folder, then all the
  files are concatenated (separated by an empty line, as in the
  multi-event NLLOC_OBS format) into a SINGLE file at the `output` of
  the configuration; the temporary folder is removed at the end. The
  corresponding multi-event reader is in `phase_io.py`
  (`NonLinLocObsReader`, which splits on empty lines).
- Ray files (earthquake): a CSV with one row per point of the path
  (`event_id,station,phase,x,y,z`), obtained by "steepest descent" on
  the travel-time field (the same field used by
  `EarthquakeDataset.updateTT`/`travel_time`): one starts from the
  hypocentre and moves along the negative gradient of the time (towards
  the station, which is the source of the field by reciprocity) until it
  is reached [ASSUMPTION: since a ray-tracing function for body waves is
  not already implemented elsewhere, the method is chosen here and is
  independent of the rest of the package].
- Ray files (dispersion): a CSV with one row per point of the path
  (`sta1,sta2,freq,wave,x,y,z`). The (x,y) path is the shortest path on
  the topographic graph already used internally by
  `DispersionDataset.travel_time` (the same logic as
  `DispersionDataset.plotRay`); [CLARIFIED by the author, point 4] the `z`
  column is added and coincides with the topography at the corresponding
  (x,y) point (`model.getTopography(x, y)`), since the ray of the surface
  waves travels on the topography.
- Teleseisms: the output file has the header
  `sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc`; dt = T(sta1)-T(sta2) for
  all the pairs of stations, for each teleseism of the CSV `events`
  (columns lat_e,lon_e,dep_e) and each phase of `phases` (TauP + eikonal
  from the station to the base of the model, see `TeleseismicDataset`),
  plus noise N(0, dt_unc).
- H/V: the output file has the header `sta,freq,hv,hv_unc`. The synthetic
  value is the ellipticity |H/V| of the fundamental Rayleigh mode on the
  1D profile below each station (`HVDataset`), plus Gaussian noise
  N(0, hv_unc); `hv_unc` is written in the column of the same name.
- Gravity: [CLARIFIED by the author, point 3] the `g_unc` parameter of the
  dataset (default 0.0, see `config.GravityDatasetConfig`) is the
  amplitude of the Gaussian noise N(0, g_unc) added to `delta`; the same
  value is written in the `unc` column of the output file.
"""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from obspy import UTCDateTime
from obspy.core.event import Catalog, Event, Origin, Pick, WaveformStreamID

from config import (ConfigError, Config, EarthquakeDatasetConfig, DispersionDatasetConfig,
                    HVDatasetConfig, TeleseismicDatasetConfig,
                    GravityDatasetConfig, save_initial_model)
from datasets import EarthquakeDataset, DispersionDataset, GravimetryDataset, HVDataset, TeleseismicDataset
from stations import StationList, adjust_stations_to_topography
from velocity_model import VelocityModel

_DEFAULT_ORIGIN_TIME = "1970-01-01T00:00:00.00"


# ---------------------------------------------------------------------
# shared utilities
# ---------------------------------------------------------------------

def _load_stations_with_statics(path: str, ref_lon: float, ref_lat: float
                                 ) -> Tuple[StationList, Dict[str, Tuple[float, float]]]:
    """Loads the stations (see `StationList.from_csv`) and, if present
    in the same file, the optional columns `p_static`/`s_static` as
    station corrections to be added to the synthetic data."""
    stations = StationList.from_csv(path, ref_lon, ref_lat)
    statics: Dict[str, Tuple[float, float]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        has_p = "p_static" in fieldnames
        has_s = "s_static" in fieldnames
        if not has_p and not has_s:
            return stations, statics
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            p_static = float(row["p_static"]) if has_p and row.get("p_static") else 0.0
            s_static = float(row["s_static"]) if has_s and row.get("s_static") else 0.0
            statics[name] = (p_static, s_static)
    return stations, statics


# ---------------------------------------------------------------------
# earthquake: generation of synthetic phases
# ---------------------------------------------------------------------

def _read_hypocenters(path: str, projection) -> List[Tuple[UTCDateTime, float, float, float]]:
    """Reads the CSV `date-time,longitude,latitude,depth` and returns
    a list of (origin_time, x, y, z) in the local Cartesian system
    (same `[projection]` as the whole model -- confirmed by the author).
    `depth` is already the depth with respect to sea level, so it
    coincides with `z` (confirmed by the author)."""
    local = StationList(projection.ref_lon, projection.ref_lat)
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        has_dt = "date-time" in fieldnames or "date_time" in fieldnames
        dt_key = "date-time" if "date-time" in fieldnames else "date_time"
        required = {"longitude", "latitude", "depth"}
        missing = required - fieldnames
        if missing:
            raise ValueError(f"{path!r}: missing columns {missing} (found {fieldnames})")
        for row in reader:
            dt_str = row.get(dt_key) if has_dt else None
            origin_time = UTCDateTime(dt_str) if dt_str else UTCDateTime(_DEFAULT_ORIGIN_TIME)
            lon, lat, depth = float(row["longitude"]), float(row["latitude"]), float(row["depth"])
            x, y = local.project(lon, lat)
            out.append((origin_time, float(x), float(y), float(depth)))
    return out


def _trace_ray_fd(ds: EarthquakeDataset, station: str, phase: str,
                   x0: float, y0: float, z0: float,
                   max_steps: int = 2000) -> Optional[np.ndarray]:
    """Traces the ray path from the hypocentre (x0,y0,z0) to the
    station by "steepest descent" on the travel-time field (see
    module note): at each step one moves along the negative gradient of
    T (estimated by finite differences through `ds.travel_time`), i.e.
    towards decreasing times -- which is towards the station, since the
    field has the station as source (T=0 there).
    Returns None if the starting point is not reachable.
    """
    st = ds.stations[station]
    dst = np.array([st.x, st.y, st.z], dtype=float)
    h = float(ds.velocity_model.DB) / 2.0
    pos = np.array([x0, y0, z0], dtype=float)

    t0 = ds.travel_time(station, phase, *pos)
    if not np.isfinite(t0):
        return None

    path = [pos.copy()]
    for _ in range(max_steps):
        if np.linalg.norm(pos - dst) < h:
            path.append(dst.copy())
            break
        grad = np.zeros(3)
        ok = True
        for k in range(3):
            dp, dm = pos.copy(), pos.copy()
            dp[k] += h
            dm[k] -= h
            tp = ds.travel_time(station, phase, *dp)
            tm = ds.travel_time(station, phase, *dm)
            if not (np.isfinite(tp) and np.isfinite(tm)):
                ok = False
                break
            grad[k] = (tp - tm) / (2.0 * h)
        if not ok:
            break
        norm = np.linalg.norm(grad)
        if norm < 1e-12:
            break
        pos = pos + h * (-grad / norm)
        path.append(pos.copy())
    return np.array(path)


def generate_earthquake_dataset(model: VelocityModel, projection,
                                 cfg: EarthquakeDatasetConfig,
                                 rng: np.random.Generator) -> None:
    if cfg.output_format.upper() != "NLLOC":
        raise NotImplementedError(
            f"output_format={cfg.output_format!r} not yet supported "
            "(only 'NLLOC' for now, confirmed by the author)."
        )

    stations, statics = _load_stations_with_statics(
        cfg.stations, projection.ref_lon, projection.ref_lat
    )
    adjust_stations_to_topography(stations, model)

    hypocenters = _read_hypocenters(cfg.hypocenters, projection)
    if not hypocenters:
        raise ValueError(f"No hypocentre read from {cfg.hypocenters!r}")

    ds = EarthquakeDataset(stations, model, phases=("P", "S"), auto_build_tt=True)

    rays_rows: List[dict] = []

    # [CLARIFIED by the author, point 1] each event is written as a separate
    # NLLOC_OBS file in a temporary folder, then all the files are
    # concatenated into a single file at cfg.output (see the module
    # docstring).
    tmp_dir = tempfile.mkdtemp(prefix="forward_nlloc_")
    try:
        event_paths: List[str] = []
        for ev_index, (origin_time, x, y, z) in enumerate(hypocenters):
            event = Event()
            for st in stations:
                p_static, s_static = statics.get(st.name, (0.0, 0.0))
                for phase, prob, err, static in (
                    ("P", cfg.p_prob, cfg.p_err, p_static),
                    ("S", cfg.s_prob, cfg.s_err, s_static),
                ):
                    if rng.uniform() > prob:
                        continue
                    t_calc = ds.travel_time(st.name, phase, x, y, z)
                    if not np.isfinite(t_calc):
                        continue
                    noise = rng.normal(0.0, err) if err > 0 else 0.0
                    pick_time = origin_time + t_calc + noise + static
                    pick = Pick(time=pick_time,
                                waveform_id=WaveformStreamID(station_code=st.name),
                                phase_hint=phase)
                    pick.time_errors.uncertainty = err
                    event.picks.append(pick)

                    if cfg.rays:
                        path = _trace_ray_fd(ds, st.name, phase, x, y, z)
                        if path is not None:
                            for px, py, pz in path:
                                rays_rows.append({
                                    "event_id": ev_index, "station": st.name,
                                    "phase": phase, "x": px, "y": py, "z": pz,
                                })

            if not event.picks:
                warnings.warn(f"Event {ev_index}: no phase generated (all outside the "
                               "domain or discarded by probability).")
                continue

            event.origins = [Origin(time=origin_time, longitude=0.0, latitude=0.0, depth=z)]
            tmp_path = os.path.join(tmp_dir, f"event_{ev_index:04d}.obs")
            Catalog(events=[event]).write(tmp_path, format="NLLOC_OBS")
            event_paths.append(tmp_path)

        if not event_paths:
            warnings.warn("No event generated phases: no output file written.")
        else:
            os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
            with open(cfg.output, "w") as out_f:
                for i, p in enumerate(event_paths):
                    if i > 0:
                        out_f.write("\n")  # multi-event separator (empty line)
                    with open(p) as in_f:
                        out_f.write(in_f.read().rstrip("\n"))
                    out_f.write("\n")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if cfg.rays and rays_rows:
        os.makedirs(os.path.dirname(cfg.rays) or ".", exist_ok=True)
        with open(cfg.rays, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["event_id", "station", "phase", "x", "y", "z"])
            writer.writeheader()
            writer.writerows(rays_rows)


# ---------------------------------------------------------------------
# dispersion: generation of synthetic group curves
# ---------------------------------------------------------------------

def _read_pairs(path: str) -> List[Tuple[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"sta1", "sta2"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path!r}: missing columns {missing}")
        return [(row["sta1"].strip(), row["sta2"].strip()) for row in reader]


def generate_dispersion_dataset(model: VelocityModel, projection,
                                 cfg: DispersionDatasetConfig,
                                 rng: np.random.Generator) -> None:
    stations = StationList.from_csv(cfg.stations, projection.ref_lon, projection.ref_lat)
    adjust_stations_to_topography(stations, model)

    if cfg.pairs:
        pairs = _read_pairs(cfg.pairs)
    else:
        names = stations.names
        pairs = [(names[i], names[j]) for i in range(len(names))
                  for j in range(i + 1, len(names))]

    if cfg.frequencies is not None:
        freqs = list(cfg.frequencies)
    else:
        freqs = [1.0 / p for p in cfg.periods]

    ds = DispersionDataset(stations, model)
    # updateGroupVelocityMaps() deduces the range of periods to compute
    # from `self.data['freq']` (designed for the "inversion" case, data
    # already observed): here, generating the data from scratch,
    # `self.data` is populated with only the requested frequencies
    # before calling it, so that the range of periods covered is
    # exactly the one requested by the configuration
    # [ASSUMPTION/adaptation for the Forward module].
    import pandas as pd
    ds.data = pd.DataFrame({
        "sta1": [pairs[0][0]] * len(freqs), "sta2": [pairs[0][1]] * len(freqs),
        "freq": freqs, "ray_group": np.nan, "ray_group_unc": np.nan,
        "love_group": np.nan, "love_group_unc": np.nan,
    })
    ds.updateGroupVelocityMaps()

    rows = []
    rays_rows = []
    for sta1, sta2 in pairs:
        for freq in freqs:
            row = {"sta1": sta1, "sta2": sta2, "freq": freq,
                   "ray_group": np.nan, "ray_group_unc": cfg.r_unc,
                   "love_group": np.nan, "love_group_unc": cfg.l_unc}
            for wave, unc, col in (("rayleigh", cfg.r_unc, "ray_group"),
                                    ("love", cfg.l_unc, "love_group")):
                t_calc = ds.travel_time(sta1, sta2, freq, wave=wave)
                if np.isfinite(t_calc):
                    noise = rng.normal(0.0, unc) if unc > 0 else 0.0
                    row[col] = t_calc + noise
                    if cfg.rays:
                        path_xy = ds._shortest_path_xy(wave, 1.0 / freq, sta1, sta2)
                        if path_xy is not None:
                            for px, py in path_xy:
                                # [CLARIFIED by the author, point 4] z coincides with
                                # the topography at the corresponding point.
                                pz = model.getTopography(px, py)
                                rays_rows.append({"sta1": sta1, "sta2": sta2,
                                                   "freq": freq, "wave": wave,
                                                   "x": px, "y": py, "z": pz})
            rows.append(row)

    os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
    with open(cfg.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sta1", "sta2", "freq", "ray_group",
                                                "ray_group_unc", "love_group", "love_group_unc"])
        writer.writeheader()
        # wave not computable (e.g. Love in a homogeneous model, which has
        # no Love waves): value AND uncertainty remain empty cells
        for row in rows:
            for col in ("ray_group", "love_group"):
                if not np.isfinite(row[col]):
                    row[col] = ""
                    row[col + "_unc"] = ""
        writer.writerows(rows)

    if cfg.rays and rays_rows:
        os.makedirs(os.path.dirname(cfg.rays) or ".", exist_ok=True)
        with open(cfg.rays, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sta1", "sta2", "freq", "wave", "x", "y", "z"])
            writer.writeheader()
            writer.writerows(rays_rows)


# ---------------------------------------------------------------------
# hv: generation of synthetic H/V ratios (Rayleigh ellipticity)
# ---------------------------------------------------------------------

def generate_hv_dataset(model: VelocityModel, projection,
                         cfg: HVDatasetConfig, rng: np.random.Generator) -> None:
    stations = StationList.from_csv(cfg.stations, projection.ref_lon, projection.ref_lat)
    adjust_stations_to_topography(stations, model)

    if cfg.frequencies is not None:
        freqs = list(cfg.frequencies)
    else:
        freqs = [1.0 / p for p in cfg.periods]

    import pandas as pd
    ds = HVDataset(stations, model)
    names = stations.names
    ds.data = pd.DataFrame({
        "sta": [n for n in names for _ in freqs],
        "freq": [f for _ in names for f in freqs],
        "hv": np.nan, "hv_unc": cfg.hv_unc,
    })
    ds.updateEllipticity()

    rows = []
    for sta in names:
        for freq in freqs:
            hv = ds.hv(sta, freq)
            if not np.isfinite(hv):
                continue  # not computable: the row is not written
            noise = rng.normal(0.0, cfg.hv_unc) if cfg.hv_unc > 0 else 0.0
            rows.append({"sta": sta, "freq": freq, "hv": hv + noise, "hv_unc": cfg.hv_unc})

    os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
    with open(cfg.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sta", "freq", "hv", "hv_unc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"synthetic H/V: {len(rows)} values ({len(names)} stations x {len(freqs)} frequencies) -> {cfg.output}")


# ---------------------------------------------------------------------
# teleseismic: synthetic arrival-time differences between pairs of stations
# ---------------------------------------------------------------------

def generate_teleseismic_dataset(model: VelocityModel, projection,
                                 cfg: TeleseismicDatasetConfig,
                                 rng: np.random.Generator) -> None:
    """Writes the CSV `sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc` with ALL
    the pairs of stations (i<j) for each teleseism of `cfg.events` and each
    phase of `cfg.phases`. dt = T(sta1) - T(sta2) plus noise N(0, dt_unc).
    The rows with a dt that cannot be computed (no TauP arrival,
    evanescent) are skipped."""
    import itertools
    import pandas as pd
    stations = StationList.from_csv(cfg.stations, projection.ref_lon, projection.ref_lat)
    adjust_stations_to_topography(stations, model)
    events = TeleseismicDataset.read_events(cfg.events)
    names = stations.names
    pairs = list(itertools.combinations(names, 2))

    rows = []
    for ev in events.itertuples():
        for ph in cfg.phases:
            for a, b in pairs:
                rows.append({"sta1": a, "sta2": b, "lat_e": ev.lat_e, "lon_e": ev.lon_e,
                             "dep_e": ev.dep_e, "phase": ph, "dt": np.nan,
                             "dt_unc": cfg.dt_unc})
    ds = TeleseismicDataset(stations, model, earth_model=cfg.earth_model,
                            max_incidence=cfg.max_incidence)
    ds.set_data(pd.DataFrame(rows))
    ds.updateTT()
    pred = ds.predict()

    out = pred[np.isfinite(pred["dt_pred"])].copy()
    noise = rng.normal(0.0, cfg.dt_unc, len(out)) if cfg.dt_unc > 0 else 0.0
    out["dt"] = out["dt_pred"] + noise
    cols = ["sta1", "sta2", "lat_e", "lon_e", "dep_e", "phase", "dt", "dt_unc"]
    os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
    out[cols].to_csv(cfg.output, index=False)
    print(f"Synthetic teleseismic: {len(out)} dt ({len(events)} teleseisms x {len(cfg.phases)} phases "
          f"x {len(pairs)} pairs; {len(pred) - len(out)} skipped) -> {cfg.output}")


# ---------------------------------------------------------------------
# gravity: generation of synthetic gravity differences
# ---------------------------------------------------------------------

def generate_gravity_dataset(model: VelocityModel, projection,
                              cfg: GravityDatasetConfig,
                              rng: np.random.Generator,
                              volume=None, topo_spacing: float = 100.0) -> None:
    """Synthetic gravity differences.

    The synthetic "world" has density `reference_density` (rho0)
    everywhere outside the volume and below the volume, sea water
    (`seawater_density`) above the sea floor, and the density of the
    model inside the volume. The model signal is the attraction of
    D_rho = rho - rho0 (prisms, see `GravimetryDataset`).

    - `raw = true` (default): the file contains the RAW data, i.e. the
      D_rho signal plus the normal gravity (latitude, free air) and the
      effect of extended topography/Bouguer/sea, computed as in the
      inversion reduction (`gravity_bouguer.py`). The extended topography
      is read from `[volume].topography` (as in the inversion).
    - `raw = false`: only the D_rho signal (residual Bouguer anomaly).
    """
    from gravity_bouguer import build_bouguer_reduction, reduction_kwargs

    stations = StationList.from_csv(cfg.stations, projection.ref_lon, projection.ref_lat)
    adjust_stations_to_topography(stations, model)

    if cfg.ref not in stations:
        raise ValueError(f"Reference station {cfg.ref!r} not present in {cfg.stations!r}")

    ds = GravimetryDataset(stations, model, reference_density=cfg.reference_density,
                            auto_build_grid=True)
    rho0 = ds.reference_density
    print(f"Synthetic gravimetry: reference_density = {rho0:.1f} kg/m^3, "
          f"seawater_density = {cfg.seawater_density:g} kg/m^3, "
          f"{'raw data' if cfg.raw else 'residual Bouguer anomaly'}")

    red = None
    if cfg.raw:
        topo = volume.topography if volume is not None else None
        kw = reduction_kwargs(cfg)
        kw.setdefault("near_spacing", topo_spacing)
        red = build_bouguer_reduction(stations, model, topography_path=topo,
                                      ref_lon=projection.ref_lon, ref_lat=projection.ref_lat,
                                      verbose=True, **kw)

    rows = []
    for st in stations:
        if st.name == cfg.ref:
            continue
        delta = ds.delta_g(st.name, cfg.ref)
        if red is not None:
            delta += red.reference_difference(st.name, cfg.ref, rho0)
        # [CLARIFIED by the author, point 3] g_unc is the amplitude of the
        # Gaussian noise added to the synthetic data; the same value goes
        # into the 'unc' column of the output file.
        if cfg.g_unc > 0:
            delta = delta + float(rng.normal(0.0, cfg.g_unc))
        rows.append({"sta": st.name, "ref": cfg.ref, "delta": delta, "unc": cfg.g_unc})

    os.makedirs(os.path.dirname(cfg.output) or ".", exist_ok=True)
    with open(cfg.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sta", "ref", "delta", "unc"])
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------

def run_forward(config_path: str, seed: Optional[int] = None,
                 topo_spacing: float = 100.0,
                 output_prefix: Optional[str] = None) -> Config:
    """Runs the Forward module: reads the configuration, builds the
    `VelocityModel`, and generates the synthetic data for each declared
    `[[dataset]]`. Returns the `Config` used (handy for inspection/testing).

    The model used is saved in `{output_prefix}_initialmodel.h5` and
    `{output_prefix}_initialmodel.toml`. The forward configuration file
    has no output prefix, so, if `output_prefix` is omitted, the path of
    the configuration file without extension is used (e.g.
    `config.toml` -> `config_initialmodel.h5`).
    """
    cfg = Config.from_file(config_path)
    model = cfg.build_velocity_model(topo_spacing=topo_spacing)
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.abspath(config_path))[0]
    h5_path, toml_path = save_initial_model(model, cfg.projection, cfg.volume, output_prefix)
    print(f"Initial model saved in {h5_path} and {toml_path}")
    rng = np.random.default_rng(seed)

    for dtype, dcfg in cfg.datasets:
        if dtype == "earthquake":
            generate_earthquake_dataset(model, cfg.projection, dcfg, rng)
        elif dtype == "dispersion":
            generate_dispersion_dataset(model, cfg.projection, dcfg, rng)
        elif dtype == "hv":
            generate_hv_dataset(model, cfg.projection, dcfg, rng)
        elif dtype == "teleseismic":
            generate_teleseismic_dataset(model, cfg.projection, dcfg, rng)
        elif dtype == "gravity":
            generate_gravity_dataset(model, cfg.projection, dcfg, rng,
                                      volume=cfg.volume, topo_spacing=topo_spacing)
        else:  # pragma: no cover - already validated by Config.from_file
            raise AssertionError(f"unknown dataset type: {dtype!r}")

    return cfg


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python3 forward_run.py <config.toml>")
        sys.exit(1)
    from version import __version__
    print(f"NIGHT {__version__} - forward")
    try:
        run_forward(sys.argv[1])
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(2)
