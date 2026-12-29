# -*- coding: utf-8 -*-
"""
inversion_run.py
=================

"Inverse" module of the suite described by the author: starting from a TOML
configuration file (see `config.InversionRunConfig`) it builds the
initial velocity model, loads the OBSERVED datasets (seismic phases,
dispersion curves, H/V ratios, gravity differences), and launches the
search with model selection (`model_search.ModelSearch`), saving:

  - `{output_prefix}_mcmodels.h5`: ALL the models evaluated by the
    search, one per move (as `Inversion.save_model` already does; here
    only the output file is renamed according to the convention
    requested by the author).
  - `{output_prefix}_bestmodel.h5` / `{output_prefix}_bestmodel.toml`:
    the model with the highest probability (log_prob) found so far,
    rewritten every time a better one is found (a single model, not a
    series: the file is overwritten, not accumulated). The `.toml` is
    in the same format read by `Config`/`InversionRunConfig`
    ([projection]/[volume]/[model]), with the addition of a [fitness]
    section (see `config.format_model_toml`), so that it can be reused
    directly as the `[initial_model]` of a subsequent inversion.

Entry point: `run_inversion_from_config(config_path)`.

Implementation notes [ASSUMPTION, not specified in the original
request -- see also the notes in `config.py` above
`InversionRunConfig`]:

- The inversion TOML file has [projection]/[volume] IDENTICAL to those
  of the forward that generated the observed data (same domain, same
  projection), an [initial_model] section (initial model: `model_file`
  with priority, otherwise the nodes (x, y, z, R, Vp, VpVs, VpRho,
  vertices included, as in [model]), an [inversion] section
  (hyperparameters of the algorithm: max_iter_optimization, iter_max,
  criterion, output_prefix, mode, ...), and a list
  [[dataset]] of OBSERVED datasets (same `type` as the forward, but with
  `path` instead of the generation fields).
- `Forward` requires a SINGLE `StationList` shared by all the datasets
  (see `forward.py`): if the inversion datasets point to different
  station CSVs (e.g. seismic vs. gravimetry
  stations), they are merged into a single list
  (`_build_combined_stations`), exactly as if it were a single CSV with
  all the stations.
- For the `bestfit` and `best{criterion}` models the COMPUTED data of each
  dataset are also written, in the same format as the input file
  (`{prefix}_{tag}_{type}_{name}.csv`, `.obs` for the earthquakes), for
  direct comparison with the real data (gravimetry: raw data, i.e. with
  the reference field put back).
- The only inversion algorithm is the search with model selection
  (`model_search.ModelSearch`, BIC/AIC/AICc criterion):
  `_run_model_selection` saves the best-fit model and the one with
  minimum criterion.
"""

from __future__ import annotations

import math
import re
import os
import sys
import time
from typing import Dict, Optional

import numpy as np

from config import ConfigError, InversionRunConfig, format_model_toml, save_initial_model
from forward import Forward
from forward_run import adjust_stations_to_topography
from inversion import Inversion, VERBOSE_LOW, verbose_at_least
from stations import Station, StationList
from velocity_model import VelocityModel
from version import __version__


# ---------------------------------------------------------------------
# stations: union of all the CSVs referenced by the datasets
# ---------------------------------------------------------------------

def _build_combined_stations(cfg: InversionRunConfig) -> StationList:
    """`Forward` uses a SINGLE `StationList` for all the dataset
    types (see `forward.py`): if the inversion datasets reference
    different station CSVs, it merges them into a single object
    (a station name duplicated between two files, with different
    coordinates, is resolved in favour of the last file read and is
    reported)."""
    ref_lon, ref_lat = cfg.projection.ref_lon, cfg.projection.ref_lat
    merged: Dict[str, Station] = {}
    seen_paths = set()
    for dcfg in cfg.datasets:
        if dcfg.stations in seen_paths:
            continue
        seen_paths.add(dcfg.stations)
        sl = StationList.from_csv(dcfg.stations, ref_lon, ref_lat)
        for name, st in sl.to_dict().items():
            if name in merged and (merged[name].x, merged[name].y, merged[name].z) != (st.x, st.y, st.z):
                import warnings
                warnings.warn(
                    f"Station {name!r} present in several CSVs with different coordinates: "
                    f"using the one from {dcfg.stations!r}."
                )
            merged[name] = st
    if not merged:
        raise ValueError("No station found in the CSVs referenced by the [[dataset]] entries")
    return StationList(ref_lon, ref_lat, stations=merged)


# ---------------------------------------------------------------------
# construction of Forward from the observed datasets
# ---------------------------------------------------------------------

def _build_forward(cfg: InversionRunConfig, model: VelocityModel,
                    topo_spacing: float = 100.0) -> Forward:
    stations = _build_combined_stations(cfg)
    adjust_stations_to_topography(stations, model)
    fwd = Forward(model, stations)
    fwd.n_jobs = cfg.inversion.n_jobs  # also parallelizes the initial computation of the maps

    for dcfg in cfg.datasets:
        if dcfg.type == "earthquake":
            fwd.load_earthquake_dataset(dcfg.name, dcfg.data_file, dcfg.sigma, format=dcfg.format)
        elif dcfg.type == "dispersion":
            fwd.load_dispersion_dataset(dcfg.name, dcfg.data_file, dcfg.sigma)
        elif dcfg.type == "hv":
            fwd.load_hv_dataset(dcfg.name, dcfg.data_file, dcfg.sigma)
        elif dcfg.type == "teleseismic":
            fwd.load_teleseismic_dataset(dcfg.name, dcfg.data_file, dcfg.sigma,
                                       max_incidence=dcfg.max_incidence)
        elif dcfg.type == "gravity":
            # raw data -> residual Bouguer anomalies (extended topography,
            # seawater_density, rho0 with Parasnis L1 fit), then prisms of
            # D_rho = rho - rho0 for the forward (see gravity_bouguer.py)
            from gravity_bouguer import reduce_gravity_dataset
            ds = fwd.add_gravimetry_dataset(dcfg.name, dcfg.sigma)
            ds.load(dcfg.data_file)
            print(f"Gravimetry '{dcfg.name}': {len(ds)} measurements")
            reduce_gravity_dataset(ds, dcfg, cfg.volume, cfg.projection,
                                   topo_spacing=topo_spacing, reduce_data=dcfg.reduction,
                                   density_range=dcfg.density_range,
                                   density_step=dcfg.density_step)
            ds.updateDensityGrid()
        else:  # pragma: no cover - already validated by InversionRunConfig.from_file
            raise AssertionError(f"unknown dataset type: {dcfg.type!r}")

    return fwd


# ---------------------------------------------------------------------
# information criteria and writing of the best models
# ---------------------------------------------------------------------

def _probability_from_log(log_p: float) -> float:
    """exp(log_p), with overflow/underflow protection: it can
    legitimately come out as 0.0 for a very negative log_p (numerous
    datasets), which is precisely why the algorithm works in
    log-probability (see `inversion.Inversion.log_probability`); the
    `probability` field requested by the author in the TOML of the best model
    is therefore useful only for not-too-small values, `log_probability`
    is the numerically meaningful one in general."""
    if not np.isfinite(log_p):
        return 0.0
    if log_p > 700.0:
        return float("inf")  # exp(log_p) exceeds the float64 maximum (~1e308)
    return float(math.exp(log_p)) if log_p > -700.0 else 0.0


def _information_criteria(inv, log_p: float, k: Optional[int] = None,
                           n: Optional[int] = None) -> dict:
    """Extra entries of the [fitness] section: number of parameters
    (the amplitudes of the nodes; hypocentres and sigma_D excluded), number of
    valid data and BIC/AIC/AICc of the current model. If `k`/`n` are not
    given they are computed from the model and the current residuals."""
    if k is None:
        k = len(inv._build_coeff_params())
    if n is None:
        obs, calc, si, sd = inv._residuals()
        n = int(np.sum(np.isfinite(obs) & np.isfinite(calc) & np.isfinite(si)
                       & (si > 0) & (sd > 0)))
    m2ll = -2.0 * log_p if np.isfinite(log_p) else float("inf")
    aic = 2.0 * k + m2ll
    aicc = aic + 2.0 * k * (k + 1.0) / (n - k - 1.0) if n - k - 1 > 0 else float("inf")
    out = {"n_parameters": int(k), "n_data": int(n),
           "bic": k * math.log(n) + m2ll if n > 0 else float("inf"),
           "aic": aic, "aicc": aicc}
    # reference density rho0 of the gravimetry datasets (kg/m^3)
    for name, entry in inv.forward.gravimetry:
        rho0 = getattr(entry.dataset, "reference_density", None)
        if rho0 is not None:
            out["reference_density_" + re.sub(r"\W", "_", str(name))] = float(rho0)
    return out


def _count_models(h5_path: str) -> int:
    import h5py
    with h5py.File(h5_path, "r") as f:
        return sum(1 for k in f if k.startswith("model_"))


def _write_tagged_model(inv: Inversion, cfg: InversionRunConfig, output_prefix: str,
                         tag: str, rec: dict) -> None:
    """Writes the current model as `{prefix}_{tag}.h5/.toml` (+ hypocentres
    `{prefix}_{tag}_hypo.csv`), with the attributes of the evaluated model."""
    import h5py
    from velocity_model import _model_group_name
    h5_path = f"{output_prefix}_{tag}.h5"
    inv.model.write(h5_path, index=1)
    with h5py.File(h5_path, "a") as f:
        g = f[_model_group_name(1)]
        g.attrs["log_prob"] = float(rec["log_p"])
        g.attrs["chi2_rid"] = float(rec["chi2_rid"])
        g.attrs["k"] = int(rec["k"])
        g.attrs["n_data"] = int(rec["n"])
        g.attrs["criterion_name"] = inv.criterion
        g.attrs["criterion"] = float(rec["crit"])
        g.attrs["iteration"] = int(rec["iteration"])
    text = format_model_toml(inv.model, cfg.projection, cfg.volume,
                             probability=_probability_from_log(rec["log_p"]),
                             log_probability=rec["log_p"], iteration=rec["iteration"],
                             extra_fitness=_information_criteria(inv, rec["log_p"],
                                                                 rec["k"], rec["n"]),
                             toml_path=f"{output_prefix}_{tag}.toml")
    with open(f"{output_prefix}_{tag}.toml", "w") as f:
        f.write(text)
    if inv.use_seismic:
        entries = list(inv.forward.earthquakes)
        for name, entry in entries:
            if entry.dataset.hypocenters:
                path = (f"{output_prefix}_{tag}_hypo.csv" if len(entries) == 1
                        else f"{output_prefix}_{tag}_hypo_{name}.csv")
                entry.dataset.writeHypo(path, "csv")
    _write_predicted_datasets(inv, output_prefix, tag)


def _write_predicted_datasets(inv: Inversion, output_prefix: str, tag: str) -> None:
    """Writes, for each dataset, the data COMPUTED by the current model in
    the same format as the input file (same columns, same rows, same
    uncertainties; the observed value is replaced by the predicted one),
    so that they can be compared directly with the real data. Files:
    `{prefix}_{tag}_{type}_{name}.csv` (`.obs`, NLLOC_OBS, for the
    earthquakes). Rows/values that cannot be computed remain empty (or
    are omitted)."""

    def base(kind, name, ext="csv"):
        return f"{output_prefix}_{tag}_{kind}_{name}.{ext}"

    def write(df, path, cols):
        df[cols].to_csv(path, index=False)

    fw = inv.forward
    if inv.use_seismic:
        for name, entry in fw.dispersion:
            ds = entry.dataset
            df = ds.data.copy()
            for wave, col in (("rayleigh", "ray_group"), ("love", "love_group")):
                calc = [ds.travel_time(r.sta1, r.sta2, r.freq, wave) if np.isfinite(getattr(r, col))
                        else np.nan for r in df.itertuples()]
                df[col] = calc
                df.loc[~np.isfinite(df[col]), col + "_unc"] = np.nan
            write(df, base("dispersion", name),
                  ["sta1", "sta2", "freq", "ray_group", "ray_group_unc", "love_group", "love_group_unc"])
        for name, entry in fw.hv:
            ds = entry.dataset
            df = ds.data.copy()
            df["hv"] = [ds.hv(r.sta, r.freq) for r in df.itertuples()]
            write(df[np.isfinite(df["hv"])], base("hv", name), ["sta", "freq", "hv", "hv_unc"])
        for name, entry in fw.teleseismic:
            ds = entry.dataset
            df = ds.predict()
            df["dt"] = df["dt_pred"]
            write(df[np.isfinite(df["dt"])], base("teleseismic", name),
                  ["sta1", "sta2", "lat_e", "lon_e", "dep_e", "phase", "dt", "dt_unc"])
        for name, entry in fw.earthquakes:
            _write_predicted_earthquakes(entry.dataset, base("earthquake", name, "obs"))
    if inv.use_gravity:
        for name, entry in fw.gravimetry:
            ds = entry.dataset
            df = ds.data.copy()
            red = getattr(ds, "bouguer_reduction", None)
            raw = "delta_raw" in df.columns and red is not None
            calc = []
            for r in df.itertuples():
                d = ds.delta_g(r.sta, r.ref)
                if raw:   # the input data is raw: the reference field is put back
                    d += red.reference_difference(r.sta, r.ref, ds.reference_density)
                calc.append(d)
            df["delta"] = calc
            write(df, base("gravity", name), ["sta", "ref", "delta", "unc"])


def _write_predicted_earthquakes(ds, path: str) -> None:
    """Predicted phases (NLLOC_OBS, like the synthetic forward input): for
    each located event, each observed pick is replaced by
    located_origin + computed travel time."""
    import shutil
    import tempfile
    from obspy.core.event import Catalog, Event, Origin, Pick, WaveformStreamID
    tmp_dir = tempfile.mkdtemp(prefix="inversion_nlloc_")
    paths = []
    try:
        for ev_index, event in enumerate(ds.catalog):
            hyp = ds.hypocenters.get(ev_index)
            if hyp is None:
                continue
            ev = Event()
            for station, phase, _t_obs, s_i in ds._event_picks(event):
                if (station, phase) not in ds._tt_interp:
                    continue
                t_calc = ds.travel_time(station, phase, hyp.x, hyp.y, hyp.z)
                if not np.isfinite(t_calc):
                    continue
                pick = Pick(time=hyp.origin_time + t_calc,
                            waveform_id=WaveformStreamID(station_code=station), phase_hint=phase)
                pick.time_errors.uncertainty = s_i
                ev.picks.append(pick)
            if not ev.picks:
                continue
            ev.origins = [Origin(time=hyp.origin_time, longitude=0.0, latitude=0.0, depth=hyp.z)]
            p = os.path.join(tmp_dir, f"event_{ev_index:05d}.obs")
            Catalog(events=[ev]).write(p, format="NLLOC_OBS")
            paths.append(p)
        if paths:
            with open(path, "w") as out_f:
                for i, p in enumerate(paths):
                    if i > 0:
                        out_f.write("\n")
                    with open(p) as in_f:
                        out_f.write(in_f.read().rstrip("\n"))
                    out_f.write("\n")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_model_selection(inv, cfg: InversionRunConfig, output_prefix: str,
                          verbose: str = VERBOSE_LOW) -> None:
    """Runs `ModelSearch.search` saving: the initial model (already
    written by `save_initial_model`), the best-fit model (maximum
    log_prob = minimum misfit, `{prefix}_bestfit.*`) and the one with
    minimum criterion (`{prefix}_best{criterion}.*`), among ALL the
    evaluated models."""
    best = {"fit": None, "crit": None}
    crit_tag = f"best{inv.criterion}"

    def on_model(inv_, rec):
        if rec["log_p"] is not None and np.isfinite(rec["log_p"]):
            if best["fit"] is None or rec["log_p"] > best["fit"]:
                best["fit"] = rec["log_p"]
                _write_tagged_model(inv_, cfg, output_prefix, "bestfit", rec)
        if np.isfinite(rec["crit"]):
            if best["crit"] is None or rec["crit"] < best["crit"]:
                best["crit"] = rec["crit"]
                _write_tagged_model(inv_, cfg, output_prefix, crit_tag, rec)
                if verbose_at_least(verbose, VERBOSE_LOW):
                    print(f"  new minimum {inv_.criterion.upper()}={rec['crit']:.6g} "
                          f"(k={rec['k']}) -> {output_prefix}_{crit_tag}.*")

    inv.search(verbose=verbose, on_model=on_model)
    if verbose_at_least(verbose, VERBOSE_LOW):
        print(f"Saved: initial model {output_prefix}_initialmodel.*, best fit "
              f"{output_prefix}_bestfit.*, minimum {inv.criterion.upper()} "
              f"{output_prefix}_{crit_tag}.*; chain {inv.output_path}")


# ---------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------

def run_inversion_from_config(config_path: str, topo_spacing: float = 100.0,
                               verbose: Optional[str] = None) -> Inversion:
    """Runs the Inverse module: reads the configuration, builds the
    initial model and the observed datasets, and launches the inversion.
    Returns the `Inversion` used (handy for inspection/testing).

    `verbose`, if specified, overrides the level read from the
    [inversion] section of the TOML (`verbose = "none"/"low"/"medium"/
    "high"`, see `config.InversionParams`; default "low"). Leaving it
    at None (default) uses what is indicated in the configuration file."""
    # [FIX] with `python inversion_run.py ... | tee file.rpt` stdout is not
    # a terminal but a pipe, and Python in that case buffers it in
    # blocks (~8 KB): the verbose messages stayed in the buffer for
    # tens of minutes (or until the end of the process) without ever
    # appearing on screen. Line buffering is forced so that every print
    # appears immediately, even with pipe/tee/redirect to file (equivalent to
    # `python -u` / PYTHONUNBUFFERED=1, but without having to remember it).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):  # stream cannot be reconfigured
            pass

    cfg = InversionRunConfig.from_file(config_path)
    params = cfg.inversion
    verbose_level = params.verbose if verbose is None else verbose
    show_setup = verbose_at_least(verbose_level, VERBOSE_LOW)

    # the initial preparation (topography, FMM travel-time tables,
    # dispersion maps, density grid) can take several minutes at island
    # scale: without these messages the program would look as if it
    # were stuck.
    if show_setup:
        print(f"NIGHT {__version__} - inversion")
        print("Setup: building the initial model (topography)...")
    model = cfg.build_initial_model(topo_spacing=topo_spacing)
    if show_setup:
        print("Setup: loading datasets and computing travel-time tables/"
              "dispersion maps/density grid (may take "
              "a few minutes)...")
    t_setup = time.time()
    fwd = _build_forward(cfg, model, topo_spacing=topo_spacing)
    if show_setup:
        print(f"Setup completed in {time.time() - t_setup:.0f} s. "
              "Starting the inversion.")

    # [CLARIFIED by the author] use_seismic/use_gravity are no longer fields of the
    # TOML: they are deduced from the `type` of the datasets actually listed
    # in [[dataset]] (earthquakes/dispersion/H/V -> seismic data, gravity ->
    # gravimetric data).
    use_seismic = any(d.type in ("earthquake", "dispersion", "hv", "teleseismic") for d in cfg.datasets)
    use_gravity = any(d.type == "gravity" for d in cfg.datasets)

    inv_kwargs = dict(vp_rho=params.vp_rho, vp_vs=params.vp_vs,
                       out_dir=cfg.base_dir, run_id=params.output_prefix,
                       max_iter_optimization=params.max_iter_optimization,
                       n_jobs=params.n_jobs,
                       **{k: getattr(params, k) for k in
                          ("vpmin", "vpmax", "vsmin", "vsmax", "rhomin", "rhomax")
                          if getattr(params, k) is not None},
                       rng=np.random.default_rng(params.seed))
    for key in ("fd_rel_step", "fd_abs_floor", "linearized_tol"):
        val = getattr(params, key)
        if val is not None:
            inv_kwargs[key] = val

    # direct construction (no longer via Inversion.from_mode, which relies
    # on a numeric 'mode' index): the parametrization already comes
    # from the TOML through 'inversion_mode' (see config.InversionParams).
    from model_search import ModelSearch
    inv = ModelSearch(fwd, parameterization=params.parameterization,
                      use_seismic=use_seismic, use_gravity=use_gravity,
                      iter_max=params.iter_max,
                      criterion=params.criterion, k_max=params.k_max, temperature=params.temperature,
                      max_iter_lm=params.max_iter_lm,
                      **inv_kwargs)

    # renames the chain file according to the author's convention
    # ("{output_prefix}_mcmodels.h5" instead of the default "inversion_<run_id>.h5")
    output_prefix = os.path.join(cfg.base_dir, params.output_prefix)
    inv.output_path = f"{output_prefix}_mcmodels.h5"
    # text log file (optional)
    if params.log_file:
        inv.log_file = (params.log_file if os.path.isabs(params.log_file)
                        else os.path.join(cfg.base_dir, params.log_file))
        if show_setup:
            print(f"Search log: {inv.log_file}")

    # restore: True -> the models are appended to the existing chain
    # file; False (default) -> new file, deleting the previous one
    if os.path.exists(inv.output_path):
        if params.restore:
            n_prev = _count_models(inv.output_path)
            if show_setup:
                print(f"restore=true: appending the models to {inv.output_path} "
                      f"({n_prev} models already present).")
        else:
            os.remove(inv.output_path)
            if show_setup:
                print(f"restore=false: deleted the previous file {inv.output_path}.")
    elif params.restore and show_setup:
        print(f"restore=true but {inv.output_path} does not exist: a new one is created.")

    if show_setup and cfg.initial_model.source:
        print(f"Initial model from {cfg.initial_model.source}; "
              "the [initial_model] specifications are ignored.")

    # initial model (after the Inversion constructor, which in the
    # 'vp'/'vp_vpvs' modes fixes Vp/Rho (and Vp/Vs): it is the one the
    # chain really starts from), saved before any optimization.
    h5_init, toml_init = save_initial_model(inv.model, cfg.projection, cfg.volume, output_prefix)
    if show_setup:
        print(f"Initial model saved in {h5_init} and {toml_init}")

    _run_model_selection(inv, cfg, output_prefix, verbose=verbose_level)
    return inv


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 inversion_run.py <config_inversion.toml>")
        sys.exit(1)
    try:
        run_inversion_from_config(sys.argv[1])
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(2)
