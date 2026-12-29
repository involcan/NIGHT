# -*- coding: utf-8 -*-
"""
config.py
=========

Reading of the TOML configuration file shared by the 3 modules of the
software (Forward, Inverse, PostProc), according to the author's
specification: a `[projection]` section (reference of the local
projection), a `[volume]` section (model extent + topography), a
`[model]` section with the model nodes (parallel lists `x`, `y`, `z`,
`R`, `Vp`, `VpVs`, `VpRho`, which must include the 8 vertices with
R = 0), and a `[[dataset]]` list of datasets (of type "earthquake",
"dispersion", "hv", "teleseismic" or "gravity").

The same file can be used by the 3 modules even if some information is
useless for one or the other: this module reads and validates the WHOLE
structure (it is therefore common), while the individual fields used
(e.g. `hypocenters`/`p_prob`/... for "earthquake") are interpreted by
the module that uses them (for now only Forward, see `forward_run.py`).

[IMPLEMENTATION DECISION, confirmed by the author] `Zvol` can be specified as
`[zmin, zmax]` (as in the original specification) or as a single value
`zmax`: in both cases only the last element is used as the `zmax` of the
`VelocityModel` -- `zmin` is never needed explicitly (it is deduced from
the topography, confirmed by the author) and is therefore accepted but ignored
if present, for compatibility with the syntax of the original
specification.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from typing import List, Optional, Tuple

import numpy as np

from velocity_model import KERNELS, N_CORNERS, VelocityModel
from inversion import (PARAM_VP, PARAM_VP_VPVS, PARAM_FULL,
                        VERBOSE_NONE, VERBOSE_LOW, VERBOSE_MEDIUM, VERBOSE_HIGH, VERBOSE_HIGHEST)


class ConfigError(ValueError):
    """Error in the configuration file (unknown parameter, missing section,
    invalid value). Stops the execution."""


def _check_keys(where: str, d: dict, allowed, extra_hint: Optional[dict] = None) -> None:
    """Checks that `d` contains only allowed keys; otherwise raises
    `ConfigError` listing ALL the unknown keys, with a suggestion
    ("did you mean ...") when there is a similar one. `extra_hint` maps
    disallowed keys to a specific message."""
    import difflib
    allowed = sorted(set(allowed))
    problems = []
    for key in d:
        if key in allowed:
            continue
        if extra_hint and key in extra_hint:
            problems.append(f"'{key}': {extra_hint[key]}")
            continue
        close = difflib.get_close_matches(key, allowed, n=1, cutoff=0.6)
        if not close:  # comparison without capitals/underscores
            norm = {a.lower().replace("_", ""): a for a in allowed}
            k2 = str(key).lower().replace("_", "")
            close = [norm[k2]] if k2 in norm else []
        hint = f" (did you mean '{close[0]}'?)" if close else ""
        problems.append(f"'{key}'{hint}")
    if problems:
        raise ConfigError(
            f"{where}: unknown parameter(s): " + "; ".join(problems)
            + f". Allowed parameters: {', '.join(allowed)}"
        )


# : default of the Vp/Vs and Vp/Rho amplitudes (Vp is mandatory)
_AMPLITUDE_DEFAULTS = dict(VpVs=1.73, VpRho=2.0)


@dataclass
class ProjectionConfig:
    """`[projection]` section: reference point (centre of the local
    projection, used for ALL the points of the model -- stations,
    hypocentres, topography -- confirmed by the author)."""
    ref_lat: float
    ref_lon: float

    @classmethod
    def from_toml(cls, d: dict) -> "ProjectionConfig":
        _check_keys("[projection]", d, ["reference"])
        if "reference" not in d:
            raise ValueError("Section [projection]: the 'reference' field is missing")
        ref = d["reference"]
        if len(ref) != 2:
            raise ValueError(
                "[projection].reference must have the form [latitude, longitude]"
            )
        lat, lon = ref
        return cls(ref_lat=float(lat), ref_lon=float(lon))


@dataclass
class VolumeConfig:
    """`[volume]` section: model extent and topography.

    `DB`/`DSH`/`DSV`/`DG` are the spacings of the internal grids of
    `VelocityModel` (body-wave times, surface-wave/dispersion times,
    gravity): if absent from the TOML the defaults of `VelocityModel`
    are used (designed for local models, of the order of a few km).
    [ASSUMPTION] For regional-scale models (tens of km, e.g. a whole
    island) they almost always have to be widened explicitly, otherwise
    the internal 3D grids become huge and the computation becomes
    impractical; for this reason they are exposed here instead of
    remaining hardcoded."""
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmax: float
    topography: Optional[str] = None  # None -> flat topography at elevation 0
    DB: Optional[float] = None
    DSH: Optional[float] = None
    DSV: Optional[float] = None
    DG: Optional[float] = None

    @classmethod
    def from_toml(cls, d: dict, base_dir: str) -> "VolumeConfig":
        _check_keys("[volume]", d, ["Xvol", "Yvol", "Zvol", "topography",
                                     "DB", "DSH", "DSV", "DG"])
        for key in ("Xvol", "Yvol", "Zvol"):
            if key not in d:
                raise ValueError(f"Section [volume]: the '{key}' field is missing")
        xmin, xmax = d["Xvol"]
        ymin, ymax = d["Yvol"]
        zvol = d["Zvol"]
        # Zvol can be [zmin, zmax] or just zmax (zmin deduced from the
        # topography, never needed explicitly -- see module note)
        zmax = float(zvol[-1]) if isinstance(zvol, (list, tuple)) else float(zvol)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("[volume]: Xvol/Yvol must have max > min")
        topography = d.get("topography")
        if topography is not None:
            topography = _resolve_path(topography, base_dir)
        return cls(xmin=float(xmin), xmax=float(xmax),
                   ymin=float(ymin), ymax=float(ymax), zmax=zmax,
                   topography=topography,
                   DB=float(d["DB"]) if "DB" in d else None,
                   DSH=float(d["DSH"]) if "DSH" in d else None,
                   DSV=float(d["DSV"]) if "DSV" in d else None,
                   DG=float(d["DG"]) if "DG" in d else None)


@dataclass
class NodeConfig:
    """A free node: normalized position, radius (m) and amplitudes."""
    x: float
    y: float
    z: float
    radius: float
    Vp: float
    VpVs: float
    VpRho: float


# : tolerance with which a normalized coordinate is considered 0 or 1
_VERTEX_TOL = 1e-9


def _vertex_index(x: float, y: float, z: float) -> Optional[int]:
    """Index (0..7) of the vertex with normalized coordinates (x, y, z), in the order
    of `VelocityModel` (z'=0 then z'=1; in each plane (x',y') = (0,0),(1,0),(0,1),(1,1)),
    or None if the point is not a vertex (at least one coordinate different from 0 and 1)."""
    bits = []
    for c in (x, y, z):
        if abs(c) <= _VERTEX_TOL:
            bits.append(0)
        elif abs(c - 1.0) <= _VERTEX_TOL:
            bits.append(1)
        else:
            return None
    return bits[0] + 2 * bits[1] + 4 * bits[2]


@dataclass
class ModelConfig:
    """Model as a weighted average of radial kernels. In the TOML:

        [model]
        kernel = "gaussian"      # optional: gaussian (default), exponential,
                                 #   inverse_quadratic, inverse_multiquadric
        x = [...]                # one element per node; normalized coordinates in [0, 1]
        y = [...]                #   (z' = 0 at the topography, z' = 1 at the base)
        z = [...]
        R = [...]                # radius (m); 0 for the nodes at the vertices = determined automatically
        Vp = [...]               # amplitudes (m/s)
        VpVs = [...]             # optional (default 1.73)
        VpRho = [...]            # optional (default 2.0)

    The nodes with R = 0 are the vertices (x, y, z in {0, 1}): the list must contain all 8 of them,
    each once. All the other nodes have R > 0 (even if their position coincides
    with a corner). The order in the list is free: internally the vertices
    are put first (order of `VelocityModel`) and the other nodes follow them in the given
    order. `Vp`, `VpVs`, `VpRho` can also be scalars (equal for all the nodes)."""
    # : amplitudes of the 8 vertices, in the order of `VelocityModel`
    Vp: List[float]
    VpVs: List[float]
    VpRho: List[float]
    kernel: str = "gaussian"
    # : nodes not at the vertices
    nodes: List[NodeConfig] = field(default_factory=list)

    @classmethod
    def from_toml(cls, where: str, d: dict) -> "ModelConfig":
        _check_keys(where, d, ["kernel", "x", "y", "z", "R", "Vp", "VpVs", "VpRho"],
                    extra_hint={
                        "nodes": "the nodes section no longer exists: list ALL the nodes (also the "
                                 "vertices) in x, y, z, R, Vp, VpVs, VpRho inside the model section",
                        "radius": "the radius is called 'R'",
                        "corner_radius": "the radius of the vertices is automatic: write R = 0 for the vertices",
                    })
        for key in ("x", "y", "z", "R", "Vp"):
            if key not in d:
                raise ConfigError(f"{where}: '{key}' is missing")
        kernel = str(d.get("kernel", "gaussian")).strip().lower()
        if kernel not in KERNELS:
            raise ConfigError(f"{where}: kernel={d.get('kernel')!r}: expected one of {list(KERNELS)}")

        def _col(key):
            v = d.get(key, _AMPLITUDE_DEFAULTS.get(key))
            try:
                return np.atleast_1d(np.asarray(v, dtype=float))
            except (TypeError, ValueError):
                raise ConfigError(f"{where}: '{key}' must be a list of numbers") from None

        cols = {k: _col(k) for k in ("x", "y", "z", "R", "Vp", "VpVs", "VpRho")}
        n = cols["x"].size
        for key, v in cols.items():
            if v.ndim != 1:
                raise ConfigError(f"{where}: '{key}' must be a list of numbers")
            if v.size == 1 and n > 1 and key in ("Vp", "VpVs", "VpRho"):
                cols[key] = np.full(n, v[0])
            elif v.size != n:
                raise ConfigError(f"{where}: '{key}' has {v.size} values but 'x' has {n}: "
                                  "x, y, z, R, Vp, VpVs, VpRho must have one element per node")
        for key in ("x", "y", "z"):
            if np.any((cols[key] < -_VERTEX_TOL) | (cols[key] > 1.0 + _VERTEX_TOL)):
                raise ConfigError(f"{where}: '{key}' is a normalized coordinate, it must lie in [0, 1]")

        corner = [None] * N_CORNERS
        free: List[NodeConfig] = []
        for i in range(n):
            xi, yi, zi = (float(cols[k][i]) for k in ("x", "y", "z"))
            R = float(cols["R"][i])
            amps = [float(cols[k][i]) for k in ("Vp", "VpVs", "VpRho")]
            if R < 0.0:
                raise ConfigError(f"{where}: node {i + 1} has R = {R:g}: the radius cannot be negative")
            if R == 0.0:
                # R = 0 identifies a vertex (automatic radius): it must lie on a corner
                iv = _vertex_index(xi, yi, zi)
                if iv is None:
                    raise ConfigError(
                        f"{where}: node {i + 1} (x, y, z) = ({xi:g}, {yi:g}, {zi:g}) has R = 0, "
                        "a value reserved for the vertices (x, y, z in {0, 1}); an internal node has R > 0 (metres)")
                if corner[iv] is not None:
                    raise ConfigError(
                        f"{where}: the vertex (x, y, z) = ({xi:g}, {yi:g}, {zi:g}) is repeated "
                        f"(nodes {corner[iv][0] + 1} and {i + 1})")
                corner[iv] = (i, amps)
            else:
                # R > 0: free node (even if its position coincides with a corner)
                free.append(NodeConfig(xi, yi, zi, R, *amps))
        missing = [k for k in range(N_CORNERS) if corner[k] is None]
        if missing:
            txt = ", ".join(f"({k % 2}, {(k // 2) % 2}, {k // 4})" for k in missing)
            raise ConfigError(
                f"{where}: {len(missing)} of the {N_CORNERS} vertices of the model are missing; missing (x, y, z): "
                f"{txt}. All {N_CORNERS} vertices are required (x, y, z in {{0, 1}}, with R = 0)")
        return cls(Vp=[c[1][0] for c in corner], VpVs=[c[1][1] for c in corner],
                   VpRho=[c[1][2] for c in corner], kernel=kernel, nodes=free)


@dataclass
class EarthquakeDatasetConfig:
    hypocenters: str
    stations: str
    p_prob: float = 1.0
    s_prob: float = 1.0
    p_err: float = 0.01
    s_err: float = 0.01
    output_format: str = "NLLOC"
    output: str = ""
    rays: Optional[str] = None


@dataclass
class DispersionDatasetConfig:
    stations: str
    pairs: Optional[str] = None
    frequencies: Optional[List[float]] = None
    periods: Optional[List[float]] = None
    r_unc: float = 0.0
    l_unc: float = 0.0
    output: str = ""
    rays: Optional[str] = None


@dataclass
class HVDatasetConfig:
    """Synthetic dataset of H/V ratios (Rayleigh ellipticity)."""
    stations: str
    frequencies: Optional[List[float]] = None
    periods: Optional[List[float]] = None
    # : uncertainty (absolute, dimensionless) of H/V: Gaussian noise
    # : N(0, hv_unc) added to the synthetic value, and value written in the
    # : 'hv_unc' column of the output file
    hv_unc: float = 0.0
    output: str = ""


@dataclass
class TeleseismicDatasetConfig:
    """Synthetic dataset of teleseismic arrival-time differences.
    The forward uses ALL the pairs of stations and all the teleseisms of the
    `events` file (CSV with columns lat_e,lon_e,dep_e), for each phase."""
    stations: str
    events: str
    phases: List[str] = field(default_factory=lambda: ["P"])
    # : Gaussian noise N(0, dt_unc) on the synthetic dt, written in 'dt_unc'
    dt_unc: float = 0.0
    earth_model: str = "iasp91"
    max_incidence: float = 40.0     # degrees; events with a larger angle at the base are ignored
    output: str = ""


@dataclass
class GravityDatasetConfig:
    stations: str
    ref: str = ""
    output: str = ""
    # : [CLARIFIED by the author] used to add Gaussian noise
    # : N(0, g_unc) to 'delta' in the synthetic data (default 0.0, no
    # : noise); the same g_unc value is written in the 'unc' column
    # : of the output file (see `forward_run.generate_gravity_dataset`).
    g_unc: float = 0.0
    # : reference mean density rho0 (kg/m^3) of the synthetic world: outside
    # : the volume the density is rho0 and inside the forward uses D_rho = rho - rho0.
    # : None -> mean density of the surface rocks of the model.
    reference_density: Optional[float] = None
    # : sea water density (kg/m^3), also used in the inversion
    seawater_density: float = 1025.0
    # : True (default) -> the output file contains the RAW data (normal
    # : gravity + topography/sea effect + D_rho), to be reduced later
    # : in the inversion; False -> only the residual Bouguer anomaly (D_rho).
    raw: bool = True
    # : options of the extended topography/curvature (None -> default of gravity_bouguer.py)
    earth_curvature: bool = True
    topo_radius: Optional[float] = None
    topo_far_spacing: Optional[float] = None
    topo_near_spacing: Optional[float] = None
    topo_near_margin: Optional[float] = None


def _get_bool(d: dict, key: str, default: bool, where: str) -> bool:
    v = d.get(key, default)
    if not isinstance(v, bool):
        raise ConfigError(f"{where}: {key}={v!r}: expected true or false")
    return v


def _parse_gravity_options(dset: dict, where: str) -> dict:
    """Parameters common to the gravity [[dataset]] entries (forward and inversion):
    reference_density, seawater_density, earth_curvature, topo_*."""
    def _pos(key):
        if key not in dset:
            return None
        try:
            v = float(dset[key])
        except (TypeError, ValueError):
            raise ConfigError(f"{where}: {key}={dset[key]!r}: expected a number")
        if not v > 0:
            raise ConfigError(f"{where}: {key} must be > 0 (found {v})")
        return v
    ec = dset.get("earth_curvature", True)
    if not isinstance(ec, bool):
        raise ConfigError(f"{where}: earth_curvature={ec!r}: expected true or false")
    out = {"reference_density": _pos("reference_density"),
           "earth_curvature": ec,
           "topo_radius": _pos("topo_radius"),
           "topo_far_spacing": _pos("topo_far_spacing"),
           "topo_near_spacing": _pos("topo_near_spacing"),
           "topo_near_margin": _pos("topo_near_margin")}
    sw = _pos("seawater_density")
    out["seawater_density"] = 1025.0 if sw is None else sw
    return out


_GRAVITY_OPTION_KEYS = ["reference_density", "seawater_density", "earth_curvature",
                        "topo_radius", "topo_far_spacing", "topo_near_spacing",
                        "topo_near_margin"]


def _parse_max_incidence(dset: dict, where: str) -> float:
    """Optional `max_incidence` (degrees, 0 < value <= 90, default 40) of a teleseismic dataset."""
    v = float(dset.get("max_incidence", 40.0))
    if not 0.0 < v <= 90.0:
        raise ConfigError(f"{where}: max_incidence={v}: expected 0 < value <= 90 (degrees)")
    return v


def _parse_freqs_periods(dset: dict, i: int, dtype: str):
    """(frequencies, periods) of a forward [[dataset]]: at least one of the
    two is needed; if both are present the first defined is used (with a warning)."""
    freqs = dset.get("frequencies")
    periods = dset.get("periods")
    if freqs is None and periods is None:
        raise ValueError(
            f"[[dataset]] #{i} ({dtype}): at least one of 'frequencies' and 'periods' is needed"
        )
    if freqs is not None and periods is not None:
        # uses the first of the two defined in the file (order of the keys
        # as written in the TOML table)
        first_key = next(k for k in dset if k in ("frequencies", "periods"))
        import warnings
        warnings.warn(
            f"[[dataset]] #{i} ({dtype}): both 'frequencies' and 'periods' specified; "
            f"using '{first_key}' (the first defined) and ignoring the other."
        )
        if first_key == "frequencies":
            periods = None
        else:
            freqs = None
    return ([float(v) for v in freqs] if freqs is not None else None,
            [float(v) for v in periods] if periods is not None else None)


DatasetConfig = Tuple[str, object]  # (type, <Earthquake|Dispersion|Gravity>DatasetConfig


@dataclass
class Config:
    projection: ProjectionConfig
    volume: VolumeConfig
    model: ModelConfig
    datasets: List[DatasetConfig]
    base_dir: str

    # ------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "Config":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        base_dir = os.path.dirname(os.path.abspath(path))

        _check_keys("configuration file (top level)", raw,
                    ["projection", "volume", "model", "dataset", "fitness"])
        if "projection" not in raw:
            raise ValueError("Section [projection] missing in the configuration file")
        if "volume" not in raw:
            raise ValueError("Section [volume] missing in the configuration file")
        if "model" not in raw or not raw["model"]:
            raise ValueError("Section [model] missing or empty in the configuration file")

        projection = ProjectionConfig.from_toml(raw["projection"])
        volume = VolumeConfig.from_toml(raw["volume"], base_dir)

        model_cfg = ModelConfig.from_toml("[model]", raw["model"])

        datasets: List[DatasetConfig] = []
        for i, dset in enumerate(raw.get("dataset", [])):
            if "type" not in dset:
                raise ValueError(f"[[dataset]] #{i}: the 'type' field is missing")
            dtype = dset["type"]
            _DS_KEYS = {
                "earthquake": ["hypocenters", "stations", "p_prob", "s_prob", "p_err",
                               "s_err", "output_format", "output", "rays"],
                "dispersion": ["stations", "pairs", "frequencies", "periods", "r_unc",
                               "l_unc", "output", "rays"],
                "hv": ["stations", "frequencies", "periods", "hv_unc", "output"],
                "teleseismic": ["stations", "events", "phases", "dt_unc", "earth_model",
                                "max_incidence", "output"],
                "gravity": ["stations", "ref", "output", "g_unc", "raw"] + _GRAVITY_OPTION_KEYS,
            }
            if dtype in _DS_KEYS:
                _check_keys(f"[[dataset]] #{i} (type={dtype})", dset, ["type"] + _DS_KEYS[dtype])
            if dtype == "earthquake":
                cfg = EarthquakeDatasetConfig(
                    hypocenters=_require_path(dset, "hypocenters", i, base_dir),
                    stations=_require_path(dset, "stations", i, base_dir),
                    p_prob=float(dset.get("p_prob", 1.0)),
                    s_prob=float(dset.get("s_prob", 1.0)),
                    p_err=float(dset.get("p_err", 0.01)),
                    s_err=float(dset.get("s_err", 0.01)),
                    output_format=dset.get("output_format", "NLLOC"),
                    output=_resolve_path(_require(dset, "output", i), base_dir),
                    rays=_resolve_path(dset["rays"], base_dir) if dset.get("rays") else None,
                )
            elif dtype == "dispersion":
                freqs, periods = _parse_freqs_periods(dset, i, "dispersion")
                cfg = DispersionDatasetConfig(
                    stations=_require_path(dset, "stations", i, base_dir),
                    pairs=_resolve_path(dset["pairs"], base_dir) if dset.get("pairs") else None,
                    frequencies=freqs,
                    periods=periods,
                    r_unc=float(dset.get("r_unc", 0.0)),
                    l_unc=float(dset.get("l_unc", 0.0)),
                    output=_resolve_path(_require(dset, "output", i), base_dir),
                    rays=_resolve_path(dset["rays"], base_dir) if dset.get("rays") else None,
                )
            elif dtype == "hv":
                freqs, periods = _parse_freqs_periods(dset, i, "hv")
                hv_unc = float(dset.get("hv_unc", 0.0))
                if hv_unc < 0:
                    raise ConfigError(f"[[dataset]] #{i} (hv): hv_unc must be >= 0")
                cfg = HVDatasetConfig(
                    stations=_require_path(dset, "stations", i, base_dir),
                    frequencies=freqs, periods=periods, hv_unc=hv_unc,
                    output=_resolve_path(_require(dset, "output", i), base_dir),
                )
            elif dtype == "teleseismic":
                phases = dset.get("phases", ["P"])
                if isinstance(phases, str):
                    phases = [phases]
                phases = [str(p).strip() for p in phases]
                if not phases or any(p[-1:] not in ("P", "p", "S", "s") for p in phases):
                    raise ConfigError(f"[[dataset]] #{i} (teleseismic): 'phases' must contain "
                                      "phases ending with P/p or S/s")
                dt_unc = float(dset.get("dt_unc", 0.0))
                if dt_unc < 0:
                    raise ConfigError(f"[[dataset]] #{i} (teleseismic): dt_unc must be >= 0")
                cfg = TeleseismicDatasetConfig(
                    stations=_require_path(dset, "stations", i, base_dir),
                    events=_require_path(dset, "events", i, base_dir),
                    phases=phases, dt_unc=dt_unc,
                    earth_model=str(dset.get("earth_model", "iasp91")),
                    max_incidence=_parse_max_incidence(dset, f"[[dataset]] #{i} (teleseismic)"),
                    output=_resolve_path(_require(dset, "output", i), base_dir),
                )
            elif dtype == "gravity":
                cfg = GravityDatasetConfig(
                    stations=_require_path(dset, "stations", i, base_dir),
                    ref=_require(dset, "ref", i),
                    output=_resolve_path(_require(dset, "output", i), base_dir),
                    g_unc=float(dset.get("g_unc", 0.0)),
                    raw=_get_bool(dset, "raw", True, f"[[dataset]] #{i}"),
                    **_parse_gravity_options(dset, f"[[dataset]] #{i}"),
                )
            else:
                raise ValueError(
                    f"[[dataset]] #{i}: unknown type={dtype!r} "
                    "(expected 'earthquake', 'dispersion', 'hv', 'teleseismic' or 'gravity')"
                )
            datasets.append((dtype, cfg))

        return cls(projection=projection, volume=volume, model=model_cfg,
                    datasets=datasets, base_dir=base_dir)

    # ------------------------------------------------------------------
    # construction of the physical model (shared by Forward/Inverse/PostProc)
    # ------------------------------------------------------------------

    def build_velocity_model(self, topo_spacing: float = 100.0) -> VelocityModel:
        """Builds the `VelocityModel` described by the `[volume]`/`[model]`
        sections of this configuration."""
        return _build_velocity_model(self.volume, self.projection, self.model,
                                      topo_spacing=topo_spacing)

def _build_velocity_model(volume: "VolumeConfig", projection: "ProjectionConfig",
                           model_cfg: "ModelConfig",
                           topo_spacing: float = 100.0) -> VelocityModel:
    """Logic shared by `Config.build_velocity_model` (Forward module)
    and by `InversionRunConfig.build_initial_model` (Inverse module, see
    `inversion_run.py`): builds a `VelocityModel` from a
    `VolumeConfig`/`ProjectionConfig` and a `ModelConfig`,
    independently of where that list comes from (`[model]` or
    `[initial_model]`)."""
    v = volume
    if v.topography is not None:
        from topo_io import read_topography_geotiff
        topo_x, topo_y, topo_z = read_topography_geotiff(
            v.topography, projection.ref_lon, projection.ref_lat,
            v.xmin, v.xmax, v.ymin, v.ymax, spacing=topo_spacing,
        )
    else:
        # flat topography at elevation 0 (z=0), as per the specification
        topo_x = np.array([v.xmin, v.xmax])
        topo_y = np.array([v.ymin, v.ymax])
        topo_z = np.zeros((2, 2))

    # DB/DSH/DSV/DG: only those indicated in the TOML are passed
    # (otherwise the VelocityModel defaults are used).
    grid_kwargs = {k: val for k, val in (
        ("DB", v.DB), ("DSH", v.DSH), ("DSV", v.DSV), ("DG", v.DG),
    ) if val is not None}
    model = VelocityModel(
        xmin=v.xmin, xmax=v.xmax, ymin=v.ymin, ymax=v.ymax, zmax=v.zmax,
        topo_x=topo_x, topo_y=topo_y, topo_z=topo_z,
        vp=model_cfg.Vp, vpvs=model_cfg.VpVs, vprho=model_cfg.VpRho,
        kernel=model_cfg.kernel,
        **grid_kwargs,
    )
    for n in model_cfg.nodes:
        model.addNode(n.x, n.y, n.z, n.radius, vp=n.Vp, vpvs=n.VpVs, vprho=n.VpRho)
    return model


def _warn_if_volume_differs(im: "InitialModelConfig", volume: "VolumeConfig") -> None:
    """Warns if the TOML `initial_model_file` has a [volume] different from that
    of the inversion file (from that file only kernel and nodes are used)."""
    import re
    import warnings
    m = re.search(r"initial_model_file=(.*?) \(", im.source)
    if not m or not m.group(1).lower().endswith(".toml"):
        return
    with open(m.group(1), "rb") as f:
        v = tomllib.load(f).get("volume")
    if not v:
        return
    mine = {"Xvol": [volume.xmin, volume.xmax], "Yvol": [volume.ymin, volume.ymax],
            "Zvol": [volume.zmax]}
    for k, val in mine.items():
        if k in v and [float(a) for a in v[k]] != [float(a) for a in val]:
            warnings.warn(f"initial_model_file: {k}={v[k]} in the model file differs from "
                          f"{val} of the inversion file (the latter is used)", stacklevel=2)


def _resolve_path(p: str, base_dir: str) -> str:
    """Relative paths in the TOML file are relative to the directory of the
    file itself (not to the current working directory)."""
    if os.path.isabs(p):
        return p
    return os.path.join(base_dir, p)


def _require(d: dict, key: str, dataset_idx: int):
    if key not in d:
        raise ValueError(f"[[dataset]] #{dataset_idx}: the '{key}' field is missing")
    return d[key]


def _require_path(d: dict, key: str, dataset_idx: int, base_dir: str) -> str:
    return _resolve_path(_require(d, key, dataset_idx), base_dir)


# =====================================================================
# Configuration of the Inverse module (inversion_run.py)
# =====================================================================
#
# [ASSUMPTION, not specified by the author] Schema of the TOML file for the
# inversion, built by analogy with that of the Forward (`Config` above):
# [projection] and [volume] are IDENTICAL (same projection/same domain
# as the forward that generated the observed data); [initial_model] is
# either `model_file` (+ optional `model_index`, default the last model
# of the file) or, in its absence, model keys (kernel, x, y, z, R, Vp,
# VpVs, VpRho) with THE SAME format as [model] in the forward TOML (reuses
# `ModelConfig`); [inversion] the parameters of the algorithm (see
# `InversionParams`); a `[[dataset]]` list of OBSERVED datasets to invert
# -- same `type` field as the forward ("earthquake"/"dispersion"/"gravity"),
# but with `data_file` (file of observed data, same format written by
# `forward_run.py`: NLLOC_OBS phases, or the dispersion/gravimetry CSVs)
# and `sigma` (initial sigma_D of that dataset, see `Inversion`) in place
# of the "generation" fields of the forward (p_prob/p_err/output/...).
# use_seismic/use_gravity are NOT fields of the TOML: `inversion_run.py`
# deduces them from the `type` of the datasets listed below.
# The stations (`stations`) of different datasets can be different CSV
# files (for example: seismic vs. gravimetry stations):
# they are merged into a SINGLE shared `StationList`, as required by
# `Forward` (see `inversion_run._build_combined_stations`).


@dataclass
class InitialModelConfig:
    """`[initial_model]` section: starting model of the inversion.

    If `model_file` is specified, it has priority (confirmed by the author)
    over a manual definition: the initial model is read from that HDF5
    file (same multi-model format as `VelocityModel.write`/`.read`),
    at model number `model_index` (default: the last one present in the
    file). Otherwise `model` describes the model as in the forward (keys
    `kernel`, `x`, `y`, `z`, `R`, `Vp`, `VpVs`, `VpRho`)."""
    model_file: Optional[str] = None
    model_index: Optional[int] = None
    model: Optional[ModelConfig] = None
    # : textual description of where the model comes from (for the startup
    # : messages of `inversion_run`); empty if defined in [initial_model]
    source: str = ""

    @classmethod
    def from_file(cls, path: str, d: Optional[dict] = None) -> "InitialModelConfig":
        """Initial model from `initial_model_file`. `path` is already resolved
        (absolute). If it is a TOML, kernel and nodes are read from the
        `[model]` section (format written by forward_run/inversion_run:
        `*_initialmodel.toml`, `*_bestmodel.toml`, forward config) or
        `[initial_model]`; from that file ONLY kernel and nodes are used
        (domain, topography and grids are those of [volume] of the
        inversion file). If it is an HDF5 (.h5/.hdf5), the model
        `model_index` of `[initial_model]` is read (default the last)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"initial_model_file: {path!r} does not exist")
        ext = os.path.splitext(path)[1].lower()
        if ext in (".h5", ".hdf5", ".hdf"):
            idx = int(d["model_index"]) if d and "model_index" in d else None
            return cls(model_file=path, model_index=idx,
                       source=f"initial_model_file={path} (HDF5)")
        if ext != ".toml":
            raise ValueError(f"initial_model_file: extension {ext!r} not recognized "
                             "(expected .toml or .h5)")
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        section = None
        where = None
        for key in ("model", "initial_model"):
            sec = raw.get(key)
            if isinstance(sec, dict) and "Vp" in sec:
                section, where = sec, f"[{key}] di {path!r}"
                break
        if section is None:
            raise ValueError(f"{path!r}: the TOML does not contain the [model] (or [initial_model]) section "
                             "with the model nodes (x, y, z, R, Vp, ...)")
        sec = {k: v for k, v in section.items() if k not in ("model_file", "model_index",
                                                             "initial_model_file")}
        mc = ModelConfig.from_toml(where, sec)
        return cls(model=mc, source=f"initial_model_file={path} ({N_CORNERS + len(mc.nodes)} nodes)")

    @classmethod
    def from_toml(cls, d: dict, base_dir: str) -> "InitialModelConfig":
        meta = ("model_file", "model_index", "initial_model_file")
        model_file = d.get("model_file")
        if model_file:
            return cls(model_file=_resolve_path(model_file, base_dir),
                        model_index=int(d["model_index"]) if "model_index" in d else None)
        sec = {k: v for k, v in d.items() if k not in meta}
        if not sec:
            raise ValueError(
                "[initial_model]: either 'model_file' or the model nodes are required "
                "(x, y, z, R, Vp, VpVs, VpRho; same format as [model] "
                "in the forward configuration file)")
        return cls(model=ModelConfig.from_toml("[initial_model]", sec))


# : case-insensitive map of the allowed values for `inversion_mode` in the
# : TOML (requested by the author) to the parametrization constants of
# : `inversion.Inversion` (`parameterization=...`).
_INVERSION_MODE_MAP = {
    "vp": PARAM_VP,
    "rho": PARAM_VP,   # identical to "vp" in the inversion; allowed only with gravimetric data
    "vp_vs": PARAM_VP_VPVS,
    "vp_vs_rho": PARAM_FULL,
}


# : defaults of the `Inversion` parameters, duplicated here (instead of
# : importing them from `inversion.py`) only for the default values of
# : [inversion].
@dataclass
class InversionParams:
    # : maximum number of localization -> optimization cycles
    max_iter_optimization: int = 10
    output_prefix: str = "inversion"
    # : parametrization of the coefficients (see `inversion.Inversion`),
    # : already translated from `inversion_mode` in the TOML ("Vp"/"Rho"/"Vp_Vs"/
    # : "Vp_Vs_Rho", case-insensitive) to one of the constants
    # : PARAM_VP/PARAM_VP_VPVS/PARAM_FULL. Mandatory field
    # : in the TOML (no default): unlike use_seismic/
    # : use_gravity (see below), here there is no "neutral" way to
    # : deduce it from the datasets, it must always be specified explicitly.
    parameterization: str = PARAM_FULL
    # : [CLARIFIED by the author] use_seismic/use_gravity are NO LONGER fields
    # : of the TOML: `inversion_run.py` deduces them from the `type` of the datasets
    # : actually listed in [[dataset]] (earthquakes/dispersion/H/V ->
    # : use_seismic, gravity -> use_gravity). These two fields remain
    # : only as computed/convenience values, not read by `from_toml`.
    use_seismic: Optional[bool] = None
    use_gravity: Optional[bool] = None
    # : mean rock density rho0 (kg/m^3) for ALL the gravimetric datasets
    # : (Bouguer reduction and forward on the contrast rho - rho0).
    # : None = estimated with the Parasnis L1 fit
    reference_density: Optional[float] = None
    # : name of the mode as written in the TOML (lowercase): used only for
    # : validation ("rho" requires gravimetric datasets only)
    mode_name: str = ""
    # : fixed Vp/Rho in the 'vp'/'vp_vs' modes (not free, see
    # : `inversion.Inversion`), ignored in 'vp_vs_rho'; fixed Vp/Vs only in
    # : the 'vp' mode
    vp_rho: float = 2.0
    vp_vs: float = 1.73
    seed: Optional[int] = None
    # : other hyperparameters of `Inversion`, optional (default = those
    # : of `Inversion.__init__` if omitted here)
    fd_rel_step: Optional[float] = None
    fd_abs_floor: Optional[float] = None
    linearized_tol: Optional[float] = None
    # : if True the models are appended to the already existing
    # : "{output_prefix}_mcmodels.h5" file (if there is none, it is created); if False
    # : (default) the file is recreated from scratch, deleting the previous one
    restore: bool = False
    # : text log file of the search (relative to the TOML folder);
    # : None (default) = no log
    log_file: Optional[str] = None
    # : processes for the parallel computation of the forward (1 = serial, default;
    # : 0 or negative = all available CPUs)
    n_jobs: int = 1
    # : validity limits of the model (optional; if omitted the `Inversion`
    # : defaults are used: vp 0-10000, vs 0-8000 m/s, rho 0-4000 kg/m^3).
    # : A model with Vp, Vs or density outside the limits at some point, or
    # : with Vp/Vs < 1, is not valid (zero probability).
    vpmin: Optional[float] = None
    vpmax: Optional[float] = None
    vsmin: Optional[float] = None
    vsmax: Optional[float] = None
    rhomin: Optional[float] = None
    rhomax: Optional[float] = None
    # : level of detail of the messages printed during the inversion
    # : (see `inversion.VERBOSE_NONE`/`VERBOSE_LOW`/`VERBOSE_MEDIUM`/
    # : `VERBOSE_HIGH`):
    # : "none" no messages; "low" (default) one line per search move;
    # : "medium" + the optimization iterations; "high" + every forward
    # : operation and the partial derivatives; "highest" + parameters
    # : to optimize and values of the added element after the optimization.
    verbose: str = VERBOSE_LOW
    # : --- search with model selection (only algorithm, see model_search.py) ---
    # : iterations (each = one addition move + one removal move)
    iter_max: int = 100
    # : selection criterion: "bic" (default), "aic", "aicc"
    criterion: str = "bic"
    # : maximum number of model parameters
    k_max: int = 200
    # : acceptance temperature (0 = improvements only)
    temperature: float = 0.0
    # : max Levenberg-Marquardt iterations per cycle
    max_iter_lm: int = 10

    @classmethod
    def from_toml(cls, d: dict) -> "InversionParams":
        if "inversion_mode" not in d:
            raise ValueError(
                "[inversion]: 'inversion_mode' is missing (allowed values: "
                "\"Vp\", \"Rho\", \"Vp_Vs\", \"Vp_Vs_Rho\")"
            )
        _allowed = ({f.name for f in fields(cls)}
                    - {"parameterization", "use_seismic", "use_gravity", "mode_name"}
                    ) | {"inversion_mode"}
        _check_keys("[inversion]", d, _allowed, extra_hint={
            "max_iter_material": "removed together with the linearized step: use max_iter_lm / max_iter_optimization",
            "max_iter_lin": "removed together with the linearized step: use max_iter_lm / max_iter_optimization",
            "max_iter_geometric": "removed: the optimization is joint (max_iter_lm, max_iter_optimization)",
            "linearized_method": "removed: the only optimizer is Levenberg-Marquardt (max_iter_lm)",
            "optimizer": "removed: the only optimizer is Levenberg-Marquardt (max_iter_lm)",
            "optimizer_new": "removed: the new node is no longer optimized separately (Nelder-Mead step eliminated)",
            "max_fev": "removed together with the Nelder-Mead/Powell optimizers: use max_iter_lm",
            "max_fev_new": "removed: the new node is no longer optimized separately (Nelder-Mead step eliminated)",
            "initial_fixed": "removed: the amplitudes of the initial nodes are always optimized, their "
                             "position and radius never change and they are never removed",
            "geom_fd_step": "removed: position and radius of the nodes are no longer optimized",
            "geom_max_step": "removed: position and radius of the nodes are no longer optimized",
            "geom_perturb_frac": "removed (no longer used)",
            "sigma_perturb_std": "removed (sigma_D is never perturbed)",
            "sigma_fixed": "removed (sigma_D is never perturbed)",
            "algorithm": "removed: the only algorithm is model selection (iter_max, criterion, ...)",
            "max_iter_montecarlo": "removed together with the Monte Carlo algorithm: use iter_max",
            "n_iter": "removed together with the Monte Carlo algorithm: use iter_max",
            "save_every": "removed: every evaluated model is saved in the chain",
            "use_seismic": "is no longer a parameter: it is deduced from the type of the [[dataset]] entries",
            "use_gravity": "is no longer a parameter: it is deduced from the type of the [[dataset]] entries",
            "parameterization": "use 'inversion_mode' (\"Vp\", \"Rho\", \"Vp_Vs\", \"Vp_Vs_Rho\")",
        })
        raw_mode = str(d["inversion_mode"])
        mode_name = raw_mode.strip().lower()
        parameterization = _INVERSION_MODE_MAP.get(mode_name)
        if parameterization is None:
            raise ValueError(
                f"[inversion]: unknown inversion_mode={raw_mode!r} "
                '(expected "Vp", "Rho", "Vp_Vs" or "Vp_Vs_Rho")'
            )

        kwargs = {"parameterization": parameterization, "mode_name": mode_name}
        if "reference_density" in d:
            try:
                rd = float(d["reference_density"])
            except (TypeError, ValueError):
                raise ConfigError(f"[inversion]: reference_density={d['reference_density']!r}: "
                                  "expected a number (kg/m^3)")
            if not rd > 0:
                raise ConfigError(f"[inversion]: reference_density={rd:g} must be > 0")
            kwargs["reference_density"] = rd
        for key, cast in (
            ("max_iter_optimization", int),
            ("output_prefix", str),
            ("vp_rho", float), ("vp_vs", float), ("seed", int),
            ("fd_rel_step", float), ("fd_abs_floor", float),
            ("linearized_tol", float),
            ("vpmin", float), ("vpmax", float), ("vsmin", float),
            ("vsmax", float), ("rhomin", float), ("rhomax", float),
            ("iter_max", int), ("k_max", int), ("temperature", float),
            ("max_iter_lm", int),
        ):
            if key in d:
                kwargs[key] = cast(d[key])
        if "criterion" in d:
            val = str(d["criterion"]).strip().lower()
            if val not in ("bic", "aic", "aicc"):
                raise ValueError(f"[inversion]: criterion={d['criterion']!r}: "
                                 "expected one of ('bic', 'aic', 'aicc')")
            kwargs["criterion"] = val

        if kwargs.get("max_iter_optimization", 0) < 0:
            raise ValueError(
                f"[inversion]: max_iter_optimization={kwargs['max_iter_optimization']} must be >= 0")

        if "log_file" in d:
            lf = d["log_file"]
            if lf is None or (isinstance(lf, str) and lf.strip().lower() in ("", "none")):
                kwargs["log_file"] = None
            elif isinstance(lf, str):
                kwargs["log_file"] = lf.strip()
            else:
                raise ValueError(f"[inversion]: log_file={lf!r}: expected a string (path) or \"none\"")

        if "n_jobs" in d:
            try:
                kwargs["n_jobs"] = int(d["n_jobs"])
            except (TypeError, ValueError):
                raise ValueError(f"[inversion]: n_jobs={d['n_jobs']!r}: expected an integer")

        if "restore" in d:
            raw_restore = d["restore"]
            if isinstance(raw_restore, str):
                if raw_restore.strip().lower() not in ("true", "false"):
                    raise ValueError(f"[inversion]: restore={raw_restore!r}: expected true or false")
                raw_restore = raw_restore.strip().lower() == "true"
            kwargs["restore"] = bool(raw_restore)

        if "verbose" in d:
            raw_verbose = str(d["verbose"]).strip().lower()
            if raw_verbose not in (VERBOSE_NONE, VERBOSE_LOW, VERBOSE_MEDIUM, VERBOSE_HIGH,
                                   VERBOSE_HIGHEST):
                raise ValueError(
                    f'[inversion]: unknown verbose={d["verbose"]!r} '
                    '(expected "none", "low", "medium", "high" or "highest")'
                )
            kwargs["verbose"] = raw_verbose

        return cls(**kwargs)


@dataclass
class InversionDatasetConfig:
    """An OBSERVED dataset (`[[dataset]]` in the inversion TOML):
    same `type` as the forward, but with `data_file` (file of observed
    data) and `sigma` (initial sigma_D) in place of the generation
    fields."""
    type: str
    name: str
    stations: str
    data_file: str
    sigma: float
    # : only for type="earthquake": format of the phase file (see
    # : `phase_io.available_formats`); None -> auto-detected
    format: Optional[str] = None
    # : only for type="gravity" (see `gravity_bouguer.py`): if True (default) the
    # : file contains RAW data to be reduced to residual Bouguer anomalies;
    # : if False the data are already residual (rho0 must be given or is the model mean)
    reduction: bool = True
    # : realistic density interval (kg/m^3) and step for the L1 fit (Parasnis)
    density_range: Tuple[float, float] = (1800.0, 3300.0)
    density_step: float = 5.0
    reference_density: Optional[float] = None
    seawater_density: float = 1025.0
    earth_curvature: bool = True
    topo_radius: Optional[float] = None
    topo_far_spacing: Optional[float] = None
    topo_near_spacing: Optional[float] = None
    topo_near_margin: Optional[float] = None
    # : only for type="teleseismic": see `TeleseismicDataset` (max angle of incidence, degrees)
    max_incidence: float = 40.0


@dataclass
class InversionRunConfig:
    projection: ProjectionConfig
    volume: VolumeConfig
    initial_model: InitialModelConfig
    inversion: InversionParams
    datasets: List[InversionDatasetConfig]
    base_dir: str

    @classmethod
    def from_file(cls, path: str) -> "InversionRunConfig":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        base_dir = os.path.dirname(os.path.abspath(path))

        # initial_model_file: at the top level of the TOML (before any
        # section) or inside [initial_model]; if present, the
        # specifications of [initial_model] (profile, model_file) are ignored
        _check_keys("configuration file (top level)", raw,
                    ["projection", "volume", "initial_model", "initial_model_file",
                     "inversion", "dataset"])
        im_raw = raw.get("initial_model", {})
        file_spec = raw.get("initial_model_file") or im_raw.get("initial_model_file")
        required = ["projection", "volume", "inversion"] + ([] if file_spec else ["initial_model"])
        for section in required:
            if section not in raw:
                raise ValueError(f"Section [{section}] missing in the configuration file")

        projection = ProjectionConfig.from_toml(raw["projection"])
        volume = VolumeConfig.from_toml(raw["volume"], base_dir)
        if file_spec:
            initial_model = InitialModelConfig.from_file(_resolve_path(file_spec, base_dir), im_raw)
            _warn_if_volume_differs(initial_model, volume)
        else:
            initial_model = InitialModelConfig.from_toml(raw["initial_model"], base_dir)
        inversion = InversionParams.from_toml(raw["inversion"])

        datasets: List[InversionDatasetConfig] = []
        seen_names = set()
        for i, dset in enumerate(raw.get("dataset", [])):
            _gravity_keys = (["reduction", "density_range", "density_step"]
                             + [k for k in _GRAVITY_OPTION_KEYS if k != "reference_density"]
                             if dset.get("type") == "gravity" else [])
            _check_keys(f"[[dataset]] #{i}", dset,
                        ["type", "name", "stations", "data_file", "sigma", "format"] + _gravity_keys
                        + (["max_incidence"] if dset.get("type") == "teleseismic" else []),
                        extra_hint={"reference_density": "is a parameter of the inversion: "
                                    "move it to the [inversion] section (it applies to all the datasets)"})
            dtype = _require(dset, "type", i)
            if dtype not in ("earthquake", "dispersion", "hv", "teleseismic", "gravity"):
                raise ValueError(
                    f"[[dataset]] #{i}: unknown type={dtype!r} "
                    "(expected 'earthquake', 'dispersion', 'hv', 'teleseismic' or 'gravity')"
                )
            name = dset.get("name", dtype)
            if name in seen_names:
                raise ValueError(f"[[dataset]] #{i}: duplicate name '{name}' "
                                  "(add 'name' to distinguish several datasets of the same type)")
            seen_names.add(name)
            extra = {}
            if dtype == "gravity":
                where = f"[[dataset]] #{i}"
                extra = _parse_gravity_options(dset, where)
                extra["reference_density"] = inversion.reference_density
                extra["reduction"] = _get_bool(dset, "reduction", True, where)
                dr = dset.get("density_range", [1800.0, 3300.0])
                if (not isinstance(dr, (list, tuple)) or len(dr) != 2
                        or not 0 < float(dr[0]) < float(dr[1])):
                    raise ConfigError(f"{where}: density_range={dr!r}: expected [min, max] "
                                     "with 0 < min < max (kg/m^3)")
                extra["density_range"] = (float(dr[0]), float(dr[1]))
                ds_step = float(dset.get("density_step", 5.0))
                if not ds_step > 0:
                    raise ConfigError(f"{where}: density_step must be > 0")
                extra["density_step"] = ds_step
            if dtype == "teleseismic":
                extra["max_incidence"] = _parse_max_incidence(dset, f"[[dataset]] #{i}")
            datasets.append(InversionDatasetConfig(
                type=dtype, name=name,
                stations=_require_path(dset, "stations", i, base_dir),
                data_file=_require_path(dset, "data_file", i, base_dir),
                sigma=float(_require(dset, "sigma", i)),
                format=dset.get("format"), **extra,
            ))
        if not datasets:
            raise ValueError("No [[dataset]] defined: the inversion has no data to work on")
        if inversion.mode_name == "rho":
            non_grav = sorted({d.type for d in datasets if d.type != "gravity"})
            if non_grav:
                raise ConfigError(
                    "[inversion]: inversion_mode=\"Rho\" is allowed only with gravimetric data, "
                    f"but there are datasets of type {non_grav}: use \"Vp\", \"Vp_Vs\" or \"Vp_Vs_Rho\"")

        return cls(projection=projection, volume=volume, initial_model=initial_model,
                    inversion=inversion, datasets=datasets, base_dir=base_dir)

    def build_initial_model(self, topo_spacing: float = 100.0) -> VelocityModel:
        """Builds the initial `VelocityModel`: from `model_file` if
        specified (priority, confirmed by the author), otherwise from the
        manual `[initial_model]` section (same logic as
        `Config.build_velocity_model`)."""
        im = self.initial_model
        if im.model_file:
            index = im.model_index
            if index is None:
                index = VelocityModel.count_models(im.model_file)
                if index < 1:
                    raise ValueError(f"{im.model_file!r}: no model present")
            return VelocityModel.read(im.model_file, index)
        return _build_velocity_model(self.volume, self.projection, im.model,
                                      topo_spacing=topo_spacing)


def _topography_path_for(topography: str, toml_path: Optional[str]) -> str:
    """Path of the topography to write in a TOML saved at `toml_path`: relative to
    the directory of that file when possible (forward slashes), otherwise as it is."""
    if toml_path is None:
        return topography
    try:
        rel = os.path.relpath(os.path.abspath(topography),
                              os.path.dirname(os.path.abspath(toml_path)))
    except ValueError:                       # e.g. different drives on Windows
        return topography
    return rel.replace(os.sep, "/")


def format_model_toml(model: VelocityModel, projection: ProjectionConfig,
                       volume: VolumeConfig,
                       probability: Optional[float] = None,
                       log_probability: Optional[float] = None,
                       iteration: Optional[int] = None,
                       extra_fitness: Optional[dict] = None,
                       toml_path: Optional[str] = None) -> str:
    """Serializes `model` in TOML format, same schema read by
    `Config`/`InversionRunConfig` ([projection], [volume], [model]
    with the addition of a [fitness] section
    (probability/log-probability/iteration), as requested by
    the author for "{output_prefix}_bestmodel.toml". Used by
    `inversion_run.py`; it does not require an external TOML writing
    library (the schema is simple enough to be generated by hand).

    `toml_path`: path of the file in which the text will be written. If given,
    the path of the topography is written RELATIVE to the directory of that file
    (as in the configuration files, where relative paths refer to the
    directory of the TOML itself), so the model file stays valid if the whole
    folder is moved; if it cannot be expressed as a relative path (e.g. another
    drive on Windows) the absolute path is written. Without `toml_path` the path
    is written as stored in `volume`."""

    def _f(x) -> float:
        return float(x)  # converts any numpy scalars (see note below)

    lines: List[str] = []
    lines.append("[projection]")
    lines.append(f"reference = [{_f(projection.ref_lat)}, {_f(projection.ref_lon)}]")
    lines.append("")

    lines.append("[volume]")
    lines.append(f"Xvol = [{_f(volume.xmin)}, {_f(volume.xmax)}]")
    lines.append(f"Yvol = [{_f(volume.ymin)}, {_f(volume.ymax)}]")
    lines.append(f"Zvol = [{_f(volume.zmax)}]")
    if volume.topography:
        lines.append(f'topography = "{_topography_path_for(volume.topography, toml_path)}"')
    for attr in ("DB", "DSH", "DSV", "DG"):
        val = getattr(volume, attr)
        if val is not None:
            lines.append(f"{attr} = {_f(val)}")
    lines.append("")

    x, y, z, R, vp, vpvs, vprho = model.getNodes()
    lines.append("[model]")
    lines.append(f'kernel = "{model.kernel}"')
    lines.append("# nodes: the first 8 are the vertices (R = 0: automatic radius)")
    R_out = np.array(R, dtype=float)
    R_out[:N_CORNERS] = 0.0
    for key, arr in (("x", x), ("y", y), ("z", z), ("R", R_out),
                     ("Vp", vp), ("VpVs", vpvs), ("VpRho", vprho)):
        lines.append(f"{key} = {[_f(v) for v in arr]}")
    lines.append("")

    # [fitness] only if the values are known (not for the initial model
    # of forward_run/inversion_run, saved before any computation)
    if probability is not None and log_probability is not None and iteration is not None:
        lines.append("[fitness]")
        lines.append(f"probability = {_f(probability)}")
        lines.append(f"log_probability = {_f(log_probability)}")
        lines.append(f"iteration = {int(iteration)}")
        # additional entries (e.g. n_parameters, n_data, bic, aic, aicc)
        for key, val in (extra_fitness or {}).items():
            if isinstance(val, (int, np.integer)):
                lines.append(f"{key} = {int(val)}")
            elif isinstance(val, str):
                lines.append(f'{key} = "{val}"')
            else:
                v = float(val)
                txt = "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf") if np.isinf(v) else repr(v)
                lines.append(f"{key} = {txt}")
        lines.append("")

    return "\n".join(lines)


# : suffix of the initial model files written by `forward_run.py` and
# : `inversion_run.py` ("{prefix}_initialmodel.h5" / ".toml")
INITIAL_MODEL_SUFFIX = "_initialmodel"


def save_initial_model(model: VelocityModel, projection: ProjectionConfig,
                       volume: VolumeConfig, prefix: str) -> Tuple[str, str]:
    """Saves the initial model in `{prefix}_initialmodel.h5` (HDF5 format
    of `VelocityModel.write`, read back with `VelocityModel.read`) and
    `{prefix}_initialmodel.toml` (same schema as `format_model_toml`,
    without the [fitness] section). If the files exist they are overwritten.
    Returns (h5_path, toml_path)."""
    h5_path = f"{prefix}{INITIAL_MODEL_SUFFIX}.h5"
    toml_path = f"{prefix}{INITIAL_MODEL_SUFFIX}.toml"
    if os.path.exists(h5_path):
        os.remove(h5_path)  # index=1 on an existing file would overwrite only the first model
    model.write(h5_path, index=1)
    with open(toml_path, "w") as f:
        f.write(format_model_toml(model, projection, volume, toml_path=toml_path))
    return h5_path, toml_path
