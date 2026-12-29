# -*- coding: utf-8 -*-
"""
gravity_bouguer.py
==================

Reduction of the gravimetric data to RESIDUAL BOUGUER ANOMALIES and
robust estimation of the mean rock density (Parasnis method, L1 norm).

Scheme (agreed with the author)
-------------------------
The observed gravity is the attraction of the real Earth. It is written
as the attraction of a REFERENCE BODY R plus that of the density
deviations alone D_rho = rho(x,y,z) - rho0 inside the model volume:

    g_obs(P) = gamma(P) + g_R(P) + g_Drho(P)

- gamma(P): normal gravity (WGS84, with free air), a function of
  latitude and elevation of the station;
- R: rock of density rho0 everywhere below the surface (land or sea
  floor) and sea WATER (`seawater_density`, default 1025 kg/m^3) between
  the sea floor and sea level, extended to the wide topography provided
  (tens/hundreds of km around the model). At sea:
  R = half-space(rho0, z>=0) - (rho0 - rho_w) * column(0<z<sea floor);
  on land:
  R = half-space(rho0, z>=0) + rho0 * column(elevation..0);
- D_rho: it is the ONLY part computed by the forward (prisms, see
  `GravimetryDataset`). Outside the volume D_rho = 0 by construction.

Therefore the residual Bouguer anomaly (the data that the inversion
matches to the forward) is

    delta_res = delta_obs - [gamma(P) - gamma(ref)] - [g_R(P) - g_R(ref)]

with delta_obs = g_obs(P) - g_obs(ref). The half-space is a constant for
the stations above sea level (it cancels in the differences); for those
below sea level it is -4 pi G rho0 z.

Computation details
-------------------
- The extended topography is a grid of vertical prisms at two
  resolutions: fine (`near_spacing`, typically that of the model) over
  the volume plus a margin (`near_margin`), coarse (`far_spacing`) up to
  `radius` from the edge of the volume. Where the raster does not
  cover, the cells are skipped and the effective extent is reported.
- Earth curvature (`earth_curvature=True`, default): sea level at
  distance r from the origin lies s = r^2 / (2 R_T) below the tangent
  plane; s is added to the z of prisms and stations. It is equivalent
  (to first order) to the Bullard B correction: without it a 2 km relief
  would introduce ~2 mGal of systematic error.
- Tides, instrumental drift and geoid undulation are NOT treated: the
  data are assumed to be already corrected for tides and drift and the
  undulation to be constant over the network.
- All the quantities per unit density are computed only once per
  station: the reduction is linear in rho0 (and in rho_w), so the
  estimation of rho0 does not require recomputations.

Estimation of rho0 (Parasnis, L1)
---------------------------------
For each pair (sta, ref):

    Y_i = delta_obs - [gamma] - rho_w * dS_i  =  rho0 * dU_i + c_ref(i) + e_i

with U = (attraction per unit density of land - sea + half-space) and
c_ref an intercept for each reference station (it absorbs the residual
anomaly at the reference station). The L1 norm of the residuals is
minimized: for each candidate rho0 in the interval `density_range` the
optimal intercepts are the medians per group, then the minimum is
refined with a scalar search. The L1 norm makes the estimate robust
against stations lying above true density anomalies.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gravity_prism import G_NEWTON, UGAL_PER_SI, normal_gravity, prism_gz

EARTH_RADIUS = 6371008.8   # m, mean radius
DEFAULT_SEAWATER_DENSITY = 1025.0
DEFAULT_DENSITY_RANGE = (1800.0, 3300.0)
DEFAULT_RADIUS = 166700.0   # m: Hayford zone (O)


# ---------------------------------------------------------------------
# extended topography as a set of prisms
# ---------------------------------------------------------------------

@dataclass
class TopographyPrisms:
    """Cells (vertical prisms) of the extended topography. `zt` = depth
    of the surface (z positive downward: negative on land,
    positive at sea). `info` collects construction statistics."""
    x1: np.ndarray
    x2: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    zt: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.x1.size)


def _snap_down(v, step):
    return math.floor(v / step) * step


def _snap_up(v, step):
    return math.ceil(v / step) * step


def build_topography_prisms(sampler: Optional[Callable], volume_box: Tuple[float, float, float, float],
                             *, near_spacing: float = 100.0, far_spacing: float = 1000.0,
                             near_margin: float = 5000.0, radius: float = DEFAULT_RADIUS,
                             far_subsamples: int = 3) -> TopographyPrisms:
    """Builds the prisms of the extended topography.

    Parameters
    ----------
    sampler : callable (X, Y) -> elevation (m, up) or None
        Returns NaN outside coverage. None -> no prisms
        (flat topography at sea level: no effect).
    volume_box : (xmin, xmax, ymin, ymax) of the model volume.
    near_spacing, far_spacing : float
        Steps of the fine/coarse cells (m). far_spacing is rounded
        to an integer multiple of near_spacing/k.
    near_margin : float
        Margin (m) around the volume in which the fine resolution is used.
    radius : float
        Distance (m) from the edge of the volume up to which the
        topography extends (default 166.7 km).
    far_subsamples : int
        Side of the grid of sub-samples used to average the elevation
        in the coarse cells.
    """
    empty = np.zeros(0)
    if sampler is None:
        return TopographyPrisms(empty, empty, empty, empty, empty, {"n_near": 0, "n_far": 0})
    xmin, xmax, ymin, ymax = volume_box
    F = float(far_spacing)
    k = max(1, int(round(F / float(near_spacing))))
    nsp = F / k
    # near box: volume + margin, anchored to the coarse grid
    nx0, nx1 = _snap_down(xmin - near_margin, F), _snap_up(xmax + near_margin, F)
    ny0, ny1 = _snap_down(ymin - near_margin, F), _snap_up(ymax + near_margin, F)
    # total box
    fx0, fx1 = _snap_down(xmin - radius, F), _snap_up(xmax + radius, F)
    fy0, fy1 = _snap_down(ymin - radius, F), _snap_up(ymax + radius, F)

    # --- near cells (sampled at the centre) ---
    ncx = int(round((nx1 - nx0) / nsp)); ncy = int(round((ny1 - ny0) / nsp))
    xe = nx0 + np.arange(ncx + 1) * nsp
    ye = ny0 + np.arange(ncy + 1) * nsp
    Xc, Yc = np.meshgrid(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), indexing="ij")
    elev_n = sampler(Xc, Yc)
    ok_n = np.isfinite(elev_n)
    X1n, Y1n = (Xc - nsp / 2)[ok_n], (Yc - nsp / 2)[ok_n]
    near = (X1n, X1n + nsp, Y1n, Y1n + nsp, -elev_n[ok_n])

    # --- far cells (average over sub-samples), excluding the near box ---
    nfx = int(round((fx1 - fx0) / F)); nfy = int(round((fy1 - fy0) / F))
    cx = fx0 + (np.arange(nfx) + 0.5) * F
    cy = fy0 + (np.arange(nfy) + 0.5) * F
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    outside = ~((CX > nx0) & (CX < nx1) & (CY > ny0) & (CY < ny1))
    CXo, CYo = CX[outside], CY[outside]
    m = int(far_subsamples)
    offs = (np.arange(m) + 0.5) / m - 0.5
    acc = np.zeros(CXo.shape); cnt = np.zeros(CXo.shape)
    for ox in offs:
        for oy in offs:
            e = sampler(CXo + ox * F, CYo + oy * F)
            good = np.isfinite(e)
            acc += np.where(good, e, 0.0); cnt += good
    ok_f = cnt >= max(1, (m * m) // 2)
    elev_f = np.where(ok_f, acc / np.maximum(cnt, 1), np.nan)
    X1f, Y1f = (CXo - F / 2)[ok_f], (CYo - F / 2)[ok_f]
    far = (X1f, X1f + F, Y1f, Y1f + F, -elev_f[ok_f])

    x1 = np.concatenate([near[0], far[0]]); x2 = np.concatenate([near[1], far[1]])
    y1 = np.concatenate([near[2], far[2]]); y2 = np.concatenate([near[3], far[3]])
    zt = np.concatenate([near[4], far[4]])
    info = {"n_near": int(near[0].size), "n_far": int(far[0].size),
            "near_spacing": nsp, "far_spacing": F,
            "frac_near_valid": float(ok_n.mean()) if ok_n.size else 0.0,
            "frac_far_valid": float(ok_f.mean()) if ok_f.size else 0.0,
            "extent_x": (float(x1.min()), float(x2.max())) if x1.size else (0.0, 0.0),
            "extent_y": (float(y1.min()), float(y2.max())) if x1.size else (0.0, 0.0)}
    return TopographyPrisms(x1, x2, y1, y2, zt, info)


class ModelTopographySampler:
    """Sampler based on the topography of the `VelocityModel` (used
    when there is no GeoTIFF: it covers only the volume, no far
    field)."""

    def __init__(self, model):
        self._interp = model._topo_interp

    def __call__(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        z = self._interp(np.column_stack([X.ravel(), Y.ravel()]))
        return (-z).reshape(X.shape)


# ---------------------------------------------------------------------
# reduction
# ---------------------------------------------------------------------

@dataclass
class DensityFit:
    rho0: float
    grid: np.ndarray
    cost: np.ndarray
    n_pairs: int
    groups: Dict[str, float]          # intercept per reference station (microGal)
    residual_l1_mean: float            # mean |residual| (microGal)
    interval: Tuple[float, float]      # interval with cost <= 1.05 * minimum
    boundary: bool
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        s = (f"estimated mean density (Parasnis, L1) = {self.rho0:.0f} kg/m^3 "
             f"[interval with cost within +5%: {self.interval[0]:.0f}-{self.interval[1]:.0f}], "
             f"{self.n_pairs} pairs, mean |residual| = {self.residual_l1_mean:.1f} microGal")
        for w in self.warnings:
            s += f"\n  WARNING: {w}"
        return s


class BouguerReduction:
    """Bouguer reduction on a network of stations (see the module
    docstring). The quantities per unit density are computed on first
    use and cached per station.

    Parameters
    ----------
    stations : StationList (with `unproject` to obtain the latitude)
    prisms : TopographyPrisms
    seawater_density : float
    earth_curvature : bool
    """

    def __init__(self, stations, prisms: TopographyPrisms,
                 seawater_density: float = DEFAULT_SEAWATER_DENSITY,
                 earth_curvature: bool = True):
        self.stations = stations
        self.prisms = prisms
        self.seawater_density = float(seawater_density)
        self.earth_curvature = bool(earth_curvature)
        self._terms: Dict[str, Tuple[float, float, float]] = {}   # name -> (Nu, Sw, gamma)
        # prisms ready for the kernel (z limits with curvature), land/sea separated
        p = prisms
        if p.n:
            s = ((0.5 * (p.x1 + p.x2)) ** 2 + (0.5 * (p.y1 + p.y2)) ** 2) / (2 * EARTH_RADIUS) \
                if self.earth_curvature else np.zeros(p.n)
            land = p.zt < 0.0
            sea = p.zt > 0.0
            self._land = (p.x1[land], p.x2[land], p.y1[land], p.y2[land],
                          (p.zt + s)[land], s[land], np.ones(int(land.sum())))
            self._sea = (p.x1[sea], p.x2[sea], p.y1[sea], p.y2[sea],
                         s[sea], (p.zt + s)[sea], np.ones(int(sea.sum())))
        else:
            e = np.zeros(0)
            self._land = (e, e, e, e, e, e, e)
            self._sea = (e, e, e, e, e, e, e)
        self._warned_below_sea = False

    # -- per station --------------------------------------------------
    def _latitude(self, st) -> float:
        if st.lat is not None:
            return float(st.lat)
        _, lat = self.stations.unproject(st.x, st.y)
        return float(np.atleast_1d(lat)[0])

    def _compute_terms(self, names: Sequence[str]) -> None:
        new = [n for n in dict.fromkeys(names) if n not in self._terms]
        if not new:
            return
        sts = [self.stations[n] for n in new]
        xs = np.array([s.x for s in sts]); ys = np.array([s.y for s in sts])
        zs = np.array([s.z for s in sts])
        curv = (xs ** 2 + ys ** 2) / (2 * EARTH_RADIUS) if self.earth_curvature else np.zeros(len(sts))
        P = np.column_stack([xs, ys, zs + curv])
        a_land = prism_gz(P, *self._land)
        a_sea = prism_gz(P, *self._sea)
        below = zs > 0.0
        if np.any(below) and not self._warned_below_sea:
            warnings.warn(
                "Some stations are below sea level (stations on the sea floor): "
                "the reduction treats them as points in the rock below the water column "
                "(extrapolated normal gravity + half-space -4 pi G rho0 z + water above), "
                "assuming that the given elevation is that of the sea floor.")
            self._warned_below_sea = True
        hs = np.where(below, -4.0 * np.pi * G_NEWTON * UGAL_PER_SI * zs, 0.0)
        gam = np.array([float(normal_gravity(self._latitude(s), -s.z)) for s in sts])
        for n, al, asea, h, g in zip(new, a_land, a_sea, hs, gam):
            self._terms[n] = (float(al - asea + h), float(asea), float(g))

    def reference_field(self, name: str, rho0: float) -> float:
        """gamma(P) + g_R(P) in microGal (up to a constant common to the stations)."""
        self._compute_terms([name])
        nu, sw, gam = self._terms[name]
        return gam + rho0 * nu + self.seawater_density * sw

    def reference_difference(self, sta: str, ref: str, rho0: float) -> float:
        """[gamma + g_R](sta) - [gamma + g_R](ref): what must be SUBTRACTED
        from the raw data to obtain the residual Bouguer anomaly (and
        added to the D_rho signal to simulate the raw data)."""
        self._compute_terms([sta, ref])
        return self.reference_field(sta, rho0) - self.reference_field(ref, rho0)

    def reduce(self, df, rho0: float) -> np.ndarray:
        """Residual Bouguer anomalies (microGal) for the rows of `df`
        (columns sta, ref, delta)."""
        self._compute_terms(list(df["sta"]) + list(df["ref"]))
        out = np.empty(len(df))
        for i, (s, r, d) in enumerate(zip(df["sta"], df["ref"], df["delta"])):
            out[i] = d - self.reference_difference(s, r, rho0)
        return out

    # -- Parasnis L1 -----------------------------------------------------
    def fit_density(self, df, density_range: Tuple[float, float] = DEFAULT_DENSITY_RANGE,
                    step: float = 5.0) -> DensityFit:
        lo, hi = float(density_range[0]), float(density_range[1])
        if not (0 < lo < hi):
            raise ValueError(f"invalid density_range: {density_range!r}")
        df = df[np.isfinite(df["delta"].astype(float))]
        if len(df) < 3:
            raise ValueError("At least 3 measurements are needed to estimate the mean density: "
                             "specify 'reference_density' in the dataset.")
        self._compute_terms(list(df["sta"]) + list(df["ref"]))
        Y = np.empty(len(df)); U = np.empty(len(df))
        for i, (s, r, d) in enumerate(zip(df["sta"], df["ref"], df["delta"])):
            ns, ws, gs = self._terms[s]
            nr, wr, gr = self._terms[r]
            Y[i] = d - (gs - gr) - self.seawater_density * (ws - wr)
            U[i] = ns - nr
        refs = np.array(list(df["ref"]))
        groups = {g: np.where(refs == g)[0] for g in dict.fromkeys(refs)}

        def cost_of(rho):
            r = Y - rho * U
            c = 0.0
            for idx in groups.values():
                rr = r[idx]
                c += float(np.sum(np.abs(rr - np.median(rr))))
            return c

        grid = np.arange(lo, hi + step / 2, step)
        cost = np.array([cost_of(g) for g in grid])
        j = int(np.argmin(cost))
        from scipy.optimize import minimize_scalar
        a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
        res = minimize_scalar(cost_of, bounds=(a, b), method="bounded",
                              options={"xatol": 1e-3})
        rho0 = float(res.x) if res.fun <= cost[j] else float(grid[j])
        cmin = cost_of(rho0)
        r = Y - rho0 * U
        interc = {g: float(np.median(r[idx])) for g, idx in groups.items()}
        within = grid[cost <= 1.05 * cmin]
        interval = (float(within.min()), float(within.max())) if within.size else (rho0, rho0)
        warn = []
        boundary = bool(j == 0 or j == grid.size - 1)
        if boundary:
            warn.append(f"the minimum falls at the edge of the interval {lo:.0f}-{hi:.0f} kg/m^3: "
                        "widen 'density_range' or set 'reference_density'")
        if (interval[1] - interval[0]) > 0.25 * (hi - lo):
            warn.append("density poorly constrained (small relief/elevation differences with respect to the "
                        "noise): consider fixing 'reference_density'")
        if np.ptp(U) <= 0:
            raise ValueError("Constant topographic term among the stations: the density "
                             "cannot be estimated, specify 'reference_density'.")
        return DensityFit(rho0=rho0, grid=grid, cost=cost, n_pairs=len(df), groups=interc,
                          residual_l1_mean=cmin / len(df), interval=interval,
                          boundary=boundary, warnings=warn)


# ---------------------------------------------------------------------
# construction from the configuration context
# ---------------------------------------------------------------------

def build_bouguer_reduction(stations, model, *, topography_path: Optional[str] = None,
                            ref_lon: Optional[float] = None, ref_lat: Optional[float] = None,
                            seawater_density: float = DEFAULT_SEAWATER_DENSITY,
                            near_spacing: float = 100.0, far_spacing: float = 1000.0,
                            near_margin: float = 5000.0, radius: float = DEFAULT_RADIUS,
                            earth_curvature: bool = True, verbose: bool = True
                            ) -> BouguerReduction:
    """Builds the `BouguerReduction` for the `model`. The extended
    topography is read from `topography_path` (wide GeoTIFF) if given,
    otherwise only the topography of the model is used (no far
    field)."""
    if topography_path:
        from topo_io import TopographySampler
        sampler = TopographySampler(topography_path, ref_lon, ref_lat)
    else:
        sampler = ModelTopographySampler(model)
        radius, near_margin = 0.0, 0.0
    box = (model.xmin, model.xmax, model.ymin, model.ymax)
    prisms = build_topography_prisms(sampler, box, near_spacing=near_spacing,
                                     far_spacing=far_spacing, near_margin=near_margin,
                                     radius=radius)
    if verbose:
        i = prisms.info
        print(f"  Bouguer reduction: {prisms.n} topography prisms "
              f"({i.get('n_near', 0)} fine, {i.get('n_far', 0)} far); "
              f"seawater_density={seawater_density:g} kg/m^3, "
              f"curvature {'on' if earth_curvature else 'off'}")
        if topography_path and i.get("frac_far_valid", 1.0) < 0.999:
            ex, ey = i["extent_x"], i["extent_y"]
            print(f"  Extended topography: {100 * i['frac_far_valid']:.0f}% of the far cells "
                  f"covered (x {ex[0]/1e3:.0f}..{ex[1]/1e3:.0f} km, y {ey[0]/1e3:.0f}..{ey[1]/1e3:.0f} km)")
    return BouguerReduction(stations, prisms, seawater_density, earth_curvature)


def reduction_kwargs(opts) -> dict:
    """Arguments for `build_bouguer_reduction` from an options object (config)."""
    kw = {}
    for src, dst in (("seawater_density", "seawater_density"), ("earth_curvature", "earth_curvature"),
                     ("topo_radius", "radius"), ("topo_far_spacing", "far_spacing"),
                     ("topo_near_spacing", "near_spacing"), ("topo_near_margin", "near_margin")):
        v = getattr(opts, src, None)
        if v is not None:
            kw[dst] = v
    return kw


def reduce_gravity_dataset(ds, opts, volume, projection, *, topo_spacing: float = 100.0,
                           reduce_data: bool = True, density_range=DEFAULT_DENSITY_RANGE,
                           density_step: float = 5.0, verbose: bool = True) -> dict:
    """Reduces a `GravimetryDataset` (RAW data already loaded) to
    residual Bouguer anomalies and sets `ds.reference_density`.

    - if `opts.reference_density` is given it is used, otherwise it is
      estimated with Parasnis/L1 (`BouguerReduction.fit_density`);
    - if `reduce_data` is False the data are considered ALREADY residual:
      no reduction, and (if missing) `reference_density` is mandatory
      or remains None (mean of the initial model, with a warning);
    - the `delta` column becomes the residual anomaly; the raw values
      remain in `delta_raw`.

    Returns a diagnostics dictionary (rho0, fit, ...).
    """
    info: dict = {"reduced": bool(reduce_data)}
    ref_den = getattr(opts, "reference_density", None)
    if not reduce_data:
        if ref_den is not None:
            ds.reference_density = float(ref_den)
        info["rho0"] = ds.reference_density
        return info
    red = build_bouguer_reduction(
        ds.stations, ds.velocity_model, topography_path=volume.topography,
        ref_lon=projection.ref_lon, ref_lat=projection.ref_lat,
        near_spacing=getattr(opts, "topo_near_spacing", None) or topo_spacing,
        verbose=verbose,
        **{k: v for k, v in reduction_kwargs(opts).items() if k != "near_spacing"})
    ds.bouguer_reduction = red
    if ref_den is None:
        fit = red.fit_density(ds.data, density_range=density_range, step=density_step)
        rho0 = fit.rho0
        info["fit"] = fit
        if verbose:
            print("  " + fit.summary())
    else:
        rho0 = float(ref_den)
        if verbose:
            print(f"  reference density fixed: {rho0:g} kg/m^3")
    ds.data = ds.data.copy()
    ds.data["delta_raw"] = ds.data["delta"].astype(float)
    ds.data["delta"] = red.reduce(ds.data.assign(delta=ds.data["delta_raw"]), rho0)
    ds.reference_density = rho0
    info["rho0"] = rho0
    return info
