# -*- coding: utf-8 -*-
"""
inversion.py
============

`Inversion` class: common base of the inversion for `VelocityModel`. It
provides the computation of the residual and of the log-probability on
the datasets registered in a `Forward`, the list of free parameters
(the amplitudes of the model nodes), the localization of the
hypocentres, the validity limits of the model, persistence (HDF5) and
snapshots. The actual inversion algorithm (search with model selection,
Levenberg-Marquardt optimization of the amplitudes) is in
`model_search.ModelSearch`, which extends this class.

The model is a weighted average of radial kernels (see `velocity_model`):
each node has a normalized position (x', y', z'), a radius R (m) and
three amplitudes (Vp, Vp/Vs, Vp/Rho). The only parameters that the
inversion optimizes are the amplitudes: position and radius of the nodes
never change after the node has been created. Parametrizations (free
amplitudes per node):

    PARAM_VP      : Vp
    PARAM_VP_VPVS : Vp, Vp/Vs
    PARAM_FULL    : Vp, Vp/Vs, Vp/Rho (all 3 free)

In the PARAM_VP_VPVS and PARAM_VP modes (and "Rho" of the TOML, which
coincides with PARAM_VP) Vp/Rho is NOT free: it is fixed at construction
to `vp_rho` (default 2.0) in all the nodes. In PARAM_VP also Vp/Vs is
fixed (to `vp_vs`, default 1.73). The density is always derived as
Rho = Vp/(Vp/Rho).

The nodes of the initial model (the 8 vertices included) are never removed;
their amplitudes are optimized like those of the nodes added by the search,
which can be removed.

Implementation notes:
- sigma_D is NOT an attribute of the datasets (see `datasets.py`): it
  lives in the `DatasetRegistry` of `Forward` (`forward.earthquakes`,
  `forward.dispersion`, `forward.hv`, `forward.teleseismic`,
  `forward.gravimetry`).
- We work in log-probability (avoids underflow).
- Persistence: `save_model` writes the current model in an HDF5 file
  (through `VelocityModel.write`) with the attributes `log_prob` and a
  `sigma_D__<type>__<name>` for each active dataset. The file name
  includes a `run_id` (default based on the PID).
- The finite difference for the Jacobian is forward, with relative step
  `fd_rel_step` (absolute minimum `fd_abs_floor`).
"""

from __future__ import annotations

import copy
import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None

from datasets import DatasetRegistry
from forward import Forward
from velocity_model import N_CORNERS, VelocityModel

PARAM_VP = "vp"
PARAM_VP_VPVS = "vp_vpvs"
PARAM_FULL = "full"          # conceptual alias: "vp_vpvs_rho" (all 3 free)
_VALID_PARAMETERIZATIONS = (PARAM_VP, PARAM_VP_VPVS, PARAM_FULL)

# ---------------------------------------------------------------------
# verbosity levels (requested by the author for the [inversion] section
# of the Inverse TOML, see `config.InversionParams.verbose`)
# ---------------------------------------------------------------------
# : "none"   : no messages.
# : "low"    : one line per search move (outcome, criterion, k).
# : "medium" : + the optimization iterations (chi2 per LM iteration).
# : "high"   : + every forward operation and the computation of the partial
# :            derivatives (Jacobian).
# : "highest": + parameters to optimize and values of the added element
# :            before and after the optimization.
VERBOSE_NONE = "none"
VERBOSE_LOW = "low"
VERBOSE_MEDIUM = "medium"
VERBOSE_HIGH = "high"
VERBOSE_HIGHEST = "highest"
_VERBOSE_LEVELS = (VERBOSE_NONE, VERBOSE_LOW, VERBOSE_MEDIUM, VERBOSE_HIGH,
                   VERBOSE_HIGHEST)
_VERBOSE_ORDER = {level: i for i, level in enumerate(_VERBOSE_LEVELS)}


def normalize_verbose(verbose: Union[bool, str]) -> str:
    """Normalizes `verbose` to one of the 4 levels. For backward
    compatibility with the historical API of this module (boolean
    parameter of `linearized_step`/`trial_step`/`run`), a bool is
    accepted: True is equivalent to "medium" (the detail printed
    historically, before the levels were introduced, but not the single
    "high" operations), False is equivalent to "none"."""
    if isinstance(verbose, bool):
        return VERBOSE_MEDIUM if verbose else VERBOSE_NONE
    if verbose not in _VERBOSE_LEVELS:
        raise ValueError(
            f"verbose must be one of {_VERBOSE_LEVELS} (or a bool), not {verbose!r}"
        )
    return verbose


def verbose_at_least(verbose: Union[bool, str], level: str) -> bool:
    """True if the `verbose` level (bool or string, see
    `normalize_verbose`) is at least `level`."""
    return _VERBOSE_ORDER[normalize_verbose(verbose)] >= _VERBOSE_ORDER[level]


def _require_h5py():
    if h5py is None:
        raise ImportError("The 'h5py' package is required for Inversion.save_model().")


@dataclass
class _CoeffParam:
    """A material parameter: an amplitude of a node."""
    attr: str      # 'vp' | 'vpvs' | 'vprho'
    index: int     # (1-based) number of the node


class Inversion:
    """Inversion base for a `VelocityModel`, operating on the datasets
    registered in a `Forward` (the algorithm is in `model_search.ModelSearch`).
    See the module docstring.

    Parameters
    ----------
    forward : Forward
        Container of the velocity model and of the datasets (earthquakes,
        dispersion, H/V, gravimetry). `forward.velocity_model` is the
        CURRENT model of the inversion: it is modified in-place by the
        steps of the algorithm (consistently with the style of the rest
        of the package).
    parameterization : {'vp', 'vp_vpvs', 'full'}
        Which coefficients are free (see the module docstring).
    use_seismic, use_gravity : bool
        Which dataset types contribute to the residuals (steps 3-5):
        earthquakes+dispersion+H/V+teleseisms if `use_seismic`, gravimetry
        if `use_gravity`. Both can be True (mode 4).
    vp_rho : float
        Fixed Vp/Rho ratio (dimensionless), used in the 'vp'/'vp_vpvs'
        modes to set Vp/Rho in all the nodes once and for all at
        construction: in these modes Vp/Rho is NOT a parameter of the
        inversion. Default 2.0. Ignored in 'full' mode, where Vp/Rho is
        free.
    vp_vs : float
        Fixed Vp/Vs ratio, used only in the 'vp' mode (analogous to
        `vp_rho`). Default 1.73. Ignored in the other modes.
    out_dir : str
        Folder in which to write the HDF5 file of the explored models
        (step 13). Created if it does not exist.
    run_id : str, optional
        Identifier of this chain, included in the name of the output file
        (`inversion_<run_id>.h5`), so that several chains started in
        parallel write distinct files. Default based on the PID of the
        process.
    fd_rel_step, fd_abs_floor : float
        Step (relative, with absolute minimum) of the forward finite
        differences used for the Jacobian (step 3).
    linearized_tol : float
        Relative tolerance on the reduced chi2 to stop the
        localization -> optimization cycles.
    max_iter_optimization : int
        Maximum number of localization -> optimization cycles.
    n_jobs : int
        Processes for the parallel computation (1 = serial, default; <=0 =
        all CPUs). Parallelizes (a) the computation of the partial
        derivatives of the Jacobian, one parameter per process, and (b)
        the dispersion maps (by rows of cells) in all the other forward
        recomputations. The two levels do not nest.
    vpmin, vpmax, vsmin, vsmax, rhomin, rhomax : float
        Validity limits of the model (Vp and Vs in m/s, density in
        kg/m^3; default 0/10000, 0/8000, 0/4000). A model in which, at
        any sampled point, Vp, Vs or density fall outside these limits,
        or Vp/Vs < 1, is NOT valid: zero probability
        (log_probability = -inf), see `check_model_limits`.
    rng : numpy.random.Generator, optional
        Random number generator. Default: `np.random.default_rng()`.
    """

    def __init__(self, forward: Forward, parameterization: str,
                 use_seismic: bool, use_gravity: bool,
                 vp_rho: float = 2.0, vp_vs: float = 1.73,
                 out_dir: str = ".", run_id: Optional[str] = None,
                 fd_rel_step: float = 0.01, fd_abs_floor: float = 1.0e-6,
                 linearized_tol: float = 1.0e-3,
                 max_iter_optimization: int = 10,
                 vpmin: float = 0.0, vpmax: float = 10000.0,
                 vsmin: float = 0.0, vsmax: float = 8000.0,
                 rhomin: float = 0.0, rhomax: float = 4000.0,
                 n_jobs: int = 1,
                 rng: Optional[np.random.Generator] = None):
        if parameterization not in _VALID_PARAMETERIZATIONS:
            raise ValueError(
                f"parameterization must be one of {_VALID_PARAMETERIZATIONS}, "
                f"not {parameterization!r}"
            )
        if not use_seismic and not use_gravity:
            raise ValueError("At least one of use_seismic and use_gravity must be True")

        self.forward = forward
        self.parameterization = parameterization
        self.use_seismic = bool(use_seismic)
        self.use_gravity = bool(use_gravity)
        self.vp_rho = float(vp_rho)
        self.vp_vs = float(vp_vs)

        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.run_id = run_id or f"pid{os.getpid()}"
        self.output_path = os.path.join(out_dir, f"inversion_{self.run_id}.h5")

        self.fd_rel_step = float(fd_rel_step)
        self.fd_abs_floor = float(fd_abs_floor)
        self.linearized_tol = float(linearized_tol)
        self.max_iter_optimization = int(max_iter_optimization)
        db = float(getattr(forward.velocity_model, "DB", 500.0))
        # : minimum radius (m) of a node added by the search
        self.min_radius = db
        # : number of nodes of the initial model (vertices included): they are
        # : the first in the numbering and are never removed, so they always
        # : remain the first
        self.n_initial = self.model.getNNodes()
        self.n_jobs = int(n_jobs)
        # the dispersion maps (the slowest part of the forward) are
        # computed in parallel by cells (see parallel.py)
        for _name, _entry in (list(self.forward.dispersion) + list(self.forward.earthquakes)
                              + list(self.forward.hv) + list(self.forward.teleseismic)):
            _entry.dataset.n_jobs = self.n_jobs
        self.limits = dict(vpmin=float(vpmin), vpmax=float(vpmax),
                           vsmin=float(vsmin), vsmax=float(vsmax),
                           rhomin=float(rhomin), rhomax=float(rhomax))
        for lo, hi in (("vpmin", "vpmax"), ("vsmin", "vsmax"), ("rhomin", "rhomax")):
            if self.limits[lo] > self.limits[hi]:
                raise ValueError(f"{lo}={self.limits[lo]:g} > {hi}={self.limits[hi]:g}")
        # : reason of the last invalidity detected (None if the model is valid)
        self.invalid_reason: Optional[str] = None
        self.rng = rng if rng is not None else np.random.default_rng()

        self.log_p: Optional[float] = None
        self.iteration: int = 0
        self.n_accepted: int = 0

        self._init_fixed_ratios()


    # ------------------------------------------------------------------
    # current model / active datasets
    # ------------------------------------------------------------------

    @property
    def model(self) -> VelocityModel:
        return self.forward.velocity_model

    def _active_registries(self) -> List[Tuple[str, "DatasetRegistry"]]:
        items = []
        if self.use_seismic:
            items.append(("earthquake", self.forward.earthquakes))
            items.append(("dispersion", self.forward.dispersion))
            items.append(("hv", self.forward.hv))
            items.append(("teleseismic", self.forward.teleseismic))
        if self.use_gravity:
            items.append(("gravimetry", self.forward.gravimetry))
        return items

    def _active_datasets(self) -> List[Tuple[str, str]]:
        """List of (type, name) of all the active datasets, in a stable
        order (used to index step 7, case i>N+4)."""
        out = []
        for kind, registry in self._active_registries():
            for name in registry.names():
                out.append((kind, name))
        return out

    # ------------------------------------------------------------------
    # initialization of VpRho in the modes where it is not free
    # ------------------------------------------------------------------

    def _init_fixed_ratios(self) -> None:
        """Fixes the ratios that in the chosen mode are not free parameters
        (see module docstring): Vp/Rho = `vp_rho` in all the nodes in the
        'vp'/'vp_vpvs' modes; in addition Vp/Vs = `vp_vs` in the 'vp' mode.
        In the 'full' mode it does nothing."""
        if self.parameterization == PARAM_FULL:
            return
        self.model.setAllVpRho(self.vp_rho)
        if self.parameterization == PARAM_VP:
            self.model.setAllVpVs(self.vp_vs)

    # ------------------------------------------------------------------
    # recomputation of the forward (only what is needed)
    # ------------------------------------------------------------------

    def _recompute_forward(self, need_seismic: bool, need_gravity: bool,
                            verbose: Union[bool, str] = VERBOSE_NONE) -> None:
        hi = verbose_at_least(verbose, VERBOSE_HIGH)
        if need_seismic and self.use_seismic:
            for name, entry in self.forward.earthquakes:
                if hi:
                    print(f"      forward: travel times (earthquakes '{name}')")
                entry.dataset.updateTT()
            for name, entry in self.forward.dispersion:
                if hi:
                    print(f"      forward: group velocity maps (dispersion '{name}')")
                entry.dataset.updateGroupVelocityMaps()
            for name, entry in self.forward.hv:
                if hi:
                    print(f"      forward: Rayleigh ellipticity (H/V '{name}')")
                entry.dataset.updateEllipticity()
            for name, entry in self.forward.teleseismic:
                if hi:
                    print(f"      forward: eikonal fields at the base (teleseisms '{name}')")
                entry.dataset.updateTT()
        if need_gravity and self.use_gravity:
            for name, entry in self.forward.gravimetry:
                if hi:
                    print(f"      forward: density grid (gravimetry '{name}')")
                entry.dataset.updateDensityGrid()

    # ------------------------------------------------------------------
    # residuals and log-probability (step 5)
    # ------------------------------------------------------------------

    def _residuals(self, with_kind: bool = False):
        """Stacks the residuals over all the active datasets. Returns
        (obs, calc, sigma_i, sigma_D), same shape (N_data,). With
        `with_kind=True` adds a fifth array (bool, same shape):
        True for the gravimetric data, False for the seismic ones."""
        obs, calc, sigma_i, sigma_D = [], [], [], []
        is_grav = []

        if self.use_seismic:
            for name, entry in self.forward.earthquakes:
                ds = entry.dataset
                for event_index, event in enumerate(ds.catalog):
                    if event_index not in ds.hypocenters:
                        continue
                    hyp = ds.hypocenters[event_index]
                    for station, phase, pick_time, s_i in ds._event_picks(event):
                        if (station, phase) not in ds._tt_interp:
                            continue
                        d_obs = float(pick_time - hyp.origin_time)
                        d_calc = ds.travel_time(station, phase, hyp.x, hyp.y, hyp.z)
                        obs.append(d_obs); calc.append(d_calc)
                        sigma_i.append(s_i); sigma_D.append(entry.sigma); is_grav.append(False)

            for name, entry in self.forward.dispersion:
                ds = entry.dataset
                for _, row in ds.data.iterrows():
                    if np.isfinite(row["ray_group"]):
                        d_calc = ds.travel_time(row["sta1"], row["sta2"], row["freq"], "rayleigh")
                        obs.append(float(row["ray_group"])); calc.append(d_calc)
                        sigma_i.append(float(row["ray_group_unc"])); sigma_D.append(entry.sigma)
                        is_grav.append(False)
                    if np.isfinite(row["love_group"]):
                        d_calc = ds.travel_time(row["sta1"], row["sta2"], row["freq"], "love")
                        obs.append(float(row["love_group"])); calc.append(d_calc)
                        sigma_i.append(float(row["love_group_unc"])); sigma_D.append(entry.sigma)
                        is_grav.append(False)

            for name, entry in self.forward.hv:
                ds = entry.dataset
                for _, row in ds.data.iterrows():
                    if not np.isfinite(row["hv"]):
                        continue
                    obs.append(float(row["hv"])); calc.append(ds.hv(row["sta"], row["freq"]))
                    sigma_i.append(float(row["hv_unc"])); sigma_D.append(entry.sigma)
                    is_grav.append(False)

            for name, entry in self.forward.teleseismic:
                ds = entry.dataset
                for r in ds.data.itertuples():
                    # dt not computable (phase without a TauP arrival) -> nan, excluded from the chi2
                    obs.append(float(r.dt))
                    calc.append(ds.dt(r.sta1, r.sta2, r.lat_e, r.lon_e, r.dep_e, r.phase))
                    sigma_i.append(float(r.dt_unc)); sigma_D.append(entry.sigma)
                    is_grav.append(False)

        if self.use_gravity:
            for name, entry in self.forward.gravimetry:
                ds = entry.dataset
                for _, row in ds.data.iterrows():
                    d_calc = ds.delta_g(row["sta"], row["ref"])
                    obs.append(float(row["delta"])); calc.append(d_calc)
                    sigma_i.append(float(row["unc"])); sigma_D.append(entry.sigma)
                    is_grav.append(True)

        out = (np.array(obs, dtype=float), np.array(calc, dtype=float),
               np.array(sigma_i, dtype=float), np.array(sigma_D, dtype=float))
        if with_kind:
            return out + (np.array(is_grav, dtype=bool),)
        return out


    def check_model_limits(self, n_axis: int = 41, n_surf: int = 81) -> Tuple[bool, str]:
        """Checks the validity of the current model. Returns
        (valid, reason); `reason` is "" if valid. Not valid if at a sampled
        point (below the topography) Vp, Vs = Vp/(Vp/Vs) or
        density = Vp/(Vp/Rho) fall outside [min, max] (`self.limits`),
        if Vp/Vs < 1, or if the fields are not finite.

        Sampled points: regular n_axis^3 grid over the whole volume; the
        topography (just below) and the base (n_surf^2 points); the node
        centres. The check is by sampling: a narrow extreme between two
        points may escape.

        Geometric checks (see `_check_geometry`): normalized coordinates
        of the nodes in [0, 1] and radii between `min_radius` and the
        maximum size of the model."""
        ok_geo, why_geo = self._check_geometry()
        if not ok_geo:
            return False, why_geo
        vm = self.model
        eps = 1.0  # m
        xs = np.linspace(vm.xmin, vm.xmax, n_axis)
        ys = np.linspace(vm.ymin, vm.ymax, n_axis)
        zs = np.linspace(vm.min_topo_z(), vm.zmax, n_axis)
        X, Y, Z = (a.ravel() for a in np.meshgrid(xs, ys, zs, indexing="ij"))
        pts = [(X, Y, Z)]

        xg, yg = np.meshgrid(np.linspace(vm.xmin, vm.xmax, n_surf),
                             np.linspace(vm.ymin, vm.ymax, n_surf), indexing="ij")
        xg, yg = xg.ravel(), yg.ravel()
        topo = np.asarray(vm.getTopography(xg, yg), dtype=float)
        pts.append((xg, yg, topo + eps))
        pts.append((xg, yg, np.full_like(xg, vm.zmax)))
        pts.append(vm.getNodeCenters())
        x = np.concatenate([p[0] for p in pts])
        y = np.concatenate([p[1] for p in pts])
        z = np.concatenate([p[2] for p in pts])

        vp, vpvs, vprho = vm._compute_fields(x, y, z)
        ok = np.isfinite(vp)  # nan = outside the domain / above the topography
        if not np.any(ok):
            return False, "no sampleable point of the model (everything outside the domain?)"
        vp, vpvs, vprho = vp[ok], vpvs[ok], vprho[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            vs = vp / vpvs
            rho = vp / vprho
        if not (np.all(np.isfinite(vpvs)) and np.all(np.isfinite(vprho))
                and np.all(np.isfinite(vs)) and np.all(np.isfinite(rho))):
            return False, "Vp/Vs or Vp/Rho not finite at some point"
        L = self.limits
        checks = (
            ("Vp", vp.min(), vp.max(), L["vpmin"], L["vpmax"]),
            ("Vs", vs.min(), vs.max(), L["vsmin"], L["vsmax"]),
            ("Rho", rho.min(), rho.max(), L["rhomin"], L["rhomax"]),
        )
        for name, lo, hi, lmin, lmax in checks:
            if lo < lmin:
                return False, f"{name} minimum {lo:.6g} < {name.lower()}min={lmin:g}"
            if hi > lmax:
                return False, f"{name} maximum {hi:.6g} > {name.lower()}max={lmax:g}"
        if vpvs.min() < 1.0:
            return False, f"Vp/Vs minimum {vpvs.min():.6g} < 1"
        return True, ""

    def _max_dimension(self) -> float:
        """Maximum linear size of the model (m)."""
        vm = self.model
        return float(max(vm.xmax - vm.xmin, vm.ymax - vm.ymin, vm.zmax - vm.min_topo_z()))

    def _check_geometry(self) -> Tuple[bool, str]:
        """Geometric validity of the current model: (valid, reason).

        1. Finite node parameters.
        2. Normalized coordinates x', y', z' of every node in [0, 1].
        3. Radius of the free nodes (not the vertices) between
           `min_radius` and the maximum linear size of the model."""
        nodes = np.column_stack(self.model.getNodes())
        if not np.all(np.isfinite(nodes)):
            return False, "non-finite node parameter"
        tol = 1e-9
        for c, name in enumerate(("x'", "y'", "z'")):
            bad = (nodes[:, c] < -tol) | (nodes[:, c] > 1.0 + tol)
            if np.any(bad):
                k = int(np.nonzero(bad)[0][0])
                return False, f"node {k + 1}: {name}={nodes[k, c]:.4g} outside [0, 1]"
        R = nodes[N_CORNERS:, 3]
        lmax = self._max_dimension()
        bad = (R < self.min_radius * (1.0 - tol)) | (R > lmax * (1.0 + tol))
        if np.any(bad):
            k = int(np.nonzero(bad)[0][0])
            return False, (f"node {N_CORNERS + k + 1}: R={R[k]:.1f} m outside "
                           f"[{self.min_radius:.0f}, {lmax:.0f}] m")
        return True, ""

    def log_probability(self) -> float:
        """Log-probability of the current model/sigma_D (step 5,
        see the module docstring for the equation and the motivation
        for the log). Rows with missing/non-computable data (nan) are
        excluded, as well as invalid sigma (<=0)."""
        is_valid, reason = self.check_model_limits()
        self.invalid_reason = None if is_valid else reason
        if not is_valid:
            return float("-inf")  # invalid model: zero probability
        obs, calc, sigma_i, sigma_D = self._residuals()
        valid = (np.isfinite(obs) & np.isfinite(calc) &
                 np.isfinite(sigma_i) & (sigma_i > 0) & (sigma_D > 0))
        if not np.any(valid):
            return float("-inf")
        obs, calc, sigma_i, sigma_D = obs[valid], calc[valid], sigma_i[valid], sigma_D[valid]
        sigma_tot = sigma_D * sigma_i
        r = (obs - calc) / sigma_tot
        logp = np.sum(-np.log(sigma_tot * np.sqrt(2.0 * np.pi)) - 0.5 * r ** 2)
        return float(logp)

    def reduced_chi2(self) -> float:
        """Reduced chi-square of the current residuals: sum(r^2)/N, with
        r = (obs-calc)/(sigma_D*sigma_i) and N = number of valid data
        (nan and invalid sigma excluded, as in `log_probability`).
        The parameters are not subtracted: N is the number of data, so
        ~1 indicates that the model explains the data within the sigma,
        >>1 a large misfit, <<1 overestimated sigma / overfitting.
        Returns nan if there are no valid data."""
        obs, calc, sigma_i, sigma_D = self._residuals()
        valid = (np.isfinite(obs) & np.isfinite(calc) &
                 np.isfinite(sigma_i) & (sigma_i > 0) & (sigma_D > 0))
        if not np.any(valid):
            return float("nan")
        r = (obs[valid] - calc[valid]) / (sigma_D[valid] * sigma_i[valid])
        return float(np.sum(r ** 2) / r.size)

    # ------------------------------------------------------------------
    # parameters and removable nodes
    # ------------------------------------------------------------------

    def _removable_nodes(self) -> List[int]:
        """Nodes (1-based) that the inversion can remove: those added by the
        search, never the nodes of the initial model."""
        return list(range(self.n_initial + 1, self.model.getNNodes() + 1))

    def _build_coeff_params(self) -> List[_CoeffParam]:
        """Free parameters: the amplitudes of ALL the nodes (initial ones included)."""
        attrs = {PARAM_VP: ("vp",), PARAM_VP_VPVS: ("vp", "vpvs"),
                 PARAM_FULL: ("vp", "vpvs", "vprho")}[self.parameterization]
        return [_CoeffParam(a, j) for j in range(1, self.model.getNNodes() + 1) for a in attrs]

    def _get_coeff_value(self, p: _CoeffParam) -> float:
        return self._node_value(p.index, p.attr)

    def _perturb_coeff(self, p: _CoeffParam, delta: float) -> None:
        self.model.perturbNode(p.index, delta, p.attr)

    def _node_value(self, j: int, attr: str) -> float:
        """Current value of the attribute `attr` ('x','y','z','R','vp','vpvs',
        'vprho') of node j (1-based)."""
        names = ("x", "y", "z", "R", "vp", "vpvs", "vprho")
        return float(self.model.getNodes()[names.index(attr)][j - 1])

    # ------------------------------------------------------------------
    # hypocentre localization
    # ------------------------------------------------------------------


    def _locate_all(self) -> None:
        if self.use_seismic:
            for _, entry in self.forward.earthquakes:
                if len(entry.dataset) > 0:
                    entry.dataset.locateHypo(sigma_D=entry.sigma)

    def describe_parameters(self) -> str:
        """List of the parameters that the optimization varies (the amplitudes), with
        the current value, per node. Used with verbose="highest"."""
        names = {"vp": "Vp", "vpvs": "Vp/Vs", "vprho": "Vp/Rho"}
        coeff = self._build_coeff_params()
        lines = [f"  parameters to optimize: {len(coeff)} amplitudes"]
        for j in range(1, self.model.getNNodes() + 1):
            am = [f"{names[p.attr]}={self._get_coeff_value(p):.6g}" for p in coeff if p.index == j]
            lines.append(f"    node {j}{' (vertex)' if j <= N_CORNERS else ''}: "
                         + (", ".join(am) if am else "(none)"))
        return "\n".join(lines)


    # ------------------------------------------------------------------
    # snapshot / restore (for the rejection at step 12)
    # ------------------------------------------------------------------

    def _snapshot(self) -> dict:
        _require_h5py()
        path = tempfile.mktemp(suffix=".h5", prefix="inversion_snapshot_")
        self.model.write(path, index=1)
        hypocenters = {}
        if self.use_seismic:
            for name, entry in self.forward.earthquakes:
                hypocenters[name] = copy.deepcopy(entry.dataset.hypocenters)
        sigmas = {(kind, name): dict(self._active_registries())[kind].sigma(name)
                  for kind, name in self._active_datasets()}
        return {"path": path, "hypocenters": hypocenters, "sigmas": sigmas}

    def _restore(self, snap: dict) -> None:
        restored = VelocityModel.read(snap["path"], 1)
        self.forward.velocity_model = restored
        for kind, registry in self._active_registries():
            for name in registry.names():
                registry[name].velocity_model = restored
        if self.use_seismic:
            for name, entry in self.forward.earthquakes:
                if name in snap["hypocenters"]:
                    entry.dataset.hypocenters = copy.deepcopy(snap["hypocenters"][name])
        for (kind, name), sigma in snap["sigmas"].items():
            dict(self._active_registries())[kind].set_sigma(name, sigma)
        os.remove(snap["path"])
        self._recompute_forward(need_seismic=True, need_gravity=True)

    # ------------------------------------------------------------------
    # HDF5 saving (step 13)
    # ------------------------------------------------------------------

    def save_model(self, extra_attrs: Optional[dict] = None) -> int:
        """Writes the current model at the end of the HDF5 file of the
        inversion (`self.output_path`), with `log_prob` and the current
        `sigma_D` as additional attributes on the group.
        Returns the (1-based) index at which it was written."""
        _require_h5py()
        index = self.model.write(self.output_path)
        with h5py.File(self.output_path, "a") as f:
            from velocity_model import _model_group_name
            g = f[_model_group_name(index)]
            g.attrs["log_prob"] = self.log_p if self.log_p is not None else float("nan")
            g.attrs["chi2_rid"] = self.reduced_chi2()
            for kind, name in self._active_datasets():
                sigma = dict(self._active_registries())[kind].sigma(name)
                g.attrs[f"sigma_D__{kind}__{name}"] = sigma
            for key, val in (extra_attrs or {}).items():
                g.attrs[key] = val
        return index

    # ------------------------------------------------------------------
    # main cycle (steps 1-14)
    # ------------------------------------------------------------------


    def __repr__(self):
        return (f"Inversion(parameterization={self.parameterization!r}, "
                f"use_seismic={self.use_seismic}, use_gravity={self.use_gravity}, "
                f"iteration={self.iteration}, log_p={self.log_p}, "
                f"output={self.output_path!r})")
