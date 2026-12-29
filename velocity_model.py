# -*- coding: utf-8 -*-
"""
velocity_model.py
==================

CONTINUOUS 3D seismic velocity model, expressed as a weighted average
of radial kernel functions (RBF) decreasing with the distance from the
centre:

    Vp(x,y,z)     = sum_i w_i(x,y,z) A_Pi  / sum_i w_i(x,y,z)
    Vp/Vs(x,y,z)  = sum_i w_i(x,y,z) A_PSi / sum_i w_i(x,y,z)
    Vp/Rho(x,y,z) = sum_i w_i(x,y,z) A_PRi / sum_i w_i(x,y,z)
    Vs = Vp / (Vp/Vs),   Rho = Vp / (Vp/Rho)

    w_i = K(r_i / R_i),   r_i = Euclidean distance between the point and
                          the centre of node i, computed on the
                          Cartesian coordinates.

Each node i has a position, a radius R_i (m) and three amplitudes
(A_P, A_PS, A_PR): centres and radii are the same for Vp, Vp/Vs and
Vp/Rho.

Kernels (`KERNELS`; all decrease moving away from the centre, s = r/R):

    gaussian           exp(-s^2 / 2)           (default)
    exponential        exp(-s)
    inverse_quadratic  1 / (1 + s^2)
    inverse_multiquadric  1 / sqrt(1 + s^2)

The weights are normalized by subtracting the maximum of the log-weights,
so the average is well defined even far from all the nodes (no 0/0).

Normalized coordinates of the centres:
    x' = (x - xmin)/(xmax - xmin)       in [0, 1]
    y' = (y - ymin)/(ymax - ymin)       in [0, 1]
    z' = (z - topo(x,y))/(zmax - topo(x,y))   in [0, 1]
z' = 0 on the local topography, z' = 1 at the base of the model (z is
the depth, positive downward; the topography may have negative values
where the ground is above sea level). The radius R is in METRES: the
position is given in normalized coordinates, but the spatial
distribution of the kernel is always computed on the Cartesian
coordinates.

The 8 nodes at the VERTICES of the model (x', y', z' in {0, 1}) always
exist: they are nodes 1..8 (order: z'=0 then z'=1; in each plane (x',y') =
(0,0), (1,0), (0,1), (1,1)). Position and radius are fixed and
immutable (the radius is chosen to guarantee an adequate interpolation
over the whole model: `corner_radius`, default 0.4 * the minimum
dimension of the model; in the TOML it is indicated with R = 0);
their amplitudes can change. They cannot be removed. The subsequent
nodes (9, 10, ...) are free.

Numbering: the nodes are numbered from 1 in the public API (internally
a 0-indexed array).

HDF5 format (v5): models in groups `model_000000001`, ..., with
attributes (xmin, xmax, ymin, ymax, zmax, DB, DSH, DSV, DG, kernel,
n_nodes), datasets `topo_x/topo_y/topo_z` and `nodes` (n,7: x', y', z',
R, Vp, VpVs, VpRho; the first 8 rows are the vertices). Files written by
previous versions are not readable.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


# : Version of the HDF5 format used by `VelocityModel.write`/`read`.
_HDF5_FORMAT_VERSION = 5

# : Available kernels
KERNELS = ("gaussian", "exponential", "inverse_quadratic", "inverse_multiquadric")

# : Number of nodes at the vertices of the model (fixed in position and radius)
N_CORNERS = 8

# : columns of the nodes array
_COL = {"x": 0, "y": 1, "z": 2, "R": 3, "vp": 4, "vpvs": 5, "vprho": 6}

# : points evaluated together in the computation of the fields (limits memory)
_BLOCK = 100_000


def _model_group_name(index: int) -> str:
    """Name of the HDF5 group for model number `index` (1-based).
    Zero-padding to 9 digits: the alphabetical order coincides with the numerical one."""
    return f"model_{index:09d}"


def _require_h5py():
    if h5py is None:
        raise ImportError(
            "The 'h5py' package is required for write()/read()/count_models() "
            "(HDF5 format). Install it with: pip install h5py"
        )


def _log_kernel(kernel: str, s2: np.ndarray) -> np.ndarray:
    """Logarithm of the kernel as a function of s^2 = (r/R)^2."""
    if kernel == "gaussian":
        return -0.5 * s2
    if kernel == "exponential":
        return -np.sqrt(s2)
    if kernel == "inverse_quadratic":
        return -np.log1p(s2)
    return -0.5 * np.log1p(s2)          # inverse_multiquadric


def _corner_values(v, name: str) -> np.ndarray:
    """Values at the vertices from: scalar (all equal), 2 values (top, bottom:
    z'=0 and z'=1) or 8 values (vertex order)."""
    v = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if v.size == 1:
        return np.full(N_CORNERS, v[0])
    if v.size == 2:
        return np.repeat(v, 4)
    if v.size == N_CORNERS:
        return v.copy()
    raise ValueError(f"{name}: expected 1 (uniform), 2 (top, bottom) or {N_CORNERS} values "
                     f"(vertices), received {v.size}")


class VelocityModel:
    """Continuous 3D seismic velocity model (weighted average of radial
    kernels). See the module docstring."""

    def __init__(self, xmin: float, xmax: float, ymin: float, ymax: float,
                 zmax: float, topo_x, topo_y, topo_z,
                 vp=(3000.0, 3000.0), vpvs=1.73, vprho=2.0,
                 kernel: str = "gaussian", corner_radius: Optional[float] = None,
                 DB: float = 250.0, DSH: float = 500.0, DSV: float = 100.0,
                 DG: float = 250.0):
        """
        Parameters
        ----------
        xmin, xmax, ymin, ymax : float
            Horizontal extent of the model.
        zmax : float
            Maximum depth (lower limit) of the model.
        topo_x, topo_y : array_like, shape (nx,), (ny,)
            Axes (increasing) of the regular topography grid.
        topo_z : array_like, shape (nx, ny)
            Depth of the topography on the grid (immutable).
        vp, vpvs, vprho : float or array_like
            Amplitudes of the 8 nodes at the vertices (Vp in m/s; Vp/Vs
            and Vp/Rho dimensionless): scalar (same for all), 2 values
            (z'=0 and z'=1) or 8 values (z'=0: (0,0),(1,0),(0,1),(1,1) in
            (x',y'); then the same for z'=1).
        kernel : str
            One of `KERNELS`.
        corner_radius : float, optional
            Radius (m) of the nodes at the vertices. Default: 0.4 times the
            smallest of the dimensions of the model (x, y, and z from the
            maximum elevation of the topography to zmax).
        DB, DSH, DSV, DG : float
            Spacings for the forwards (see the datasets): travel times of
            body waves, surface waves (horizontal and vertical),
            gravimetric grid.
        """
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        self.zmax = float(zmax)
        self.DB, self.DSH = float(DB), float(DSH)
        self.DSV, self.DG = float(DSV), float(DG)
        if kernel not in KERNELS:
            raise ValueError(f"kernel={kernel!r}: expected one of {KERNELS}")
        self.kernel = kernel

        topo_x = np.asarray(topo_x, dtype=float)
        topo_y = np.asarray(topo_y, dtype=float)
        topo_z = np.asarray(topo_z, dtype=float)
        if topo_z.shape != (topo_x.size, topo_y.size):
            raise ValueError(
                "topo_z must have shape (len(topo_x), len(topo_y)); "
                f"received {topo_z.shape} for ({topo_x.size}, {topo_y.size})")
        self._topo_x, self._topo_y, self._topo_z = topo_x, topo_y, topo_z
        self._topo_interp = RegularGridInterpolator(
            (topo_x, topo_y), topo_z, bounds_error=False, fill_value=np.nan)

        if corner_radius is None:
            corner_radius = 0.4 * min(self.xmax - self.xmin, self.ymax - self.ymin,
                                      self.zmax - self.min_topo_z())
        if not corner_radius > 0:
            raise ValueError("corner_radius must be > 0")
        k = np.arange(N_CORNERS)
        nodes = np.zeros((N_CORNERS, 7))
        nodes[:, 0] = k % 2
        nodes[:, 1] = (k // 2) % 2
        nodes[:, 2] = k // 4
        nodes[:, 3] = float(corner_radius)
        nodes[:, 4] = _corner_values(vp, "vp")
        nodes[:, 5] = _corner_values(vpvs, "vpvs")
        nodes[:, 6] = _corner_values(vprho, "vprho")
        self._nodes = nodes
        self._centers = None   # cache of the real centres (x, y, z) of the nodes

    # ------------------------------------------------------------------
    # internal utilities
    # ------------------------------------------------------------------

    def min_topo_z(self) -> float:
        """The most negative value (highest point) of the topography over the
        domain. Used to size the forward grids so that they also cover
        the ground above z=0."""
        return float(np.nanmin(self._topo_z))

    def getTopography(self, x, y):
        """Depth z of the topographic surface at (x, y) (nan outside the
        domain). Vectorized; scalar if x and y are scalars."""
        x_in = np.asarray(x, dtype=float)
        y_in = np.asarray(y, dtype=float)
        scalar = x_in.ndim == 0 and y_in.ndim == 0
        xb, yb = np.broadcast_arrays(x_in, y_in)
        z = self._topo_interp(np.column_stack([xb.reshape(-1), yb.reshape(-1)]))
        z = np.asarray(z, dtype=float).reshape(xb.shape)
        return float(z) if scalar else z

    def _node_centers(self):
        """Real centres (x, y, z) of the nodes (cached)."""
        if self._centers is None:
            n = self._nodes
            cx = self.xmin + n[:, 0] * (self.xmax - self.xmin)
            cy = self.ymin + n[:, 1] * (self.ymax - self.ymin)
            top = np.asarray(self._topo_interp(np.column_stack([cx, cy])), dtype=float)
            cz = top + n[:, 2] * (self.zmax - top)
            self._centers = (cx, cy, cz)
        return self._centers

    def _weighted_average(self, x, y, z) -> np.ndarray:
        """Weighted average of the amplitudes at the points (x, y, z) (1D arrays);
        returns (n_points, 3) = (Vp, Vp/Vs, Vp/Rho)."""
        cx, cy, cz = self._node_centers()
        R2 = self._nodes[:, 3] ** 2
        amp = self._nodes[:, 4:7]
        out = np.empty((x.size, 3))
        for s in range(0, x.size, _BLOCK):
            sl = slice(s, s + _BLOCK)
            r2 = ((x[sl, None] - cx) ** 2 + (y[sl, None] - cy) ** 2
                  + (z[sl, None] - cz) ** 2)
            lw = _log_kernel(self.kernel, r2 / R2)
            w = np.exp(lw - lw.max(axis=1, keepdims=True))
            out[sl] = (w @ amp) / w.sum(axis=1, keepdims=True)
        return out

    # ------------------------------------------------------------------
    # fields
    # ------------------------------------------------------------------

    def _compute_fields(self, x, y, z, extend=False):
        """(Vp, Vp/Vs, Vp/Rho) at the point (x, y, z), vectorized;
        nan outside the horizontal domain, below zmax or above the
        topography. With `extend=True`, outside the horizontal limits the
        topography is that of the nearest edge point, while the kernels
        use the true coordinates (needed by the teleseismic forward)."""
        x_in = np.asarray(x, dtype=float)
        y_in = np.asarray(y, dtype=float)
        z_in = np.asarray(z, dtype=float)
        scalar_input = (x_in.ndim == 0 and y_in.ndim == 0 and z_in.ndim == 0)
        x_b, y_b, z_b = np.broadcast_arrays(x_in, y_in, z_in)
        shape = x_b.shape
        xt = x_b.reshape(-1).astype(float)
        yt = y_b.reshape(-1).astype(float)
        zf = z_b.reshape(-1).astype(float)
        xf, yf = xt, yt
        if extend:
            xf = np.clip(xt, self.xmin, self.xmax)
            yf = np.clip(yt, self.ymin, self.ymax)

        res = np.full((xt.size, 3), np.nan)
        inside = ((xf >= self.xmin) & (xf <= self.xmax) &
                  (yf >= self.ymin) & (yf <= self.ymax) & (zf <= self.zmax))
        if np.any(inside):
            idx = np.nonzero(inside)[0]
            topz = self._topo_interp(np.column_stack([xf[idx], yf[idx]]))
            ok = ~np.isnan(topz) & (zf[idx] >= topz)
            idx = idx[ok]
            if idx.size:
                res[idx] = self._weighted_average(xt[idx], yt[idx], zf[idx])

        vp_out, vpvs_out, vprho_out = (res[:, i].reshape(shape) for i in range(3))
        if scalar_input:
            return float(vp_out), float(vpvs_out), float(vprho_out)
        return vp_out, vpvs_out, vprho_out

    def getVelExtended(self, x, y, z):
        """Like `getVel` but extrapolating outside the horizontal domain (see
        `_compute_fields`)."""
        vp, vpvs, _ = self._compute_fields(x, y, z, extend=True)
        return vp, vpvs

    def getVel(self, x, y, z):
        """(Vp, Vp/Vs) at the point (x, y, z), vectorized: x, y, z scalars
        or array_like broadcastable (nan outside the horizontal limits, below
        zmax or above the topography)."""
        vp, vpvs, _ = self._compute_fields(x, y, z)
        return vp, vpvs

    def getDensity(self, x, y, z):
        """Density Rho = Vp / (Vp/Rho) at the point (x, y, z), in the units of
        the model (kg/m^3 if Vp is in m/s and Vp/Rho in (m/s)/(kg/m^3)); same
        shape/broadcasting/nan semantics as `getVel`."""
        vp, _, vprho = self._compute_fields(x, y, z)
        scalar = np.isscalar(vp)
        vp_arr = np.atleast_1d(vp).astype(float)
        vprho_arr = np.atleast_1d(vprho).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(vprho_arr == 0, np.nan, vp_arr / vprho_arr)
        return float(rho[0]) if scalar else rho.reshape(np.shape(vp))

    # ------------------------------------------------------------------
    # nodes
    # ------------------------------------------------------------------

    def getNNodes(self) -> int:
        return int(self._nodes.shape[0])

    def getNodes(self):
        """7 arrays (copies), one per node: (x', y', z', R, Vp, Vp/Vs, Vp/Rho).
        The first 8 elements are the vertices."""
        return tuple(self._nodes[:, i].copy() for i in range(7))

    def getNodeCenters(self):
        """REAL centres (x, y, z) of the nodes in metres (copies)."""
        return tuple(c.copy() for c in self._node_centers())

    def _check_node_index(self, j: int, free_only: bool = False):
        n = self._nodes.shape[0]
        if not (1 <= j <= n):
            raise IndexError(f"Node {j} does not exist (the model has {n})")
        if free_only and j <= N_CORNERS:
            raise ValueError(f"Node {j} is a vertex of the model: position and radius "
                             "are fixed and it cannot be removed")

    def addNode(self, x: float, y: float, z: float, R: float,
                vp: Optional[float] = None, vpvs: Optional[float] = None,
                vprho: Optional[float] = None) -> int:
        """Adds a node at the normalized position (x', y', z') in
        [0, 1]^3, with radius R (m). The amplitudes not specified are those
        of the current field at the node centre (the model changes only
        because of the presence of the new kernel). Returns the (1-based)
        number."""
        for name, v in (("x'", x), ("y'", y), ("z'", z)):
            if not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{name}={v}: the normalized coordinates must lie in [0, 1]")
        if not R > 0:
            raise ValueError("The radius R of the node must be > 0")
        row = np.array([x, y, z, R, 0.0, 0.0, 0.0], dtype=float)
        if vp is None or vpvs is None or vprho is None:
            cx = self.xmin + row[0] * (self.xmax - self.xmin)
            cy = self.ymin + row[1] * (self.ymax - self.ymin)
            top = float(self._topo_interp([[cx, cy]])[0])
            cur = np.array(self._compute_fields(cx, cy, top + row[2] * (self.zmax - top)))
            if not np.all(np.isfinite(cur)):
                raise ValueError("node centre outside the model domain")
        else:
            cur = np.zeros(3)
        for i, v in enumerate((vp, vpvs, vprho)):
            row[4 + i] = cur[i] if v is None else float(v)
        self._nodes = np.vstack([self._nodes, row])
        self._centers = None
        return self._nodes.shape[0]

    def removeNode(self, j: int) -> None:
        """Removes node j (not the vertices 1..8)."""
        self._check_node_index(j, free_only=True)
        self._nodes = np.delete(self._nodes, j - 1, axis=0)
        self._centers = None

    def perturbNode(self, j: int, delta: float, attr: str) -> None:
        """Adds `delta` to the attribute `attr` of node j, in {'x','y','z'
        (normalized coordinates), 'R' (m), 'vp','vpvs','vprho'}. Position and
        radius of the vertices cannot be changed. Does not check the limits
        (see `Inversion._check_geometry`)."""
        if attr not in _COL:
            raise ValueError(f"attr must be one of {list(_COL)}, not {attr!r}")
        self._check_node_index(j, free_only=_COL[attr] < 4)
        self._nodes[j - 1, _COL[attr]] += float(delta)
        if _COL[attr] < 3:
            self._centers = None

    def setAllVpVs(self, value: float) -> None:
        """Sets Vp/Vs = `value` in all the nodes (used to fix the
        ratio in the modes where it is not free)."""
        self._nodes[:, 5] = float(value)

    def setAllVpRho(self, value: float) -> None:
        """Sets Vp/Rho = `value` in all the nodes."""
        self._nodes[:, 6] = float(value)

    # ------------------------------------------------------------------
    # Persistence on disk (HDF5): many models in a single file
    # ------------------------------------------------------------------

    def write(self, path: str, index: Optional[int] = None) -> int:
        """Saves this model in a multi-model HDF5 file (groups
        numbered from 1 to N). If `index` is omitted the model is appended
        at the end; if <= N it overwrites the one at that position (no
        "holes" allowed). Returns the (1-based) index written."""
        _require_h5py()
        with h5py.File(path, "a") as f:
            n = int(f.attrs.get("n_models", 0))
            if index is None:
                index = n + 1
            if not (1 <= index <= n + 1):
                raise ValueError(
                    f"index must be between 1 and {n + 1} (the file "
                    f"currently contains {n} models): no 'holes' in the numbering.")
            name = _model_group_name(index)
            if name in f:
                del f[name]
            g = f.create_group(name)
            self._write_to_group(g)
            if index > n:
                f.attrs["n_models"] = index
            f.attrs["format_version"] = _HDF5_FORMAT_VERSION
        return index

    def _write_to_group(self, g) -> None:
        for k in ("xmin", "xmax", "ymin", "ymax", "zmax", "DB", "DSH", "DSV", "DG"):
            g.attrs[k] = getattr(self, k)
        g.attrs["kernel"] = self.kernel
        g.attrs["n_nodes"] = int(self._nodes.shape[0])
        g.create_dataset("topo_x", data=self._topo_x, compression="gzip")
        g.create_dataset("topo_y", data=self._topo_y, compression="gzip")
        g.create_dataset("topo_z", data=self._topo_z, compression="gzip")
        g.create_dataset("nodes", data=self._nodes)

    @classmethod
    def read(cls, path: str, index: int) -> "VelocityModel":
        """Reads model number `index` (1-based) from an HDF5 file
        written with `write`."""
        _require_h5py()
        with h5py.File(path, "r") as f:
            n = int(f.attrs.get("n_models", 0))
            if not (1 <= index <= n):
                raise IndexError(f"index={index} not valid: the file contains {n} "
                                 f"models (numbered from 1 to {n})")
            return cls._read_from_group(f[_model_group_name(index)])

    @classmethod
    def _read_from_group(cls, g) -> "VelocityModel":
        if "nodes" not in g:
            raise ValueError("model format not supported: the nodes are required (HDF5 v5)")
        nodes = g["nodes"][()]
        kernel = g.attrs["kernel"]
        model = cls(
            xmin=float(g.attrs["xmin"]), xmax=float(g.attrs["xmax"]),
            ymin=float(g.attrs["ymin"]), ymax=float(g.attrs["ymax"]),
            zmax=float(g.attrs["zmax"]),
            topo_x=g["topo_x"][()], topo_y=g["topo_y"][()], topo_z=g["topo_z"][()],
            vp=nodes[:N_CORNERS, 4], vpvs=nodes[:N_CORNERS, 5], vprho=nodes[:N_CORNERS, 6],
            kernel=kernel.decode() if isinstance(kernel, bytes) else str(kernel),
            corner_radius=float(nodes[0, 3]),
            DB=float(g.attrs["DB"]), DSH=float(g.attrs["DSH"]),
            DSV=float(g.attrs["DSV"]), DG=float(g.attrs["DG"]))
        for row in nodes[N_CORNERS:]:
            model.addNode(*[float(v) for v in row])
        return model

    @staticmethod
    def count_models(path: str) -> int:
        """Number of models in the HDF5 file `path` (0 if it does not exist)."""
        _require_h5py()
        import os
        if not os.path.exists(path):
            return 0
        with h5py.File(path, "r") as f:
            return int(f.attrs.get("n_models", 0))


# ---------------------------------------------------------------------
# Auto-test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import tempfile

    topo_x = np.linspace(0, 10000, 5)
    topo_y = np.linspace(0, 10000, 5)
    topo_z = np.full((5, 5), -200.0)
    m = VelocityModel(0, 10000, 0, 10000, 15000, topo_x, topo_y, topo_z,
                      vp=[3000.0, 7000.0], vpvs=1.73, vprho=2.0)
    assert m.getNNodes() == N_CORNERS
    # at the vertices (z'=0 at the topography z=-200; z'=1 at zmax) the value is almost that of the vertex
    assert abs(m.getVel(0, 0, -200.0)[0] - 3000.0) < 5.0
    assert abs(m.getVel(10000, 10000, 15000.0)[0] - 7000.0) < 5.0
    assert np.isnan(m.getVel(5000, 5000, -500.0)[0])
    assert np.isnan(m.getVel(20000, 5000, 0.0)[0])
    # symmetry at the centre: mean of the two levels
    zmid = -200.0 + 0.5 * 15200.0
    assert np.isclose(m.getVel(5000, 5000, zmid)[0], 5000.0)
    # the profile grows with depth
    z = np.linspace(-200, 15000, 50)
    v0 = m.getVel(5000 * np.ones(50), 5000 * np.ones(50), z)[0]
    assert np.all(np.diff(v0) > 0)
    # far from all the nodes there are no nans (stable weighted average)
    assert np.isfinite(m.getVelExtended(1.0e7, 5000, 5000.0)[0])
    # the vertices neither move nor are removed
    for bad in (lambda: m.perturbNode(1, 0.1, "x"), lambda: m.perturbNode(1, 10.0, "R"),
                lambda: m.removeNode(3)):
        try:
            bad()
            raise AssertionError
        except ValueError:
            pass
    m.perturbNode(1, 100.0, "vp")
    assert np.isclose(m.getNodes()[4][0], 3100.0)
    m.perturbNode(1, -100.0, "vp")
    # node with default amplitudes = current field at the centre: the field does not change at the centre
    cx, cy, cz = 5000.0, 5000.0, 4000.0
    before = m.getVel(cx, cy, cz)[0]
    zn_c = (cz - (-200.0)) / (15000.0 + 200.0)
    j = m.addNode(0.5, 0.5, zn_c, 1500.0)
    assert j == N_CORNERS + 1 and np.isclose(m.getVel(cx, cy, cz)[0], before)
    m.perturbNode(j, 1000.0, "vp")
    assert m.getVel(cx, cy, cz)[0] > before + 100.0
    assert np.allclose([c[j - 1] for c in m.getNodeCenters()], [cx, cy, cz])
    # density
    vp, _ = m.getVel(cx, cy, cz)
    assert np.isclose(m.getDensity(cx, cy, cz), vp / 2.0)
    # all the kernels
    for k in KERNELS:
        mk = VelocityModel(0, 10000, 0, 10000, 15000, topo_x, topo_y, topo_z,
                           vp=[3000.0, 7000.0], kernel=k)
        mk.addNode(0.5, 0.5, 0.5, 2000.0, vp=9000.0, vpvs=1.7, vprho=2.2)
        assert np.isfinite(mk.getVel(5000, 5000, 7000.0)[0])
    # HDF5
    p = os.path.join(tempfile.gettempdir(), "vm_demo.h5")
    if os.path.exists(p):
        os.remove(p)
    assert m.write(p) == 1 and VelocityModel.count_models(p) == 1
    m2 = VelocityModel.read(p, 1)
    assert m2.kernel == m.kernel and m2.getNNodes() == m.getNNodes()
    assert np.allclose(m2.getVel(3000, 4000, 2000.0)[0], m.getVel(3000, 4000, 2000.0)[0])
    m.removeNode(j)
    assert m.getNNodes() == N_CORNERS
    print("velocity_model: all tests completed successfully.")
