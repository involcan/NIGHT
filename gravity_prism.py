# -*- coding: utf-8 -*-
"""
gravity_prism.py
================

Gravitational attraction (vertical component) of rectangular prisms
of constant density, with the analytical formula of Nagy et al. (2000):

    g_z = G rho  | | |  x ln(y + r) + y ln(x + r) - z atan( x y / (z r) )  | | |

evaluated at the 8 corners of the prism, with (x, y, z) = coordinates of
the corner RELATIVE to the computation point and r = sqrt(x^2 + y^2 + z^2).

Conventions (consistent with the rest of the package):
- z is positive DOWNWARD. A prism below the computation point
  (z_prism > z_point) gives a POSITIVE contribution (the measured
  gravity increases);
- coordinates in metres, density in kg/m^3;
- the result is in microGal (1 m/s^2 = 1e8 microGal).

Unlike the point-mass approximation, the formula is exact even at
small distance (station on the top face of the prism, which is
precisely the case of the topographic reduction): no truncation of
1/r^3 is needed.

Implementation: numba kernel (if available; parallel over the cells for
a single point, over the points for many points) with a fallback to
blocked numpy. To force the numpy fallback: environment variable
NIGHT_NO_NUMBA=1.
"""

from __future__ import annotations

import os

import numpy as np

G_NEWTON = 6.67430e-11     # m^3 kg^-1 s^-2
UGAL_PER_SI = 1.0e8        # 1 m/s^2 = 1e8 microGal

try:  # pragma: no cover - depends on the environment
    if os.environ.get("NIGHT_NO_NUMBA"):
        raise ImportError
    import numba  # noqa: F401  (only to check availability)
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

_TINY = 1.0e-30


if HAVE_NUMBA:

    @njit(cache=True, inline="always")
    def _corner(x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        a = y + r
        b = x + r
        if a < _TINY:
            a = _TINY
        if b < _TINY:
            b = _TINY
        t = x * np.log(a) + y * np.log(b)
        if z != 0.0 and r > 0.0:
            t -= z * np.arctan(x * y / (z * r))
        return t

    @njit(cache=True, inline="always")
    def _prism_unit(px, py, pz, x1, x2, y1, y2, z1, z2):
        """g_z for unit density (m/s^2 per kg/m^3 / G)"""
        X1 = x1 - px
        X2 = x2 - px
        Y1 = y1 - py
        Y2 = y2 - py
        Z1 = z1 - pz
        Z2 = z2 - pz
        s = 0.0
        # sign = (-1)^((1-i)+(1-j)+(1-k)) with i,j,k=1 for the upper limit;
        # the overall sign is inverted (return -s) because the Nagy et al.
        # formula is written for z positive upward with respect to the point
        # (here z is positive downward and g_z > 0 for masses below the point)
        s += _corner(X2, Y2, Z2)
        s -= _corner(X1, Y2, Z2)
        s -= _corner(X2, Y1, Z2)
        s += _corner(X1, Y1, Z2)
        s -= _corner(X2, Y2, Z1)
        s += _corner(X1, Y2, Z1)
        s += _corner(X2, Y1, Z1)
        s -= _corner(X1, Y1, Z1)
        return -s

    @njit(cache=True)
    def _gz_one_serial(px, py, pz, x1, x2, y1, y2, z1, z2, rho):
        acc = 0.0
        for i in range(x1.size):
            if rho[i] != 0.0:
                acc += rho[i] * _prism_unit(px, py, pz, x1[i], x2[i], y1[i], y2[i],
                                            z1[i], z2[i])
        return acc

    @njit(cache=True, parallel=True)
    def _gz_one_parallel(px, py, pz, x1, x2, y1, y2, z1, z2, rho):
        acc = 0.0
        for i in prange(x1.size):
            if rho[i] != 0.0:
                acc += rho[i] * _prism_unit(px, py, pz, x1[i], x2[i], y1[i], y2[i],
                                            z1[i], z2[i])
        return acc

    @njit(cache=True, parallel=True)
    def _gz_unit_matrix(P, x1, x2, y1, y2, z1, z2):
        out = np.empty((P.shape[0], x1.size))
        for k in prange(P.shape[0]):
            for i in range(x1.size):
                out[k, i] = _prism_unit(P[k, 0], P[k, 1], P[k, 2], x1[i], x2[i],
                                        y1[i], y2[i], z1[i], z2[i])
        return out

    @njit(cache=True, parallel=True)
    def _gz_points_parallel(P, x1, x2, y1, y2, z1, z2, rho):
        out = np.zeros(P.shape[0])
        for k in prange(P.shape[0]):
            out[k] = _gz_one_serial(P[k, 0], P[k, 1], P[k, 2],
                                    x1, x2, y1, y2, z1, z2, rho)
        return out


def _corner_np(x, y, z):
    r = np.sqrt(x * x + y * y + z * z)
    a = np.maximum(y + r, _TINY)
    b = np.maximum(x + r, _TINY)
    t = x * np.log(a) + y * np.log(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = np.where((z != 0.0) & (r > 0.0), z * np.arctan(x * y / (z * r)), 0.0)
    return t - at


def _gz_one_numpy(px, py, pz, x1, x2, y1, y2, z1, z2, rho, chunk=200_000):
    acc = 0.0
    n = x1.size
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        X1 = x1[sl] - px; X2 = x2[sl] - px
        Y1 = y1[sl] - py; Y2 = y2[sl] - py
        Z1 = z1[sl] - pz; Z2 = z2[sl] - pz
        t = (_corner_np(X2, Y2, Z2) - _corner_np(X1, Y2, Z2)
             - _corner_np(X2, Y1, Z2) + _corner_np(X1, Y1, Z2)
             - _corner_np(X2, Y2, Z1) + _corner_np(X1, Y2, Z1)
             + _corner_np(X2, Y1, Z1) - _corner_np(X1, Y1, Z1))
        acc -= float(np.sum(rho[sl] * t))
    return acc


def prism_gz(points, x1, x2, y1, y2, z1, z2, rho, parallel: bool = True) -> np.ndarray:
    """Vertical component (microGal) of the attraction of a set of
    prisms at the points `points` (shape (n, 3) with columns x, y, z or
    a single triplet).

    Parameters
    ----------
    points : array_like
        Computation points (x, y, z), z positive downward.
    x1, x2, y1, y2, z1, z2 : array_like (m,)
        Limits of the prisms (x1<x2, y1<y2, z1<z2).
    rho : array_like (m,)
        Density (kg/m^3) of each prism (it may be a contrast).
    parallel : bool
        If True (default) and numba is available, uses the parallel
        kernels.

    Returns
    -------
    ndarray (n,) in microGal.
    """
    P = np.atleast_2d(np.asarray(points, dtype=float))
    arrs = [np.ascontiguousarray(a, dtype=float) for a in (x1, x2, y1, y2, z1, z2, rho)]
    if arrs[0].size == 0:
        return np.zeros(P.shape[0])
    if HAVE_NUMBA:
        if P.shape[0] == 1:
            # single point: the cell-parallel kernel pays off only with
            # many prisms (otherwise the thread overhead dominates)
            fn = _gz_one_parallel if (parallel and arrs[0].size > 200_000) else _gz_one_serial
            out = np.array([fn(P[0, 0], P[0, 1], P[0, 2], *arrs)])
        elif parallel:
            out = _gz_points_parallel(np.ascontiguousarray(P), *arrs)
        else:
            out = np.array([_gz_one_serial(p[0], p[1], p[2], *arrs) for p in P])
    else:
        out = np.array([_gz_one_numpy(p[0], p[1], p[2], *arrs) for p in P])
    return out * (G_NEWTON * UGAL_PER_SI)


def prism_gz_unit(points, x1, x2, y1, y2, z1, z2) -> np.ndarray:
    """Matrix (n_points, n_prisms) of the attractions per UNIT DENSITY
    (microGal per kg/m^3) of each prism at each point. It makes it
    possible to compute g = K @ D_rho in microseconds when the prism
    geometry does not change between one evaluation and the next
    (inversion)."""
    P = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=float)))
    arrs = [np.ascontiguousarray(a, dtype=float) for a in (x1, x2, y1, y2, z1, z2)]
    f = G_NEWTON * UGAL_PER_SI
    if HAVE_NUMBA:
        return _gz_unit_matrix(P, *arrs) * f
    out = np.empty((P.shape[0], arrs[0].size))
    n = arrs[0].size
    for k, p in enumerate(P):
        for s0 in range(0, n, 200_000):
            sl = slice(s0, min(n, s0 + 200_000))
            X1 = arrs[0][sl] - p[0]; X2 = arrs[1][sl] - p[0]
            Y1 = arrs[2][sl] - p[1]; Y2 = arrs[3][sl] - p[1]
            Z1 = arrs[4][sl] - p[2]; Z2 = arrs[5][sl] - p[2]
            t = (_corner_np(X2, Y2, Z2) - _corner_np(X1, Y2, Z2)
                 - _corner_np(X2, Y1, Z2) + _corner_np(X1, Y1, Z2)
                 - _corner_np(X2, Y2, Z1) + _corner_np(X1, Y2, Z1)
                 + _corner_np(X2, Y1, Z1) - _corner_np(X1, Y1, Z1))
            out[k, sl] = -t
    return out * f


# ---------------------------------------------------------------------
# normal gravity (WGS84) with free-air reduction
# ---------------------------------------------------------------------

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_GE = 9.7803253359
_WGS84_K = 0.00193185265241
_WGS84_E2 = 0.00669437999014
_WGS84_M = 0.00344978650684


def normal_gravity(lat_deg, height) -> np.ndarray:
    """Normal gravity (microGal) at latitude `lat_deg` (degrees) and
    elevation `height` (m, positive upward): Somigliana formula
    (WGS84) plus second-order free-air expansion,

        gamma(h) = gamma0 [1 - 2/a (1 + f + m - 2 f sin^2 phi) h + 3 h^2 / a^2].

    The elevation above sea level is used (not the ellipsoidal height):
    the slowly varying geoid undulation is neglected (it acts as a
    constant common to the stations of a local network).
    """
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(height, dtype=float)
    s2 = np.sin(phi) ** 2
    g0 = _WGS84_GE * (1.0 + _WGS84_K * s2) / np.sqrt(1.0 - _WGS84_E2 * s2)
    gh = g0 * (1.0 - 2.0 / _WGS84_A * (1.0 + _WGS84_F + _WGS84_M - 2.0 * _WGS84_F * s2) * h
               + 3.0 * h ** 2 / _WGS84_A ** 2)
    return gh * UGAL_PER_SI
