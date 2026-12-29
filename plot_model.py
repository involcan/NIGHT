# -*- coding: utf-8 -*-
"""
plot_model.py
=============

3D visualization of a `VelocityModel` with PyVista.

The model can be read indifferently from:
  - an HDF5 file (`.h5`/`.hdf5`, written by `VelocityModel.write`: also the
    `*_bestmodel.h5`, `*_initialmodel.h5` files and the `*_mcmodels.h5`
    chain, which contains many models: see `--index`);
  - a TOML file (`.toml`): those written by `forward_run`/`inversion_run`
    (`*_initialmodel.toml`, `*_bestmodel.toml`), a forward configuration
    file ([model] section) or an inversion one ([initial_model]
    section).

Conventions: x, y in metres (local projection); in the plot the vertical
axis is the ELEVATION (positive upward, z_plot = -z of the model), so the
topography is at the top and the model extends down to -zmax. The
topography is shown by default (semi-transparent surface, so that the
volume below is visible); it is hidden with `--view.topo off` (the volume
is still cut at the topography).

Usage (examples):

    python3 plot_model.py model_bestmodel.h5 --view Vp
    python3 plot_model.py model_initialmodel.toml --view VpVs --view.mode isosurface \\
        --view.nodes on --hypocenters hypocenters.csv \\
        --stations.seismic stations_seismic.csv --stations.gravity stations_gravity.csv
    python3 plot_model.py gc_mcmodels.h5 --index 120 --view Rho --view.interactive on

Options (names as requested; the on/off values also accept true/false,
yes/no, 1/0):

  view               Vp | Vs | Rho | VpVs | VpRho (case-insensitive). Default Vp.
  view.mode          volume (default) | isosurface
  view.minval        minimum of the value range (default: from the data)
  view.maxval        maximum of the value range (default: from the data)
  view.colormap      default turbo_r
  view.opacity       default 0.5
  view.nodes         on/off (default off): centres of the free nodes (not the vertices)
  view.topo          on/off (default on): topography surface
  view.interactive   on/off (default off): interactive window; if off, PNG

  hypocenters        CSV of the hypocentres
  hypocenters.size   default 10
  hypocenters.colors default black   (hypocenters.color also accepted)

  stations.seismic        CSV of the seismic stations
  stations.seismic.size   default 20
  stations.seismic.color  default blue
  stations.gravity        CSV of the gravimetry stations
  stations.gravity.size   default 20
  stations.gravity.color  default red

Additional options (not requested, all optional):

  --output FILE        output PNG (default: <model file>_<view>.png)
  --index N            model to read from an H5 with several models (1-based;
                       default: the last one)
  --reference LAT LON  reference of the local projection. Needed for CSVs
                       with geographic coordinates (lon/lat) when the model
                       is an H5 (which does not store it); in a TOML it is
                       read from [projection] (and this option, if given,
                       overrides it)
  --grid-spacing M     step (m) of the model sampling grid
                       (default: the DB parameter of the model)
  --view.levels N      number of isosurfaces in isosurface mode (default 5)
  --view.topo-opacity  opacity of the topography (default 0.3)
  --topo-spacing M     step (m) of the topography if the TOML points to a
                       GeoTIFF (default 100)
  --window-size W H    size (pixels) of the window/PNG (default 1600 1000)

CSV formats:
  hypocentres: `longitude,latitude,depth` (as in forward_run; `depth` is
             the depth z, positive downward; optional `date-time`
             column) or Cartesian `x,y,z`.
  stations:  `name,lon,lat,elevation` (as in stations.py; `elevation` is
             the elevation, positive upward) or Cartesian `name,x,y,z`.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from velocity_model import N_CORNERS, VelocityModel  # noqa: E402

_VIEWS = {"vp": "Vp", "vs": "Vs", "rho": "Rho", "vpvs": "VpVs", "vprho": "VpRho"}
_UNITS = {"Vp": "m/s", "Vs": "m/s", "Rho": "kg/m^3", "VpVs": "", "VpRho": ""}


# ---------------------------------------------------------------------
# reading the model
# ---------------------------------------------------------------------

def load_model(path: str, index: Optional[int] = None, topo_spacing: float = 100.0
               ) -> Tuple[VelocityModel, Optional[Tuple[float, float]]]:
    """Reads a model from H5 or TOML. Returns (model, reference)
    where the reference is (lat, lon) if known (TOML), otherwise None."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5", ".hdf"):
        n = VelocityModel.count_models(path)
        if n < 1:
            raise ValueError(f"{path!r}: no model in the file")
        idx = n if index is None else index
        if not (1 <= idx <= n):
            raise ValueError(f"--index={idx} not valid: the file contains {n} models (1..{n})")
        if n > 1:
            print(f"{path}: {n} models in the file, using model {idx}")
        return VelocityModel.read(path, idx), None

    if ext == ".toml":
        import tomllib
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        ref = None
        if "projection" in raw and "reference" in raw["projection"]:
            lat, lon = raw["projection"]["reference"]
            ref = (float(lat), float(lon))
        if "model" in raw and raw["model"]:
            from config import Config
            cfg = Config.from_file(path)
            return cfg.build_velocity_model(topo_spacing=topo_spacing), ref
        if "initial_model" in raw:
            from config import InversionRunConfig
            cfg = InversionRunConfig.from_file(path)
            return cfg.build_initial_model(topo_spacing=topo_spacing), ref
        raise ValueError(f"{path!r}: the TOML contains neither [model] nor [initial_model]")

    raise ValueError(f"{path!r}: extension {ext!r} not recognized (expected .h5 or .toml)")


# ---------------------------------------------------------------------
# sampling the model
# ---------------------------------------------------------------------

def sample_model(model: VelocityModel, view: str, spacing: float):
    """Samples the quantity `view` on a regular grid covering the whole
    volume (from the highest elevation of the topography down to -zmax).
    Returns (xs, ys, elev, data[nx,ny,nz]) with `elev` in metres of
    elevation (positive upward) and nan above the topography."""
    d = float(spacing)
    xs = np.arange(model.xmin, model.xmax + d / 2, d)
    ys = np.arange(model.ymin, model.ymax + d / 2, d)
    elev_top = -model.min_topo_z()
    elev_bot = -model.zmax
    nz = int(np.ceil((elev_top - elev_bot) / d)) + 1
    elev = elev_bot + np.arange(nz) * d

    X, Y, E = np.meshgrid(xs, ys, elev, indexing="ij")
    vp, vpvs, vprho = model._compute_fields(X, Y, -E)  # z = -elevation
    with np.errstate(divide="ignore", invalid="ignore"):
        fields = {
            "Vp": vp,
            "Vs": vp / vpvs,
            "VpVs": vpvs,
            "VpRho": vprho,
            "Rho": np.where(vprho == 0, np.nan, vp / vprho),
        }
    return xs, ys, elev, np.asarray(fields[view], dtype=float)


def _fill_above_topography(data: np.ndarray) -> np.ndarray:
    """Replaces the nans (air above the topography) with the value of the
    highest valid cell of the same column: needed by the isosurfaces, to
    avoid creating false jumps of value along the topography."""
    k = np.arange(data.shape[2])[None, None, :]
    valid = np.isfinite(data)
    last = np.maximum.accumulate(np.where(valid, k, -1), axis=2)
    filled = np.take_along_axis(data, np.clip(last, 0, None), axis=2)
    filled[last < 0] = np.nan
    return filled


# ---------------------------------------------------------------------
# reading the CSVs (hypocentres, stations)
# ---------------------------------------------------------------------

def _need_reference(reference, what: str) -> Tuple[float, float]:
    if reference is None:
        raise ValueError(
            f"{what}: the CSV has geographic coordinates (lon/lat) but there is no "
            "projection reference point (an H5 does not store it). "
            "Pass --reference LAT LON (the same as [projection] of the model)."
        )
    return reference


def read_hypocenters(path: str, reference) -> np.ndarray:
    """Returns an (N,3) array of (x, y, elevation). `depth`/`z` is the
    depth (positive downward): elevation = -depth."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        rows = list(reader)
    if {"longitude", "latitude", "depth"} <= cols:
        lat0, lon0 = _need_reference(reference, f"hypocentres {path!r}")
        from stations import StationList
        local = StationList(lon0, lat0)
        lon = np.array([float(r["longitude"]) for r in rows])
        lat = np.array([float(r["latitude"]) for r in rows])
        depth = np.array([float(r["depth"]) for r in rows])
        x, y = local.project(lon, lat)
    elif {"x", "y", "z"} <= cols:
        x = np.array([float(r["x"]) for r in rows])
        y = np.array([float(r["y"]) for r in rows])
        depth = np.array([float(r["z"]) for r in rows])
    else:
        raise ValueError(f"{path!r}: the columns longitude,latitude,depth "
                         f"or x,y,z are required (found {sorted(cols)})")
    return np.column_stack([x, y, -depth])


def read_stations(path: str, reference) -> np.ndarray:
    """Returns an (N,3) array of (x, y, elevation). For `name,lon,lat,
    elevation` the elevation is `elevation`; for `name,x,y,z` it is -z."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        cols = set(csv.DictReader(f).fieldnames or [])
    if {"name", "lon", "lat"} <= cols:
        lat0, lon0 = _need_reference(reference, f"stations {path!r}")
        from stations import StationList
        sl = StationList.from_csv(path, lon0, lat0)
    elif {"name", "x", "y"} <= cols:
        from stations import StationList
        lat0, lon0 = reference if reference is not None else (0.0, 0.0)
        sl = StationList.from_csv_cartesian(path, lon0, lat0)
    else:
        raise ValueError(f"{path!r}: the columns name,lon,lat[,elevation] "
                         f"or name,x,y,z are required (found {sorted(cols)})")
    return np.array([[st.x, st.y, -st.z] for st in sl.to_dict().values()])


# ---------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------

def render_scene(args, view: str, unit: str, xs, ys, elev, data, spacing: float,
                 topo_x, topo_y, topo_z, extras=None, title=None) -> "pv.Plotter":
    """Draws the PyVista scene from an already sampled field: `data[nx,ny,nz]`
    on the regular grid (xs, ys, elev) (elev = elevation, positive
    upward; nan = air). `topo_x, topo_y, topo_z` describe the topography
    (z positive downward). `extras(pl, topo_interp)` is an optional
    callback to add other objects (node centres); `title` is the text
    at the top left (default: `view`).
    """
    import pyvista as pv
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from scipy.interpolate import RegularGridInterpolator

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError("the model has no finite values in the sampled volume")
    vmin = float(finite.min()) if args.minval is None else float(args.minval)
    vmax = float(finite.max()) if args.maxval is None else float(args.maxval)
    if vmax <= vmin:  # uniform model (or degenerate range): widen slightly
        pad = max(abs(vmin) * 1e-3, 1e-6)
        vmin, vmax = vmin - pad, vmax + pad
    print(f"{view}: data range [{finite.min():.6g}, {finite.max():.6g}], "
          f"range shown [{vmin:.6g}, {vmax:.6g}]  (grid {data.shape}, step {spacing:g} m)")

    pl = pv.Plotter(off_screen=not args.interactive, window_size=list(args.window_size))
    pl.set_background("white")
    cmap = colormaps[args.colormap]
    bar_title = f"{view} ({unit})" if unit else view
    name = view

    grid = pv.ImageData(dimensions=data.shape, spacing=(spacing,) * 3,
                        origin=(xs[0], ys[0], elev[0]))

    # ---- topography: (x,y) grid -> elevation ------------------------
    TX, TY = np.meshgrid(topo_x, topo_y, indexing="ij")
    topo_elev = -np.asarray(topo_z, dtype=float)
    topo = pv.StructuredGrid(TX, TY, topo_elev).extract_surface(algorithm='dataset_surface')
    topo_interp = RegularGridInterpolator((topo_x, topo_y), topo_elev,
                                          bounds_error=False, fill_value=None)

    # ---- volume or isosurfaces --------------------------------------
    if args.mode == "volume":
        # the nans (air above the topography) must be transparent: the
        # first n_pad entries of the colour/opacity table are reserved for a
        # sentinel value below vmin, with opacity 0. The effective range of
        # the map is extended accordingly; the colour bar is drawn
        # separately with the exact range [vmin, vmax].
        n_tot, n_pad = 250, 8  # NB: PyVista renders an opacity array of exactly 256 entries as empty
        n_main = n_tot - n_pad
        span = (vmax - vmin) * n_tot / n_main
        clim = (vmax - span, vmax)  # vmin falls exactly on the n_pad entry
        colors = np.vstack([np.repeat(np.asarray(cmap(0.0))[None, :], n_pad, axis=0),
                            cmap(np.linspace(0.0, 1.0, n_main))])
        opac = np.concatenate([np.zeros(n_pad), np.full(n_main, float(args.opacity))])
        vals = np.clip(data, vmin, vmax)
        vals = np.where(np.isfinite(data), vals, clim[0])
        grid.point_data[name] = vals.flatten(order="F")
        pl.add_volume(grid, scalars=name, cmap=ListedColormap(colors), clim=clim,
                      opacity=opac, opacity_unit_distance=10 * spacing, show_scalar_bar=False,
                      shade=False)
    else:
        filled = _fill_above_topography(data)
        grid.point_data[name] = np.clip(filled, vmin, vmax).flatten(order="F")
        levels = np.linspace(vmin, vmax, args.levels + 2)[1:-1]
        contours = grid.contour(isosurfaces=list(levels), scalars=name)
        if contours.n_points:
            pts = contours.points
            keep = pts[:, 2] <= topo_interp(pts[:, :2]) + 0.5 * spacing
            contours = contours.extract_points(keep, adjacent_cells=False)\
                .extract_surface(algorithm='dataset_surface') if keep.any() else None
        if contours is not None and contours.n_points:
            pl.add_mesh(contours, scalars=name, cmap=cmap, clim=(vmin, vmax),
                        opacity=float(args.opacity), show_scalar_bar=False,
                        smooth_shading=True)
        else:
            print("Warning: no isosurface in the requested range "
                  "(uniform model or range outside the data?)")

    # colour bar with the exact range (invisible dummy mesh)
    dummy = pv.PolyData(np.array([[xs[0], ys[0], elev[0]]] * 2, dtype=float))
    dummy[name] = np.array([vmin, vmax])
    pl.add_mesh(dummy, scalars=name, cmap=cmap, clim=(vmin, vmax), opacity=0.0,
                show_scalar_bar=True,
                scalar_bar_args=dict(title=bar_title, color="black", n_labels=5, fmt="%.4g",
                                     vertical=True))

    # ---- topography (view.topo) -------------------------------------
    if args.topo:
        pl.add_mesh(topo, color="lightgray", opacity=float(args.topo_opacity),
                    smooth_shading=True, show_scalar_bar=False)

    if extras is not None:
        extras(pl, topo_interp)

    # ---- hypocentres and stations -----------------------------------
    reference = args.reference_resolved
    for path, size, color, label, reader in (
        (args.hypocenters, args.hypocenters_size, args.hypocenters_colors,
         "hypocentres", read_hypocenters),
        (args.stations_seismic, args.stations_seismic_size, args.stations_seismic_color,
         "seismic stations", read_stations),
        (args.stations_gravity, args.stations_gravity_size, args.stations_gravity_color,
         "gravimetry stations", read_stations),
    ):
        if path:
            pts = reader(path, reference)
            print(f"{len(pts)} {label} from {path} ({color}, size {size:g})")
            pl.add_mesh(pv.PolyData(pts), color=color, point_size=float(size),
                        render_points_as_spheres=True)

    pl.show_bounds(grid="back", location="outer", color="black", xtitle="x (m)",
                   ytitle="y (m)", ztitle="elevation (m)", font_size=10)
    pl.add_axes(color="black")
    pl.add_text(title or f"{view}", position="upper_left", color="black", font_size=11)
    pl.camera_position = "iso"
    return pl


def build_scene(model: VelocityModel, args) -> "pv.Plotter":
    import pyvista as pv

    view = args.view
    spacing = args.grid_spacing if args.grid_spacing else float(model.DB)
    xs, ys, elev, data = sample_model(model, view, spacing)

    def extras(pl, topo_interp):
        # ---- centres of the free nodes ----------------------------------
        if args.nodes:
            cx, cy, cz = model.getNodeCenters()
            centers = [[x, y, -z] for x, y, z in zip(cx[N_CORNERS:], cy[N_CORNERS:], cz[N_CORNERS:])]
            if centers:
                pl.add_mesh(pv.PolyData(np.array(centers, dtype=float)), color="magenta",
                            point_size=18, render_points_as_spheres=True)
                print(f"{len(centers)} free nodes (centres in magenta)")

    return render_scene(args, view, _UNITS[view], xs, ys, elev, data, spacing,
                        model._topo_x, model._topo_y, model._topo_z, extras)


# ---------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------

def _onoff(value: str) -> bool:
    v = str(value).strip().lower()
    if v in ("on", "true", "yes", "1", "si", "y"):
        return True
    if v in ("off", "false", "no", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"value {value!r} not valid: use on or off")


def _view(value: str) -> str:
    key = str(value).strip().lower()
    if key not in _VIEWS:
        raise argparse.ArgumentTypeError(
            f"unknown view={value!r} (expected Vp, Vs, Rho, VpVs or VpRho)")
    return _VIEWS[key]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="3D visualization of a model (H5 or TOML) with PyVista.",
        allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Options (names as requested")[0].split("Usage (examples):")[1])
    p.add_argument("model", help="model file (.h5 or .toml)")
    p.add_argument("--view", dest="view", type=_view, default="Vp",
                   help="Vp|Vs|Rho|VpVs|VpRho (default Vp)")
    add_scene_args(p)
    p.add_argument("--index", type=int, default=None, help="model index in an H5")
    p.add_argument("--grid-spacing", dest="grid_spacing", type=float, default=None)
    p.add_argument("--topo-spacing", dest="topo_spacing", type=float, default=100.0)
    return p


def add_scene_args(p: argparse.ArgumentParser) -> None:
    """Common appearance options (view.*, hypocenters*, stations.*, output,
    reference, window-size)."""
    p.add_argument("--view.mode", dest="mode", choices=["volume", "isosurface"],
                   type=str.lower, default="volume")
    p.add_argument("--view.minval", dest="minval", type=float, default=None)
    p.add_argument("--view.maxval", dest="maxval", type=float, default=None)
    p.add_argument("--view.colormap", dest="colormap", default="turbo_r")
    p.add_argument("--view.opacity", dest="opacity", type=float, default=0.5)
    p.add_argument("--view.nodes", dest="nodes", type=_onoff, default=False)
    p.add_argument("--view.topo", dest="topo", type=_onoff, default=True)
    p.add_argument("--view.interactive", dest="interactive", type=_onoff, default=False)
    p.add_argument("--view.levels", dest="levels", type=int, default=5)
    p.add_argument("--view.topo-opacity", dest="topo_opacity", type=float, default=0.3)

    p.add_argument("--hypocenters", dest="hypocenters", default=None)
    p.add_argument("--hypocenters.size", dest="hypocenters_size", type=float, default=10)
    p.add_argument("--hypocenters.colors", "--hypocenters.color",
                   dest="hypocenters_colors", default="black")

    p.add_argument("--stations.seismic", dest="stations_seismic", default=None)
    p.add_argument("--stations.seismic.size", dest="stations_seismic_size",
                   type=float, default=20)
    p.add_argument("--stations.seismic.color", dest="stations_seismic_color", default="blue")
    p.add_argument("--stations.gravity", dest="stations_gravity", default=None)
    p.add_argument("--stations.gravity.size", dest="stations_gravity_size",
                   type=float, default=20)
    p.add_argument("--stations.gravity.color", dest="stations_gravity_color", default="red")

    p.add_argument("--output", default=None, help="output PNG (if view.interactive is off)")
    p.add_argument("--reference", type=float, nargs=2, metavar=("LAT", "LON"), default=None)
    p.add_argument("--window-size", dest="window_size", type=int, nargs=2,
                   metavar=("W", "H"), default=[1600, 1000])


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    model, toml_ref = load_model(args.model, args.index, args.topo_spacing)
    args.reference_resolved = tuple(args.reference) if args.reference else toml_ref

    pl = build_scene(model, args)
    if args.interactive:
        pl.show()
    else:
        out = args.output or f"{os.path.splitext(os.path.basename(args.model))[0]}_{args.view}.png"
        pl.show(screenshot=out)
        print(f"Image saved in {out}")


if __name__ == "__main__":
    main()
