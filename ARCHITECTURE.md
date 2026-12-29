# NIGHT (Nonlinear Integrated GeopHysical Tomography) - architecture of the forward/inversion framework

Diagram of the classes and modules and their relationships, to be kept in the
repository next to the `.py` modules and updated as new datasets/modules are
added.

## Project files

| Type | File | Role |
|---|---|---|
| Programs | `forward_run.py` | TOML -> synthetic data (phases, dispersion, H/V, teleseisms, gravity) |
| | `inversion_run.py` | TOML -> inversion (search with model selection) |
| | `download_topography.py` | downloads the topography (GeoTIFF) |
| | `plot_model.py` | visualises a model (PyVista) |
| | `plot_hv.py` | plot of the H/V curves (CSV `sta,freq,hv,hv_unc`) |
| | `plot_diff.py` | histograms of absolute and percentage observed-minus-calculated differences (dataset type detected automatically; earthquakes: P and S rows) |
| | `plot_inversion.py` | evolution of misfit and criterion along the search |
| Core | `velocity_model.py`, `stations.py`, `datasets.py`, `phase_io.py`, `forward.py`, `topo_io.py` | physical model, data, forward |
| Gravimetry | `gravity_prism.py`, `gravity_bouguer.py` | prisms, Bouguer reduction |
| Inversion | `config.py`, `inversion.py`, `model_search.py`, `parallel.py` | configuration, inversion base and algorithm, parallelism |

**Physical model (continuous).** Weighted sum of radial kernels (RBF) decreasing with
distance: Vp(x,y,z) = sum_i w_i A_Pi / sum_i w_i, with w_i = K(r_i/R_i) and r_i the
Euclidean distance (Cartesian coordinates) from the centre of node i (likewise Vp/Vs and Vp/Rho; Vs = Vp/(Vp/Vs),
Rho = Vp/(Vp/Rho)). Each node has a centre, a radius R (m) and three amplitudes; centres and radii are
shared by the three fields. Kernel (`kernel`): `gaussian` (default), `exponential`,
`inverse_quadratic`, `inverse_multiquadric`. Positions are in NORMALISED coordinates:
x', y' in [0,1] along the model, z' = (z - topo(x,y))/(zmax - topo(x,y)) (0 at the topography,
1 at the base). The 8 nodes at the vertices (x', y', z' in {0,1}) always exist and change
neither position nor radius (determined automatically: 0.4 times the minimum model dimension);
their amplitudes are optimised. In the TOML, `[model]` contains `kernel` and the parallel lists
`x, y, z, R, Vp` (+ optional `VpVs`, `VpRho`), one element per node: x, y, z normalised,
R in m. Nodes with R = 0 are the vertices (automatic radius): the list MUST contain all 8 of them,
each exactly once; the other nodes have R > 0 (even if they lie on an edge); the order is free. Forward and inversion
raise an error if a vertex is missing. `[initial_model]` has the same format (or `model_file` / `initial_model_file`). The
HDF5 format is v5 (dataset `nodes`).

Dependencies: numpy, scipy, h5py, pandas, pyproj, rasterio, disba, obspy;
pyekfmm for travel times; numba (optional, speeds up the prisms; numpy
fallback, can be forced with `NIGHT_NO_NUMBA=1`); pyvista (only for `plot_model.py`).

All TOML files are validated strictly: an unknown parameter
or one with a typo stops the run with a message
suggesting the correct name (`config.ConfigError`).

## General diagram

```
                         +----------------------+
  TOML file  ----------> |       Config         |  (config.py)
                         |  ProjectionConfig     |
                         |  VolumeConfig         |
                         |  ModelConfig          |--+
                         |  AnomalyConfig        |  | build_velocity_model()
                         |  Earthquake/Dispersion/HV/|  |
                         |  GravityDatasetConfig |  |
                         +----------------------+  |
                                                    v
+--------------+                           +---------------+
| topo_io.py   | ---(GeoTIFF)-------------> | VelocityModel |  <- physical core
| read_topo... |                           |               |  Vp, Vp/Vs, Vp/Rho:
+--------------+                           |               |  weighted average of radial
                                           |               |  kernels (nodes);
                                            +-------+-------+     Rho=Vp/VpRho
                                                    | used by
                   +-------------+                 |
                   | StationList | <-- stations ---+
                   | (Station)   |                  |
                   +------+------+                  |
                          | used by                 |
                          v                         v
                   +---------------------------------------+
                   |              Forward                   |  orchestrator
                   |  .velocity_model, .stations             |  (forward.py)
                   |  .earthquakes  : DatasetRegistry --+     |
                   |  .dispersion   : DatasetRegistry --+-+   |
                   |  .hv           : DatasetRegistry --+-+   |
                   |  .teleseismic  : DatasetRegistry --+-+   |
                   |  .gravimetry   : DatasetRegistry --+-+-+ |
                   +---------------------------------------+ | |
                          |                 |                 | |
            +-------------+        +--------+       +---------+
            v                      v                 v
   EarthquakeDataset      DispersionDataset   GravimetryDataset
   (P/S phases, travel    (Rayleigh/Love      (gravity differences,
   time via FMM,          group curves,       3D cell grid,
   locateHypo)            topographic graph)  Newtonian attraction)

   DatasetRegistry[T] / DatasetEntry[T] (datasets.py): container
   {name -> (dataset, sigma_D)} -- same mechanism for the 3 types,
   used by both Forward and Inversion.
```

```
                   +---------------+
  TOML file -----> |  forward_run  |  "Forward" module (synthetic data generation)
                   | run_forward() |  uses Config + VelocityModel + StationList
                   +-------+-------+  + EarthquakeDataset/DispersionDataset/
                           |          GravimetryDataset to write NLLOC phases,
                           v          dispersion curves, gravimetry, rays
                   +---------------+
                   |  phase_io.py  |  phase reading (plugins: generic ObsPy,
                   | read_phase_   |  multi-event NonLinLocObsReader, CSV)
                   |   file()      |
                   +---------------+
```

```
                   +---------------------------------+
  TOML file -----> |  inversion_run                   |  reads [inversion],
                   |  run_inversion_from_config()     |  observed [[dataset]]
                   +----------------+----------------+
                                    | builds
                                    v
                   +---------------------------------+
                   |  ModelSearch (model_search.py)  |  SINGLE algorithm:
                   |  extends Inversion               |  search with model selection
                   +----------------+----------------+  (BIC/AIC/AICc)
                                    | inherits
                                    v
                   +---------------------------------+
                   |  Inversion (inversion.py)        |  residuals, log-probability,
                   |  uses an existing Forward and    |  model bounds,
                   |  modifies forward.velocity_model |  hypocentre location,
                   |  in place; _CoeffParam|  HDF5 saving
                   +---------------------------------+
```

## Inversion algorithm (ModelSearch)

Starting from the initial model, whose amplitudes are first optimised with Levenberg-Marquardt (LM),
each iteration is:

1. **add** a node at a random position and radius (amplitudes equal to the current field at its centre);
2. LM on the amplitudes of ALL the nodes (positions and radii are never modified); the new model is
   accepted if the information criterion (`criterion`: bic, aic, aicc) decreases, or, with
   `temperature` T > 0, with Metropolis probability exp(-Δ/(2T)); otherwise the previous model is restored;
3. **remove** a random node among the removable ones: not the 8 vertices, not the nodes of the initial model
   and not the node just added in this iteration;
4. LM on the amplitudes of all the nodes; same acceptance rule as step 2;
5. back to step 1 (`iter_max` iterations).

There is no Nelder-Mead/Powell step. Position and radius of
a node are fixed when it is created. For earthquake datasets each optimisation (`optimize_all`) alternates
hypocentre location and LM cycles (at most `max_iter_optimization`); each LM run does at most `max_iter_lm`
iterations.

**Text log.** `log_file = "name.log"` in `[inversion]` (relative to the TOML's folder;
default: no log) writes, for each iteration (0 = initial model): number of
nodes, reduced chi2, logprob, k, n and criterion; the add step
(move, values after optimisation), the outcome
(accepted/rejected and why: criterion improves, does not improve, Metropolis test,
invalid model) and the same for the remove step; iterations are separated by
a line of `-`.

The normalised node coordinates must lie in [0,1] and the radii between DB and the maximum
model dimension; `k` (modifiable parameters) never exceeds the number of data.

Inversion modes (`inversion_mode`): `Vp` (node Vp free;
Vp/Vs and Vp/Rho fixed to `vp_vs` and `vp_rho`, so density follows Vp), `Vp_Vs` (+ Vp/Vs;
Vp/Rho fixed to `vp_rho`) and `Vp_Vs_Rho` (all free). `Rho` is a synonym of `Vp` allowed only if all
datasets are gravimetric (otherwise a configuration error is raised).

Output: chain `{prefix}_mcmodels.h5` (all evaluated models),
`{prefix}_initialmodel.*`, `{prefix}_bestfit.*` (maximum log-probability)
and `{prefix}_best<criterion>.*` (minimum criterion).
The `.toml` files of the saved models write `[volume].topography` as a path RELATIVE to the folder of that file (like the configuration files), so a result folder stays usable if moved together with the topography.

## Summary by level

| Level | Classes | Role |
|---|---|---|
| **Config/IO** | `Config`, `InversionRunConfig`, `ProjectionConfig`, `VolumeConfig`, `ModelConfig`, `NodeConfig`, `*DatasetConfig` | Strict parsing and validation of the TOML (forward and inversion) |
| | `topo_io.read_topography_geotiff`, `topo_io.TopographySampler` | GeoTIFF reading/resampling onto the local projection; sampling at arbitrary points (extended topography) |
| | `phase_io.*Reader` | Reading of seismic phases (plugin per format) |
| **Physical model** | `VelocityModel` | Vp/Vs/VpRho: weighted average of radial kernels (nodes, 8 fixed vertices), multi-model HDF5 persistence |
| | `StationList`, `Station` | Stations in local Cartesian coordinates; `stations.adjust_stations_to_topography` lowers the stations found above the model topography to the surface (called by `Forward`, with a warning) and warns about stations outside the model domain |
| **Gravimetry** | `gravity_prism.prism_gz`, `prism_gz_unit`, `normal_gravity` | Analytic attraction of prisms (Nagy 2000, numba) and WGS84 normal gravity with free-air correction |
| | `gravity_bouguer.BouguerReduction` | Bouguer reduction on extended topography (prisms, sea, curvature) and mean-density estimate with Parasnis L1 fit |
| **Data/observables** | `EarthquakeDataset`, `DispersionDataset`, `HVDataset`, `GravimetryDataset` | Forward of a single observable type, given a `VelocityModel` |
| | `DatasetRegistry`, `DatasetEntry` | Container {name -> (dataset, sigma_D)}, reused identically for the 3 types |
| **Orchestration** | `Forward` | Holds together model + stations + the 3 dataset registries |
| | `forward_run.run_forward` | "Forward" module of the suite: TOML -> synthetic data |
| **Inversion** | `Inversion` (+ `_CoeffParam`) | Base: residuals, log-probability, parameters, location, persistence |
| | `ModelSearch` | Inversion algorithm: add/remove elements, LM on the amplitudes, add/remove nodes, BIC/AIC selection |
| | `inversion_run.run_inversion_from_config` | TOML -> inversion, saving of the best models |

## Key note on the Forward/Inversion relationship

`Forward` does not "know" about inversion: it is `Inversion` that takes an
already-built `Forward` and manipulates it (perturbs
`forward.velocity_model`, relocates via
`EarthquakeDataset.locateHypo`, recomputes the forwards via the datasets'
`update*` methods). This is also what allows
`forward_run.py` (synthetic data generation) and `inversion_run.py` to share exactly the same
`Config`/`VelocityModel`/`Forward`.


## Gravimetry: Bouguer reduction and forward on the density contrast

The raw data (differences with respect to the reference) is first reduced
to **residual Bouguer anomalies** (`gravity_bouguer.py`): the normal
gravity (WGS84, free air) is removed, along with the attraction of a reference
body with density `rho0` everywhere below the surface and sea water
(`seawater_density`, default 1025 kg/m^3) up to sea level,
computed with prisms on the extended topography (two resolutions, optional
Earth curvature). `rho0` is fixed with `reference_density` or
estimated with a robust L1 fit (Parasnis) within `density_range`.

The forward (`GravimetryDataset`) then computes **only** the attraction of the
contrast D_rho = rho(x,y,z) - rho0 inside the volume, with exact prisms;
the prism geometry is fixed during the inversion, so the kernels
K[station, prism] are cached and g = K @ D_rho costs a few ms.
The inversion parameters do not change.


## H/V dataset (`type = "hv"`)

Data file `sta,freq,hv,hv_unc` (station, frequency in Hz, H/V ratio,
absolute uncertainty). `HVDataset` (`datasets.py`) interprets H/V as the
ellipticity |H/V| of the fundamental Rayleigh mode and computes it with
`disba.Ellipticity` on the 1D layered profile below each station (the same
profile as the dispersion, `_cell_layered_model`): one call per
station and frequency, with no maps or paths. In the inversion it is a "seismic"
datum (`use_seismic`): it depends on Vp and Vp/Vs (and, weakly, on
density), so it is not allowed with `inversion_mode = "Rho"`. Forward:
`[[dataset]] type = "hv"` with `stations`, `frequencies` or `periods`,
`hv_unc` (Gaussian noise), `output`. Inversion: `type = "hv"`, `name`,
`stations`, `data_file`, `sigma`.


## Teleseismic datasets (`type = "teleseismic"`)

Data file `sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc`: `dt = t(sta1) - t(sta2)`
(raw difference of arrival times, s), teleseism in degrees/km, `phase`
P or S (the last letter counts: Vp or Vs = Vp/(Vp/Vs)). `TeleseismicDataset`
(`datasets.py`) computes `dt` with **reciprocity + Huygens**: below the model
base (z = zmax) the medium is laterally homogeneous, the front is a
plane wave with horizontal slowness `p_h` and direction `u` obtained from TauP
(`earth_model`, default iasp91; receiver = projection reference point),
and the time at the station is `T(s) = min_b [ p_h u.(x_b,y_b) + tau_s(b) ]`
over the base nodes b, with `tau_s` the eikonal field (pyekfmm) with the source
at the station. The fields depend only on (station, wave type) and are
reused for all events; for each (event, station) only a minimum over the base remains.
The eikonal is solved in a box centred on each station, with half-side
`zmax*tan(i_max)` (sin i = p*v_max) plus `margin_extra_cells` cells, on the
lattice of spacing DB anchored at xmin/ymin (result independent of the margin,
verified; ~15x faster than a single extended grid). Outside the model `VelocityModel.getVelExtended`
extrapolates the field with the node kernels (topography of the nearest edge point). Events with no TauP arrival (shadow zone,
distance out of range) or evanescent (p*v >= 1) are ignored with a warning.
Events whose angle of incidence at the base exceeds `max_incidence` (degrees, default 40; `[[dataset]]` of the forward and of the inversion) are also ignored with a warning (regional events, closer than ~25-30 degrees: poor plane-wave approximation). It matters for the cost: the half-side of the eikonal box per station is `(zmax - z_top) * tan(i_max) / DB` cells, so a single event at 10 degrees (sin i ~ 0.85) can make every field ~5 times larger than 30-90 degree events need.
Accuracy (homogeneous model, stations outside the grid, DB=500 m): error on
dt ~0.01 s, which decreases with DB; with stations on the nodes the error cancels.
Forward: `[[dataset]] type = "teleseismic"` with `stations`, `events` (CSV
`lat_e,lon_e,dep_e`), `phases`, `dt_unc`, `earth_model`, `output`: generates all
station pairs for each event and phase.
Inversion: `type = "teleseismic"` with `name`, `stations`, `data_file`, `sigma`.
It counts as seismic data (`use_seismic`); `Inversion` recomputes the fields with
`updateTT()` at every model change, the residuals are `dt_obs - dt_pred` with
sigma = `dt_unc` * the dataset's sigma_D; non-computable dt (phase without a
TauP arrival) are excluded from the chi2. There is no per-event nuisance parameter (the
difference between stations eliminates source and deep mantle).


## Computed data of the best models

Together with `{prefix}_bestfit.*` and `{prefix}_best{criterion}.*`, `inversion_run`
writes for each dataset the data predicted by the model (`_write_predicted_datasets`):
`{prefix}_{tag}_{type}_{name}.csv` with the same columns and rows as the input
(dispersion, H/V, teleseisms, gravimetry) or `.obs` NLLOC_OBS (earthquakes,
with located hypocentres and times = origin + travel time). Values that
cannot be computed are left empty or omitted; gravimetry is reported as
raw data (Bouguer reference field added back).
