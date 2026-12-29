<p align="center">
  <img src="docs/images/night_logo.png" alt="NIGHT - Nonlinear Integrated GeopHysical Tomography" width="360">
</p>

# NIGHT - Nonlinear Integrated GeopHysical Tomography

Python framework for the **forward modelling** and the **joint inversion** of seismic and
gravimetric data on a continuous 3D model made of radial-kernel nodes (Vp, Vp/Vs, Vp/Rho), with
a model search that adds and removes nodes under an information criterion (BIC/AIC/AICc).

This is the only README of the package. Design details of the classes and the algorithm are in
`ARCHITECTURE.md`, and the flow diagrams are in `INVERSION_FLOW.md`.

**Version:** 0.1 (see `CHANGELOG.md`)

**Status:** research code under development. The forward and inverse modules are available; the current
inversion scheme (amplitude-only optimisation with add/remove moves) still has to be validated end to end, and the
post-processing module is not started.

## Contents

1. [Data types](#1-data-types)
2. [Installation](#2-installation)
3. [Files](#3-files)
4. [Typical workflow](#4-typical-workflow)
5. [Programs](#5-programs)
6. [Conventions](#6-conventions)
7. [License](#7-license)

## 1. Data types

| Dataset (`type` in the TOML) | Observed data | Forward |
|---|---|---|
| `earthquake` | P and S arrival times (`phases.obs`) and hypocentres | fast marching (pyekfmm); hypocentres are relocated during the inversion |
| `dispersion` | group-velocity (CSV) | maps and shortest paths |
| `hv` | H/V curves (`sta,freq,hv,hv_unc`) | Rayleigh ellipticity of the 1D profile under the station |
| `teleseismic` | delays between station pairs (`sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc`) | plane wave (TauP) + eikonal from the station |
| `gravity` | Bouguer-reduced gravity | prisms of density contrast |

All the TOML files are validated strictly: an unknown or misspelt parameter stops the run with
a message that suggests the correct name.

## 2. Installation

```
git clone <repository-url> NIGHT
cd NIGHT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The programs are run from the repository folder; there is no package to install.

Python 3.11 or later with: `numpy`, `scipy`, `pandas`, `h5py`, `pyproj`, `rasterio`, `disba`,
`pyekfmm` (travel times), `obspy` (phase files and teleseismic geometry). Optional:
`numba` (speeds up the gravity prisms; numpy fallback, `NIGHT_NO_NUMBA=1` forces it off), `pyvista`
(only for `plot_model.py`), `matplotlib` (plots).

## 3. Files

| Type | File | Role |
|---|---|---|
| Programs | `forward_run.py` | TOML -> synthetic data |
| | `inversion_run.py` | TOML -> inversion (search with model selection) |
| | `download_topography.py` | downloads the topography (GeoTIFF, GEBCO) |
| | `plot_model.py`, `plot_hv.py`, `plot_diff.py`, `plot_inversion.py` | model in 3D, H/V curves, observed-minus-calculated histograms, evolution of the search |
| Core | `velocity_model.py`, `stations.py`, `datasets.py`, `phase_io.py`, `forward.py`, `topo_io.py` | physical model, data, forward |
| Gravimetry | `gravity_prism.py`, `gravity_bouguer.py` | prisms, Bouguer reduction |
| Inversion | `config.py`, `inversion.py`, `model_search.py`, `parallel.py` | configuration, inversion base and algorithm, parallelism |
| Version | `version.py` | version number, printed by the programs and written in the search log |
| Documents | `README.md`, `ARCHITECTURE.md`, `INVERSION_FLOW.md`, `CHANGELOG.md` | this file, design, diagrams, versions |

## 4. Typical workflow

```
download_topography.py   ->  topography GeoTIFF
forward_run.py           ->  synthetic data from a model
inversion_run.py         ->  best-fit models, computed data, relocated hypocentres, chain of models
plot_*.py                ->  inspection of models, data and misfit
```

## 5. Programs

### 5.1 Model and TOML files

The physical model is a weighted sum of radial kernels decreasing with distance:
`Vp(x,y,z) = sum_i w_i A_Pi / sum_i w_i`, `w_i = K(r_i/R_i)` (the same for Vp/Vs and Vp/Rho;
`Vs = Vp/(Vp/Vs)`, `Rho = Vp/(Vp/Rho)`). Kernels: `gaussian` (default), `exponential`,
`inverse_quadratic`, `inverse_multiquadric`. Node positions are normalised: `x', y'` in [0, 1] along the
model and `z' = (z - topo)/(zmax - topo)` (0 at the topography, 1 at the base). The 8 vertex nodes
(`x', y', z'` in {0, 1}) always exist, keep position and radius, and only their amplitudes are optimised
(`R = 0` in the TOML means automatic radius; the list must contain all of them). In `[model]` and
`[initial_model]` the parallel lists `x, y, z, R, Vp` (+ optional `VpVs`, `VpRho`) hold one element per node,
`R` in m.

Example of a forward configuration (relative paths refer to the folder of the TOML file):

```toml
[projection]
reference = [27.95, -15.60]      # latitude, longitude of the model centre (x = 0, y = 0)

[volume]
Xvol = [-30000.0, 30000.0]       # m
Yvol = [-30000.0, 30000.0]
Zvol = [20000.0]                 # zmax (m); zmin is deduced from the topography
topography = "topo.tif"
DB  = 500.0                      # grid spacings (m): body waves
DSH = 1000.0                     #   surface waves, horizontal
DSV = 200.0                      #   surface waves, vertical
DG  = 1000.0                     #   density (gravimetry)

[model]                          # 8 vertices (R = 0) + one interior node
kernel = "gaussian"
x     = [0, 1, 0, 1, 0, 1, 0, 1, 0.5]
y     = [0, 0, 1, 1, 0, 0, 1, 1, 0.5]
z     = [0, 0, 0, 0, 1, 1, 1, 1, 0.3]
R     = [0, 0, 0, 0, 0, 0, 0, 0, 6000.0]
Vp    = [4000, 4000, 4000, 4000, 6500, 6500, 6500, 6500, 5000]
VpVs  = [1.73, 1.73, 1.73, 1.73, 1.7, 1.7, 1.7, 1.7, 1.7]
VpRho = [2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5, 2.5, 2.5]

[[dataset]]
type        = "earthquake"
hypocenters = "hypocenters.csv"  # date-time,longitude,latitude,depth
stations    = "stations.csv"     # name,lon,lat,elevation
p_prob      = 0.8                # probability of a P / S pick
s_prob      = 0.9
p_err       = 0.1                # uncertainty (s)
s_err       = 0.2
output      = "phases.obs"

[[dataset]]
type     = "gravity"
stations = "stations_gravity.csv"
ref      = "REF"                 # reference station
g_unc    = 10.0                  # microGal
output   = "gravity.csv"
```

For the inversion, `[projection]` and `[volume]` are the same, `[model]` becomes `[initial_model]` (same format)
and the datasets point to the observed data:

```toml
[inversion]
inversion_mode = "Vp_Vs_Rho"     # "Vp" | "Vp_Vs" | "Vp_Vs_Rho" ("Rho" with gravity data only)
iter_max = 100                   # iterations (add + remove)
criterion = "bic"                # "bic" | "aic" | "aicc"
k_max = 100                      # maximum number of parameters
temperature = 0.0                # 0 = improvements only; T > 0 = Metropolis
max_iter_lm = 60                 # LM iterations per cycle
max_iter_optimization = 3        # location -> optimisation cycles
output_prefix = "my_inversion"
log_file = "my_inversion.log"
seed = 42
n_jobs = 1

[[dataset]]
type      = "earthquake"
name      = "eq"
stations  = "stations.csv"
data_file = "phases.obs"
sigma     = 1.0                  # weight sigma_D (fixed)

[[dataset]]
type      = "gravity"
name      = "grav"
stations  = "stations_gravity.csv"
data_file = "gravity.csv"
sigma     = 1.0
```

### 5.2 Forward

```
python forward_run.py config.toml
```

Reads the model and the datasets from the TOML file and writes the synthetic data in the format of the
inputs.

### 5.3 Inversion

```
python inversion_run.py config_inversion.toml            (| tee run.rpt)
```

Optimises the node amplitudes with Levenberg-Marquardt on the weighted residuals
`(obs - calc)/(sigma_D sigma_i)` (relocating the earthquakes between cycles) and searches the number of
nodes: add a node at a random position, LM on all the amplitudes, accept if the information criterion
decreases (or, with `temperature > 0`, with Metropolis probability exp(-Δ/2T)); remove a random added node
(never an initial one nor the one just added), LM, same acceptance rule; repeat. Positions and radii never change after the creation of a node. The old keys
`optimizer`, `optimizer_new`, `max_fev`, `max_fev_new`, `initial_fixed`, `geom_*` are
removed and raise a configuration error. Outputs: initial, best-fit and
best-criterion models (`.h5`, `.toml`), computed data of the best models (same format as the inputs),
relocated hypocentres (`_hypo.csv`) and the chain of all the evaluated models (`_mcmodels.h5`). The
algorithm is described in `ARCHITECTURE.md` and drawn in `INVERSION_FLOW.md`.

### 5.4 Topography and plots

```
python download_topography.py --lon-min -16.0 --lon-max -15.3 --lat-min 27.7 --lat-max 28.2 -o topo.tif
python plot_model.py model.h5 [--view mode=volume|isosurface ...] [--hypocenters ...] [--stations.seismic ...]
python plot_hv.py hv.csv [other.csv ...] [--stations STA1 STA2 ...]
python plot_diff.py observed computed [--output diff.png] [--show]
python plot_inversion.py chain_mcmodels.h5 [--misfit chi2|logprob]
```

Use `--help` on each plotting program for all the options (`plot_diff.py` detects the dataset type; for
earthquakes it shows P and S).

## 6. Conventions

* Code, comments, file names and output files are in English.
* Cartesian model coordinates in m; the projection and reference point are set in `[projection]`.
* Travel-time delays between stations: `dt = t(sta1) - t(sta2)`.

## 7. License

No license has been chosen yet: until a `LICENSE` file is added, all rights are reserved.

---

*Content prepared with AI assistance. It requires review and validation by the responsible staff before official
use. / Contenido elaborado con asistencia de IA. Requiere revisión y validación por personal responsable antes de
su uso oficial.*
