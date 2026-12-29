# Changelog

Versions are numbered `MAJOR.MINOR` (`MAJOR.MINOR.PATCH` for corrections only). While the major number is 0 the
TOML format, the file formats and the programs may change from one version to the next. The number is defined in
`version.py`; every release has a Git tag `vX.Y`.

## 0.1 - 2026-12-29

First packaged version.

* Forward: synthetic data for local earthquakes, surface-wave dispersion, H/V, teleseismic delays and gravity.
* Inverse: search with model selection (BIC/AIC/AICc) that adds and removes nodes and optimises only their
  amplitudes (Levenberg-Marquardt), with optional Metropolis acceptance (`temperature`).
* Utilities: topography download and plots of models, data and search evolution.

Known limitations: the current inversion scheme has not been validated end to end; the post-processing module is
not started.
