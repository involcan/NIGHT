# -*- coding: utf-8 -*-
"""
forward.py
==========

`Forward` class: computes the observables predicted by a given
`VelocityModel` for a set of seismic stations.

Current state: definition and preparation of the datasets (stations +
earthquake phases). The actual computation of the observables
(predicted travel times, dispersion curves, H/V, teleseismic delays,
...) is added in the next steps, once all the datasets are defined.

For each type of observable several distinct datasets can coexist
(e.g. two earthquake catalogues from different sources, or several
time windows), each identified by a name and with its own uncertainty
parameter `sigma` (used during the inversion to weight the
contribution of the residuals of that dataset). This is handled by
`DatasetRegistry` (see `datasets.py`): `forward.earthquakes` is a
registry of `EarthquakeDataset`, not a single fixed dataset.
"""

from __future__ import annotations

from typing import Optional

from datasets import (DatasetRegistry, DispersionDataset, EarthquakeDataset,
                      GravimetryDataset, HVDataset,
                      TeleseismicDataset)
from stations import StationList, adjust_stations_to_topography


class Forward:
    """Single entry point to compute the observables predicted by a
    `VelocityModel` (see `velocity_model.py`) for a fixed set of
    stations.

    Parameters
    ----------
    velocity_model : VelocityModel
        The 3D velocity model (Vp, Vp/Vs) to use for all the
        computations.
    stations : StationList
        The seismic stations, defined once.
    """

    def __init__(self, velocity_model, stations: StationList):
        self.velocity_model = velocity_model
        self.stations = stations
        # stations above the topography of the model are brought down to the surface
        # (otherwise the velocity at their position is undefined); no-op if already done
        adjust_stations_to_topography(stations, velocity_model)
        # : processes for the computation of the dispersion maps (1 = serial,
        # : <=0 = all CPUs); applies to the dispersion datasets created after
        self.n_jobs: int = 1

        # --- registries of the observable datasets ---
        # Earthquakes: one or more catalogues of observed seismic phases
        # (origin time + hypocentre known or to be determined, arrival times
        # at the stations), each with its own sigma.
        self.earthquakes: DatasetRegistry[EarthquakeDataset] = DatasetRegistry(
            factory=lambda: EarthquakeDataset(self.stations, self.velocity_model)
        )

        # Dispersion curves: one or more datasets of group travel
        # times (Rayleigh/Love) between pairs of
        # stations, each with its own sigma.
        self.dispersion: DatasetRegistry[DispersionDataset] = DatasetRegistry(
            factory=lambda: DispersionDataset(self.stations, self.velocity_model)
        )

        # Gravimetry: one or more datasets of station-reference
        # gravity differences, each with its own sigma.
        self.gravimetry: DatasetRegistry[GravimetryDataset] = DatasetRegistry(
            factory=lambda: GravimetryDataset(self.stations, self.velocity_model)
        )

        # H/V: one or more datasets of H/V ratios (Rayleigh ellipticity)
        # at the stations, each with its own sigma.
        self.hv: DatasetRegistry[HVDataset] = DatasetRegistry(
            factory=lambda: HVDataset(self.stations, self.velocity_model)
        )

        # Teleseisms: arrival-time differences between pairs of stations.
        self.teleseismic: DatasetRegistry[TeleseismicDataset] = DatasetRegistry(
            factory=lambda: TeleseismicDataset(self.stations, self.velocity_model)
        )

        # TODO (next steps), same setup (DatasetRegistry):
        # self.explosions = DatasetRegistry(lambda: ExplosionDataset(self.stations))

    @classmethod
    def from_station_csv(cls, velocity_model, station_csv: str,
                          ref_lon: float, ref_lat: float, **csv_kwargs) -> "Forward":
        """Builds a `Forward` reading the stations directly
        from a CSV file of geographic coordinates (lon/lat, + optional
        elevation), converted to local Cartesian coordinates centred on
        (ref_lon, ref_lat) -- see `StationList.from_csv` for the
        optional arguments on column names/delimiter/sign convention
        for z. For a CSV that already has Cartesian coordinates,
        use `StationList.from_csv_cartesian` instead and pass the
        result directly to `Forward(velocity_model, stations)`.
        """
        stations = StationList.from_csv(station_csv, ref_lon, ref_lat, **csv_kwargs)
        return cls(velocity_model, stations)

    # ------------------------------------------------------------
    # Earthquakes: adding/loading datasets with name + sigma.
    # ------------------------------------------------------------

    def add_earthquake_dataset(self, name: str, sigma: float) -> EarthquakeDataset:
        """Creates and registers a new empty `EarthquakeDataset`, called
        `name`, with uncertainty `sigma` (used to weight this
        dataset during the inversion). Returns the dataset, to be
        populated with its `.load(path, ...)` method (also several
        times, if the phases come from several files for the same
        dataset).

        Raises `ValueError` if `name` is already in use: to reload
        a dataset from scratch, remove it first with
        `forward.earthquakes.remove(name)`.
        """
        dataset = self.earthquakes.add(name, sigma)
        dataset.n_jobs = self.n_jobs
        return dataset

    def load_earthquake_dataset(self, name: str, path: str, sigma: float,
                                 format: Optional[str] = None,
                                 warn_unknown_stations: bool = True) -> EarthquakeDataset:
        """Shortcut: creates a new earthquake dataset `name` (with
        uncertainty `sigma`) and immediately loads the phase file `path`
        into it (format registered in `phase_io`, explicit or
        auto-detected). Returns the populated dataset.
        """
        dataset = self.add_earthquake_dataset(name, sigma)
        dataset.load(path, format=format, warn_unknown_stations=warn_unknown_stations)
        return dataset

    # ------------------------------------------------------------
    # Dispersion curves: adding/loading datasets with name + sigma.
    # ------------------------------------------------------------

    def add_dispersion_dataset(self, name: str, sigma: float) -> DispersionDataset:
        """Creates and registers a new empty `DispersionDataset`, called
        `name`, with uncertainty `sigma`. Returns the dataset, to be
        populated with `.load(path)` and then `.updateGroupVelocityMaps()`
        (see `DispersionDataset` in `datasets.py`).
        """
        dataset = self.dispersion.add(name, sigma)
        dataset.n_jobs = self.n_jobs
        return dataset

    def load_dispersion_dataset(self, name: str, path: str, sigma: float,
                                 build_maps: bool = True,
                                 warn_unknown_stations: bool = True) -> DispersionDataset:
        """Shortcut: creates a new dispersion dataset `name`
        (with uncertainty `sigma`), immediately loads the CSV `path`
        into it, and (default) computes the group velocity maps.
        Returns the populated dataset.
        """
        dataset = self.add_dispersion_dataset(name, sigma)
        dataset.load(path, warn_unknown_stations=warn_unknown_stations)
        if build_maps:
            dataset.updateGroupVelocityMaps()
        return dataset

    # ------------------------------------------------------------
    # H/V: adding/loading datasets with name + sigma.
    # ------------------------------------------------------------

    def add_hv_dataset(self, name: str, sigma: float) -> HVDataset:
        """Creates and registers a new empty `HVDataset`, called `name`, with
        uncertainty `sigma`. To be populated with `.load(path)` and then
        `.updateEllipticity()` (see `HVDataset` in `datasets.py`)."""
        dataset = self.hv.add(name, sigma)
        dataset.n_jobs = self.n_jobs
        return dataset

    def load_hv_dataset(self, name: str, path: str, sigma: float,
                        build: bool = True,
                        warn_unknown_stations: bool = True) -> HVDataset:
        """Shortcut: creates the H/V dataset `name`, loads the CSV
        `sta,freq,hv,hv_unc` into it and (default) computes the predicted H/V."""
        dataset = self.add_hv_dataset(name, sigma)
        dataset.load(path, warn_unknown_stations=warn_unknown_stations)
        if build:
            dataset.updateEllipticity()
        return dataset

    # ------------------------------------------------------------
    # Teleseisms: adding/loading datasets with name + sigma.
    # ------------------------------------------------------------

    def add_teleseismic_dataset(self, name: str, sigma: float) -> TeleseismicDataset:
        """Creates and registers an empty `TeleseismicDataset`. To be populated
        with `.load(path)` and then `.updateTT()`."""
        dataset = self.teleseismic.add(name, sigma)
        dataset.n_jobs = self.n_jobs
        return dataset

    def load_teleseismic_dataset(self, name: str, path: str, sigma: float,
                                 build: bool = True,
                                 warn_unknown_stations: bool = True,
                                 max_incidence: Optional[float] = None) -> TeleseismicDataset:
        """Shortcut: creates the dataset `name`, loads the CSV
        `sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc` into it and (default)
        computes the predicted times."""
        dataset = self.add_teleseismic_dataset(name, sigma)
        if max_incidence is not None:
            dataset.max_incidence = float(max_incidence)
        dataset.load(path, warn_unknown_stations=warn_unknown_stations)
        if build:
            dataset.updateTT()
        return dataset

    # ------------------------------------------------------------
    # Gravimetry: adding/loading datasets with name + sigma.
    # ------------------------------------------------------------

    def add_gravimetry_dataset(self, name: str, sigma: float,
                                reference_density: Optional[float] = None) -> GravimetryDataset:
        """Creates and registers a new empty `GravimetryDataset`, called
        `name`, with uncertainty `sigma`. Returns the dataset, to be
        populated with `.load(path)` and then `.updateDensityGrid()` (see
        `GravimetryDataset` in `datasets.py`).

        `reference_density` (kg/m^3) is the mean density rho0 with respect
        to which the forward computes the density deviations (see
        `gravity_bouguer.py`); if None it is set to the mean density of
        the surface rocks of the first model (with a warning).
        """
        ds = self.gravimetry.add(name, sigma)
        if reference_density is not None:
            ds.reference_density = float(reference_density)
        return ds

    def load_gravimetry_dataset(self, name: str, path: str, sigma: float,
                                 build_grid: bool = True,
                                 warn_unknown_stations: bool = True,
                                 reference_density: Optional[float] = None) -> GravimetryDataset:
        """Shortcut: creates a new gravimetry dataset `name`
        (with uncertainty `sigma`), immediately loads the CSV `path`
        into it, and (default) builds the density grid. Returns the
        populated dataset.
        """
        dataset = self.add_gravimetry_dataset(name, sigma, reference_density)
        dataset.load(path, warn_unknown_stations=warn_unknown_stations)
        if build_grid:
            dataset.updateDensityGrid()
        return dataset

    def __repr__(self):
        n_earthquakes = sum(len(entry.dataset) for _, entry in self.earthquakes)
        n_dispersion = sum(len(entry.dataset) for _, entry in self.dispersion)
        n_gravimetry = sum(len(entry.dataset) for _, entry in self.gravimetry)
        n_hv = sum(len(entry.dataset) for _, entry in self.hv)
        n_tele = sum(len(entry.dataset) for _, entry in self.teleseismic)
        return (f"Forward(model: {self.velocity_model.getNNodes()} nodes, "
                f"{len(self.stations)} stations, "
                f"{len(self.earthquakes)} earthquake datasets, "
                f"{n_earthquakes} total events, "
                f"{len(self.dispersion)} dispersion datasets, "
                f"{n_dispersion} total observations, "
                f"{len(self.hv)} H/V datasets, "
                f"{n_hv} total observations, "
                f"{len(self.teleseismic)} teleseismic datasets, "
                f"{n_tele} total observations, "
                f"{len(self.gravimetry)} gravimetry datasets, "
                f"{n_gravimetry} total observations)")

    # ------------------------------------------------------------
    # Computation of the observables: to be implemented in the next steps.
    # ------------------------------------------------------------
    #
    # def predict_earthquake_traveltimes(self, dataset_name, event_index, phase="P"):
    #     """Travel times predicted from the hypocentre of event
    #     `event_index` of dataset `dataset_name` to the stations, given
    #     the VelocityModel (via pyekfmm, point source)."""
    #     raise NotImplementedError
