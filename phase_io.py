# -*- coding: utf-8 -*-
"""
phase_io.py
===========

Reading of seismic phase (picking) files in different formats, with a
plugin architecture: each format is handled by a class implementing the
`PhaseFormatReader` interface, registered in a global list. Adding a new
format in the future means writing a new class and decorating it with
`@register_reader`: no existing code needs to be modified.

Why a plugin architecture makes sense here
------------------------------------------
It is not just a stylistic choice: it is the same scheme ObsPy uses
internally for its own readers (`obspy.read`, `obspy.read_events`,
...). ObsPy itself does not cover all phase formats existing in
seismology -- for example it does not have (and never had) a native
reader for the HypoInverse/Y2000 format, although it is very widespread
(there is an open discussion since 2015 in their tracker, never closed).
So even starting "from ObsPy" as requested, sooner or later a format
that ObsPy does not read will be needed: the plugin architecture exists
exactly for that, and in addition it makes the "generic" ObsPy reader
(which alone already covers QuakeML, NonLinLoc, Nordic/SEISAN, NDK,
ZMAP, ...) a plugin like any other, without special treatment in the
rest of the code.

Common internal representation
------------------------------
Whatever the starting format, each plugin returns an
`obspy.core.event.Catalog`: it is the mature and already complete data
model that ObsPy offers for events/origins/phases (Event, Origin,
Pick, Arrival, ...), so the rest of the code (e.g. `EarthquakeDataset`)
always works on the same structure regardless of the original file
format.
"""

from __future__ import annotations

import csv
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Type

from obspy import UTCDateTime, read_events
from obspy.core.event import (
    Arrival, Catalog, Event, Origin, Pick, WaveformStreamID,
)


class PhaseFormatReader(ABC):
    """Interface that every reading plugin must implement."""

    # : Name of the format (used to select it explicitly and in
    # : error/log messages).
    format_name: str = "unnamed"

    @classmethod
    @abstractmethod
    def can_read(cls, path: str) -> bool:
        """Returns True if the file at `path` appears to be in this
        format. It must be cheap and avoid false positives
        (it is tried on each file until one answers True).
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def read(cls, path: str) -> Catalog:
        """Reads the file and returns an `obspy.core.event.Catalog`."""
        raise NotImplementedError


# ---------------------------------------------------------------------
# Plugin registry
# ---------------------------------------------------------------------

_REGISTRY: Dict[str, Type[PhaseFormatReader]] = {}


def register_reader(cls: Type[PhaseFormatReader]) -> Type[PhaseFormatReader]:
    """Decorator: registers a `PhaseFormatReader` class in the global
    registry of available formats.

        @register_reader
        class MyFormatReader(PhaseFormatReader):
            format_name = "myformat"
            ...
    """
    if not issubclass(cls, PhaseFormatReader):
        raise TypeError(f"{cls} must derive from PhaseFormatReader")
    _REGISTRY[cls.format_name] = cls
    return cls


def available_formats() -> List[str]:
    """List of the names of the currently registered formats."""
    return list(_REGISTRY.keys())


def read_phase_file(path: str, format: Optional[str] = None) -> Catalog:
    """Reads a seismic phase file, in an explicit or auto-detected
    format.

    Parameters
    ----------
    path : str
        Path of the file to read.
    format : str, optional
        Name of a registered format (see `available_formats()`).
        If omitted, each registered plugin is tried (in registration
        order) by calling its `can_read(path)`, and the first one that
        answers True is used.

    Returns
    -------
    obspy.core.event.Catalog
    """
    if format is not None:
        try:
            reader = _REGISTRY[format]
        except KeyError:
            raise ValueError(
                f"Format {format!r} not registered. "
                f"Available formats: {available_formats()}"
            )
        return reader.read(path)

    for reader in _REGISTRY.values():
        if reader.can_read(path):
            return reader.read(path)

    raise ValueError(
        f"No registered plugin recognizes the file {path!r}. "
        f"Available formats: {available_formats()}. "
        "Explicitly specify 'format=' or add a new "
        "plugin with @register_reader."
    )


# ---------------------------------------------------------------------
# Plugin 1: generic reader based on ObsPy (QuakeML, NonLinLoc,
# Nordic/SEISAN, NDK, ZMAP, ...): covers most common cases
# without writing anything specific.
# ---------------------------------------------------------------------

@register_reader
class ObsPyGenericReader(PhaseFormatReader):
    """Delegates parsing to `obspy.read_events`, which auto-detects
    QuakeML, NonLinLoc (.hyp), Nordic/SEISAN (s-file), NDK, ZMAP, and
    other formats supported by ObsPy. It is the "default" plugin:
    since it already covers many formats, it is kept last in the
    auto-detection order so that the more specific plugins (see below)
    take precedence when they recognize the file with certainty.
    """
    format_name = "obspy"

    @classmethod
    def can_read(cls, path: str) -> bool:
        try:
            cat = read_events(path)
            return len(cat) > 0
        except Exception:
            return False

    @classmethod
    def read(cls, path: str) -> Catalog:
        return read_events(path)


# ---------------------------------------------------------------------
# Plugin 2: NonLinLoc phase/observation file (NLLOC_OBS).
#
# REAL case (not a toy example like the CSV below) of a format that
# ObsPy can WRITE (`Catalog.write(..., format="NLLOC_OBS")`, registered
# in `obspy.io.nlloc.core.write_nlloc_obs`) but not read: there is no
# reader registered for this format in ObsPy (only for NLLOC_HYP, the
# OUTPUT file of NonLinLoc with the hypocentre already computed). An
# .obs file contains only the phases (no hypocentre: it is precisely the
# NonLinLoc input, one file per event) -- exactly the "ObsPy does not
# cover this format" case anticipated when the plugin architecture was
# chosen.
#
# Format (one line per phase, columns separated by spaces):
#   STATION INSTRUMENT COMPONENT ONSET PHASE POLARITY YYYYMMDD HHMM
#   SS.SSSS GAU ERRMAG CODA AMPLITUDE PERIOD
# with GAU a fixed literal (type of error distribution) and ERRMAG the
# pick uncertainty in seconds. An optional line
# `PUBLIC_ID <id>` at the top identifies the event. See
# `obspy.io.nlloc.core.write_nlloc_obs` for the source of the format
# (also used here to generate the synthetic data).
# ---------------------------------------------------------------------

@register_reader
class NonLinLocObsReader(PhaseFormatReader):
    """Reader for the NLLOC_OBS format (NonLinLoc phases): no
    hypocentre (picks only) -- consistent with the fact that it is
    precisely the location input.

    [CLARIFIED by the author, point 1] A file may contain MULTIPLE events,
    concatenated and separated by an empty line (this is how
    `forward_run.generate_earthquake_dataset` writes them: it generates
    one NLLOC_OBS file per event in a temporary folder and then merges
    them into a single file): each non-empty block becomes a separate
    `Event` in the returned `Catalog`.
    """
    format_name = "nlloc_obs"

    @staticmethod
    def _parse_line(line: str):
        """Returns (station, phase, pick_time, uncertainty) from a data
        line, or None if the line is not in the expected format."""
        parts = line.split()
        if len(parts) != 14 or parts[9] != "GAU":
            return None
        station, _instrument, _component, _onset, phase, _fm, \
            date, hourminute, seconds = parts[:9]
        err_mag = parts[10]
        try:
            if len(date) != 8 or len(hourminute) != 4:
                return None
            year, month, day = int(date[0:4]), int(date[4:6]), int(date[6:8])
            hour, minute = int(hourminute[0:2]), int(hourminute[2:4])
            sec = float(seconds)
            uncertainty = float(err_mag)
        except ValueError:
            return None
        pick_time = UTCDateTime(year, month, day, hour, minute, 0) + sec
        return station, phase, pick_time, uncertainty

    @classmethod
    def can_read(cls, path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("PUBLIC_ID"):
                        continue
                    return cls._parse_line(line) is not None
        except Exception:
            return False
        return False  # empty file

    @classmethod
    def read(cls, path: str) -> Catalog:
        with open(path, encoding="utf-8") as f:
            content = f.read()

        # blocks separated by one or more empty lines; `strip()` removes
        # any leading/trailing empty lines before the split.
        blocks = re.split(r"\n\s*\n", content.strip())

        events: List[Event] = []
        for block in blocks:
            if not block.strip():
                continue
            event = Event()
            for line in block.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("PUBLIC_ID"):
                    event.resource_id = line.split(None, 1)[1].strip()
                    continue
                parsed = cls._parse_line(line)
                if parsed is None:
                    raise ValueError(f"{path}: line not recognized in NLLOC_OBS format: {line!r}")
                station, phase, pick_time, uncertainty = parsed
                pick = Pick(
                    time=pick_time,
                    waveform_id=WaveformStreamID(station_code=station),
                    phase_hint=phase,
                )
                pick.time_errors.uncertainty = uncertainty
                event.picks.append(pick)
            events.append(event)
        return Catalog(events=events)


# ---------------------------------------------------------------------
# Plugin 3: "simple" CSV picking format, defined here as a concrete
# example of a format NOT supported by ObsPy (unlike
# HypoInverse/Y2000 -- a real case with the same problem -- this
# is a format invented to be easily verifiable, but the procedure to
# add HypoInverse or another real format is identical: just write the
# parsing below).
#
# Expected format (one line per phase, mandatory header):
#   event_id,origin_time,ev_x,ev_y,ev_z,station,phase,pick_time
# with event_id repeated on all lines of the same event,
# origin_time/pick_time in ISO8601 (any format recognized by
# obspy.UTCDateTime), ev_x/ev_y/ev_z the hypocentre in the Cartesian
# system of the VelocityModel.
# ---------------------------------------------------------------------

@register_reader
class SimpleCSVPhaseReader(PhaseFormatReader):
    """Reader for a 'home-made' CSV phase format: a concrete example
    of how to write a plugin for a format that ObsPy does not read
    natively (the same procedure applies to a real format such as
    HypoInverse/Y2000).
    """
    format_name = "simple_csv"

    _required_cols = {"event_id", "origin_time", "ev_x", "ev_y", "ev_z",
                       "station", "phase", "pick_time"}

    @classmethod
    def can_read(cls, path: str) -> bool:
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                return cls._required_cols.issubset(set(reader.fieldnames or []))
        except Exception:
            return False

    @classmethod
    def read(cls, path: str) -> Catalog:
        events_by_id: Dict[str, Event] = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            missing = cls._required_cols - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Missing columns in the CSV: {missing}")

            for row in reader:
                eid = row["event_id"]
                if eid not in events_by_id:
                    origin = Origin(
                        time=UTCDateTime(row["origin_time"]),
                        # NB: QuakeML requires longitude/latitude/depth;
                        # for a local Cartesian model we use them only
                        # as containers and keep the true Cartesian
                        # coordinates in the extra fields (see below).
                        longitude=0.0, latitude=0.0, depth=float(row["ev_z"]),
                    )
                    # native Cartesian coordinates of the VelocityModel,
                    # kept without going through lat/lon:
                    origin.extra = {
                        "x": {"value": float(row["ev_x"]), "namespace": "forward"},
                        "y": {"value": float(row["ev_y"]), "namespace": "forward"},
                        "z": {"value": float(row["ev_z"]), "namespace": "forward"},
                    }
                    ev = Event(origins=[origin])
                    ev.preferred_origin_id = origin.resource_id
                    events_by_id[eid] = ev

                ev = events_by_id[eid]
                origin = ev.preferred_origin()
                wid = WaveformStreamID(station_code=row["station"])
                pick = Pick(time=UTCDateTime(row["pick_time"]),
                            waveform_id=wid, phase_hint=row["phase"])
                ev.picks.append(pick)
                origin.arrivals.append(
                    Arrival(pick_id=pick.resource_id, phase=row["phase"])
                )

        return Catalog(events=list(events_by_id.values()))
