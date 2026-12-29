#!/usr/bin/env python3
"""Histograms of the difference between an OBSERVED dataset and the same
COMPUTED dataset (e.g. the one written by `inversion_run.py` for the
bestfit / bestbic models, in the same format as the input file).

For each dataset two histograms are drawn:
  - on the left the ABSOLUTE difference  observed - computed
    (units of the data: s, microGal, H/V dimensionless);
  - on the right the RELATIVE PERCENTAGE difference
    100 * (observed - computed) / |observed|   (`--rel-ref calc` to
    divide by the computed value).

The dataset type is recognized automatically, from the CSV columns or
from the phase file format:
  - dispersion    sta1,sta2,freq,ray_group,...   (Rayleigh and Love overlaid)
  - H/V           sta,freq,hv,hv_unc
  - teleseisms    sta1,sta2,lat_e,lon_e,dep_e,phase,dt,dt_unc  (one series per phase)
  - gravimetry    sta,ref,delta,unc
  - earthquakes   phase file (NLLOC_OBS, ...): TWO pairs of histograms,
                  one row for the P phases and one for the S phases

The rows of the two files are paired by key (stations, frequency, ...); the
rows present in only one file are ignored (and counted). For earthquakes the
phases are paired by (station, phase) and nearest arrival time (within
`--tol` seconds): the two catalogues have different origins (those of the
computed one are the located hypocentres), but the observed and computed
arrival time of the same phase differ only by the residual. The difference is
t_obs - t_calc. For the PERCENTAGE difference of the earthquakes the travel
time (t_arrival - origin) is needed: it is read from the CSV of the located
hypocentres (`--hypo`, or `{prefix}_{tag}_hypo[_{name}].csv` next to the
computed file, if present); without it, the earthquakes have only the
absolute histogram.

Usage:
    python plot_diff.py observed computed [--output diff.png] [--show]
                        [--bins 40] [--clip 98] [--rel-ref obs|calc]
                        [--hypo hypo.csv] [--format NLLOC_OBS] [--tol 10]
                        [--dpi 150]

Example:
    python plot_diff.py dispersion.csv gc_inversion_bestfit_dispersion_disp.csv
    python plot_diff.py phases.obs gc_inversion_bestfit_earthquake_eq.obs
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# recognition of the type
# ---------------------------------------------------------------------

_CSV_SIGNATURES = (
    ("dispersion", {"sta1", "sta2", "freq", "ray_group", "love_group"}),
    ("teleseismic", {"sta1", "sta2", "lat_e", "lon_e", "dep_e", "phase", "dt"}),
    ("hv", {"sta", "freq", "hv"}),
    ("gravity", {"sta", "ref", "delta"}),
)

_TITLES = {"dispersion": "Dispersion (group times)", "hv": "H/V",
           "teleseismic": "Teleseisms (dt)", "gravity": "Gravimetry (delta)",
           "earthquake": "Earthquakes (arrival times)"}
_UNITS = {"dispersion": "s", "hv": "", "teleseismic": "s", "gravity": "µGal",
          "earthquake": "s"}


def detect_type(path):
    """'dispersion' | 'hv' | 'teleseismic' | 'gravity' | 'earthquake'."""
    try:
        header = pd.read_csv(path, nrows=0).columns
        cols = {str(c).strip() for c in header}
    except Exception:
        cols = set()
    for kind, need in _CSV_SIGNATURES:
        if need <= cols:
            return kind
    # not a recognized CSV: phase file?
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from phase_io import read_phase_file
        read_phase_file(path)
        return "earthquake"
    except Exception as exc:
        raise SystemExit(f"{path}: dataset type not recognized (neither CSV "
                         f"dispersion/hv/teleseismic/gravity, nor phase file: {exc})")


# ---------------------------------------------------------------------
# pairing observed / computed -> series (name, obs, calc)
# ---------------------------------------------------------------------

def _num(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _merge(obs, calc, keys, value_cols, rounding=None):
    """Pairs the rows by key. Returns (merged, n_only_obs, n_only_calc)."""
    obs, calc = obs.copy(), calc.copy()
    for k, nd in (rounding or {}).items():
        obs[k] = obs[k].round(nd)
        calc[k] = calc[k].round(nd)
    for k in keys:
        if obs[k].dtype == object:
            obs[k] = obs[k].astype(str).str.strip()
            calc[k] = calc[k].astype(str).str.strip()
    calc = calc.drop_duplicates(subset=keys)
    m = obs.merge(calc[keys + value_cols], on=keys, how="inner", suffixes=("_obs", "_calc"))
    return m, len(obs) - len(m), len(calc) - len(m)


def pair_csv(kind, p_obs, p_calc):
    o, c = pd.read_csv(p_obs), pd.read_csv(p_calc)
    series = []
    if kind == "dispersion":
        cols = ["freq", "ray_group", "love_group"]
        o, c = _num(o, cols), _num(c, cols)
        m, no, nc = _merge(o[["sta1", "sta2"] + cols], c[["sta1", "sta2"] + cols],
                           ["sta1", "sta2", "freq"], ["ray_group", "love_group"],
                           rounding={"freq": 6})
        for wave, col in (("Rayleigh", "ray_group"), ("Love", "love_group")):
            s = m[[col + "_obs", col + "_calc"]].dropna()
            if len(s):
                series.append((wave, s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()))
    elif kind == "hv":
        o, c = _num(o, ["freq", "hv"]), _num(c, ["freq", "hv"])
        m, no, nc = _merge(o[["sta", "freq", "hv"]], c[["sta", "freq", "hv"]],
                           ["sta", "freq"], ["hv"], rounding={"freq": 6})
        s = m[["hv_obs", "hv_calc"]].dropna()
        series.append(("H/V", s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()))
    elif kind == "gravity":
        o, c = _num(o, ["delta"]), _num(c, ["delta"])
        m, no, nc = _merge(o[["sta", "ref", "delta"]], c[["sta", "ref", "delta"]],
                           ["sta", "ref"], ["delta"])
        s = m[["delta_obs", "delta_calc"]].dropna()
        series.append(("delta g", s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()))
    elif kind == "teleseismic":
        num = ["lat_e", "lon_e", "dep_e", "dt"]
        o, c = _num(o, num), _num(c, num)
        keys = ["sta1", "sta2", "lat_e", "lon_e", "dep_e", "phase"]
        m, no, nc = _merge(o[keys + ["dt"]], c[keys + ["dt"]], keys, ["dt"],
                           rounding={"lat_e": 4, "lon_e": 4, "dep_e": 2})
        for ph in sorted(m["phase"].astype(str).unique()):
            s = m[m["phase"].astype(str) == ph][["dt_obs", "dt_calc"]].dropna()
            series.append((f"phase {ph}", s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()))
    return series, no, nc


def _picks(path, fmt):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from phase_io import read_phase_file
    rows = []
    for ev in read_phase_file(path, format=fmt):
        for pk in ev.picks:
            ph = str(pk.phase_hint or "").strip()
            rows.append((pk.waveform_id.station_code, ph[:1].upper(), float(pk.time.timestamp)))
    return pd.DataFrame(rows, columns=["sta", "phase", "t"])


def _find_hypo(p_calc):
    m = re.match(r"(.*)_earthquake_(.+)\.obs$", p_calc)
    if not m:
        return None
    for cand in (m.group(1) + "_hypo.csv", f"{m.group(1)}_hypo_{m.group(2)}.csv"):
        if os.path.exists(cand):
            return cand
    return None


def pair_earthquakes(p_obs, p_calc, fmt, tol, hypo_path):
    """Dict phase -> (obs_t, calc_t, travel_time_calc|None) for the P and S phases."""
    o, c = _picks(p_obs, fmt), _picks(p_calc, fmt)
    origins = None
    hypo_path = hypo_path or _find_hypo(p_calc)
    if hypo_path and os.path.exists(hypo_path):
        h = pd.read_csv(hypo_path)
        origins = np.sort(np.array([pd.Timestamp(t).tz_localize(None).timestamp()
                                    if pd.Timestamp(t).tzinfo is None
                                    else pd.Timestamp(t).timestamp() for t in h["origin_time"]]))
    out = {}
    n_obs_unmatched = 0
    for ph in ("P", "S"):
        ob_t, ca_t, tt = [], [], []
        for sta, og in o[o.phase == ph].groupby("sta"):
            cg = np.sort(c[(c.phase == ph) & (c.sta == sta)]["t"].to_numpy())
            if cg.size == 0:
                n_obs_unmatched += len(og)
                continue
            for t in og["t"].to_numpy():
                i = np.searchsorted(cg, t)
                cand = [j for j in (i - 1, i) if 0 <= j < cg.size]
                j = min(cand, key=lambda k: abs(cg[k] - t))
                if abs(cg[j] - t) > tol:
                    n_obs_unmatched += 1
                    continue
                ob_t.append(t)
                ca_t.append(cg[j])
                if origins is not None:
                    k = np.searchsorted(origins, cg[j] + 1e-3) - 1   # last origin <= arrival
                    tt.append(cg[j] - origins[k] if k >= 0 else np.nan)
        out[ph] = (np.array(ob_t), np.array(ca_t),
                   np.array(tt) if origins is not None else None)
    return out, n_obs_unmatched, hypo_path if origins is not None else None


# ---------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------

_COLORS = ["#2a6fbb", "#d9822b", "#3a9d5d", "#8e5bb5", "#c4453d"]


def _hist(ax, series, bins, clip, xlabel, title):
    """series: list of (name, values). Overlaid histograms, robust
    range (central percentile `clip`)."""
    allv = np.concatenate([v[np.isfinite(v)] for _, v in series]) if series else np.array([])
    if allv.size == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=10)
        return
    if clip < 100:
        lo, hi = np.percentile(allv, [(100 - clip) / 2, 100 - (100 - clip) / 2])
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = allv.min(), allv.max()
        if hi == lo:
            lo, hi = lo - 1, hi + 1
    edges = np.linspace(lo, hi, bins + 1)
    for k, (name, v) in enumerate(series):
        v = v[np.isfinite(v)]
        out = int(np.sum((v < lo) | (v > hi)))
        lab = (f"{name}  N={v.size}  μ={v.mean():.3g}  σ={v.std():.3g}  "
               f"rms={np.sqrt(np.mean(v ** 2)):.3g}" if v.size else f"{name}  N=0")
        if out:
            lab += f"  ({out} off scale)"
        col = _COLORS[k % len(_COLORS)]
        ax.hist(v, bins=edges, color=col, alpha=0.35, label=lab)
        ax.hist(v, bins=edges, color=col, histtype="step", linewidth=1.4)
    ax.axvline(0.0, color="0.25", lw=0.9, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    # space above the histograms for the legend (one row per series)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * (1.12 + 0.11 * len(series)))
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)


def _rel(obs, calc, ref):
    den = np.abs(obs if ref == "obs" else calc)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100.0 * (obs - calc) / den
    r[~np.isfinite(r)] = np.nan
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("observed", help="file of the observed data")
    ap.add_argument("computed", help="file of the computed data (same format)")
    ap.add_argument("--output", default=None, help="output PNG (default: <computed>_diff.png)")
    ap.add_argument("--show", action="store_true", help="show the interactive window")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--clip", type=float, default=98.0,
                    help="central percentile shown (100 = all); the other values "
                         "are counted as 'off scale' (default 98)")
    ap.add_argument("--rel-ref", choices=["obs", "calc"], default="obs",
                    help="denominator of the percentage difference (default: observed)")
    ap.add_argument("--hypo", default=None, help="earthquakes: CSV of the located hypocentres "
                    "(for the travel time of the percentage difference)")
    ap.add_argument("--format", default=None, help="earthquakes: format of the phase file "
                    "(default: auto-detected)")
    ap.add_argument("--tol", type=float, default=10.0,
                    help="earthquakes: maximum difference (s) between paired arrival times")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kind = detect_type(args.observed)
    kind_c = detect_type(args.computed)
    if kind != kind_c:
        raise SystemExit(f"the two files are of different type: {args.observed} = {kind}, "
                         f"{args.computed} = {kind_c}")
    unit = _UNITS[kind]
    u = f" [{unit}]" if unit else ""

    rows = []   # (row title, absolute series, relative series)
    notes = []
    if kind == "earthquake":
        pairs, n_un, hypo = pair_earthquakes(args.observed, args.computed, args.format,
                                              args.tol, args.hypo)
        for ph in ("P", "S"):
            ob, ca, tt = pairs[ph]
            d = ob - ca
            if tt is not None:
                ref = tt if args.rel_ref == "calc" else tt + d   # computed / observed travel time
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = 100.0 * d / np.abs(ref)
                rel[~np.isfinite(rel)] = np.nan
                rel_series = [(f"phase {ph}", rel)]
            else:
                rel_series = None
            rows.append((f"phases {ph}", [(f"phase {ph}", d)], rel_series))
        if n_un:
            notes.append(f"{n_un} observed phases without a computed counterpart")
        if hypo is None:
            notes.append("percentage difference not available: the CSV of the "
                         "hypocentres is missing (use --hypo)")
    else:
        series, n_o, n_c = pair_csv(kind, args.observed, args.computed)
        rel = [(n, _rel(o_, c_, args.rel_ref)) for n, o_, c_ in series]
        rows.append((None, [(n, o_ - c_) for n, o_, c_ in series], rel))
        if n_o or n_c:
            notes.append(f"unpaired rows: {n_o} only in the observed, {n_c} only in the computed")

    nrow = len(rows)
    fig, axes = plt.subplots(nrow, 2, figsize=(11, 3.9 * nrow), squeeze=False)
    rel_lab = "obs" if args.rel_ref == "obs" else "calc"
    for r, (rtitle, absr, relr) in enumerate(rows):
        pre = f"{rtitle}: " if rtitle else ""
        _hist(axes[r, 0], absr, args.bins, args.clip,
              f"observed − computed{u}", pre + "absolute difference")
        if relr is None:
            axes[r, 1].axis("off")
            axes[r, 1].text(0.5, 0.5, "percentage difference\nnot available\n(--hypo missing)",
                            ha="center", va="center", transform=axes[r, 1].transAxes, color="0.4")
        else:
            _hist(axes[r, 1], relr, args.bins, args.clip,
                  f"100 · (obs − calc) / |{rel_lab}|  [%]", pre + "relative percentage difference")
    fig.suptitle(f"{_TITLES[kind]}: {os.path.basename(args.observed)} vs "
                 f"{os.path.basename(args.computed)}", fontsize=11)
    if notes:
        fig.text(0.01, 0.005, "; ".join(notes), fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))

    out = args.output or os.path.splitext(args.computed)[0] + "_diff.png"
    fig.savefig(out, dpi=args.dpi)
    print(f"type: {kind}; figure saved in {out}")
    for n in notes:
        print("note:", n)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
