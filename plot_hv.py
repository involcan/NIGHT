#!/usr/bin/env python3
"""Plot of the H/V curves (Rayleigh ellipticity) from a data file
`sta,freq,hv,hv_unc` (the one written by `forward_run.py` for a dataset
`type = "hv"`, or an observed dataset for the inversion).

One curve per station (connected points, error bars = hv_unc), with
frequency on a logarithmic scale. With several files (e.g. observed and
computed data) the files are distinguished by line style and by the
legend; the stations by the same colour in all files.

Usage:
    python plot_hv.py hv.csv [other.csv ...] [--stations STA1 STA2 ...]
                      [--output hv.png] [--show] [--dpi 150]
                      [--yscale linear|log] [--no-errorbars]
                      [--panels]      # one panel per station instead of a single one
"""
import argparse
import os

import numpy as np
import pandas as pd


def read_hv(path):
    df = pd.read_csv(path)
    missing = {"sta", "freq", "hv"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)} "
                         f"(expected sta,freq,hv,hv_unc)")
    if "hv_unc" not in df.columns:
        df["hv_unc"] = np.nan
    df["sta"] = df["sta"].astype(str).str.strip()
    for c in ("freq", "hv", "hv_unc"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["freq", "hv"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="CSV sta,freq,hv,hv_unc")
    ap.add_argument("--stations", nargs="+", default=None, help="only these stations")
    ap.add_argument("--output", default=None, help="output PNG (default: <first file>.png)")
    ap.add_argument("--show", action="store_true", help="show the interactive window")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--yscale", choices=["linear", "log"], default="linear")
    ap.add_argument("--no-errorbars", action="store_true")
    ap.add_argument("--panels", action="store_true", help="one panel per station")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(os.path.basename(p), read_hv(p)) for p in args.files]
    stations = sorted({s for _, d in data for s in d["sta"]})
    if args.stations:
        unknown = set(args.stations) - set(stations)
        if unknown:
            raise SystemExit(f"stations not present in the data: {sorted(unknown)}")
        stations = [s for s in stations if s in args.stations]
    cmap = plt.get_cmap("tab10" if len(stations) <= 10 else "tab20")
    color = {s: cmap(i % cmap.N) for i, s in enumerate(stations)}
    styles = ["-", "--", ":", "-."]
    markers = ["o", "s", "^", "D"]

    if args.panels:
        ncol = min(4, len(stations))
        nrow = int(np.ceil(len(stations) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.8 * nrow),
                                 sharex=True, sharey=True, squeeze=False)
        ax_of = {s: axes[i // ncol][i % ncol] for i, s in enumerate(stations)}
        for j in range(len(stations), nrow * ncol):
            axes[j // ncol][j % ncol].set_visible(False)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax_of = {s: ax for s in stations}

    for k, (label, df) in enumerate(data):
        for s in stations:
            d = df[df["sta"] == s].sort_values("freq")
            if d.empty:
                continue
            ax = ax_of[s]
            kw = dict(color=color[s], ls=styles[k % 4], marker=markers[k % 4],
                      ms=4, lw=1.2, label=s if k == 0 else None)
            if args.no_errorbars or not np.isfinite(d["hv_unc"]).any():
                ax.plot(d["freq"], d["hv"], **kw)
            else:
                ax.errorbar(d["freq"], d["hv"], yerr=d["hv_unc"].fillna(0.0),
                            capsize=2, elinewidth=0.8, **kw)

    axs = sorted(set(ax_of.values()), key=id) if not args.panels else \
        [ax_of[s] for s in stations]
    for ax in axs:
        ax.set_xscale("log")
        ax.set_yscale(args.yscale)
        ax.grid(True, which="both", alpha=0.3)
    if args.panels:
        for s in stations:
            ax_of[s].set_title(s, fontsize=9)
        for r in range(axes.shape[0]):
            axes[r][0].set_ylabel("H/V")
        for c in range(axes.shape[1]):
            axes[-1][c].set_xlabel("Frequency (Hz)")
    else:
        ax = ax_of[stations[0]]
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("H/V")
        ax.set_title("H/V curves (Rayleigh ellipticity)")
        h1, _ = ax.get_legend_handles_labels()
        leg1 = ax.legend(fontsize=8, title="station", loc="upper left",
                         bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
        if len(data) > 1:
            from matplotlib.lines import Line2D
            ax.add_artist(leg1)
            ax.legend(handles=[Line2D([], [], color="k", ls=styles[k % 4], marker=markers[k % 4],
                                       ms=4, label=lab) for k, (lab, _) in enumerate(data)],
                      fontsize=8, title="file", loc="lower left",
                      bbox_to_anchor=(1.01, 0.0), borderaxespad=0)
    fig.tight_layout()

    out = args.output or os.path.splitext(args.files[0])[0] + ".png"
    fig.savefig(out, dpi=args.dpi)
    print(f"Figure saved in {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
