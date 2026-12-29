#!/usr/bin/env python3
"""Evolution of the model search (`model_search.py`) in 3 panels:
misfit (reduced chi2 or log_probability), number of parameters k and
information criterion (BIC/AIC/AICc), for all the models EVALUATED in
the file `{output_prefix}_mcmodels.h5`, in order of evaluation.

Red circles (in all panels) = every model whose criterion is
strictly better (lower) than that of all the previous ones. The models
rejected by the acceptance rule are shown as grey crosses, the
accepted ones as blue dots; the blue line joins the chain of accepted
models.

Usage:
    python plot_inversion.py chain_mcmodels.h5 [--misfit chi2|logprob]
                             [--output fig.png] [--show] [--dpi 150]
                             [--clip 95] [--scale-misfit log|linear|symlog]
                             [--scale-crit linear|log|symlog]
                             [--ylim-misfit MIN MAX] [--ylim-crit MIN MAX]

Outliers that flatten the plots:
  --clip P            limits the y axis to the P-th percentile (e.g. 95) of
                      the finite values; the off-scale points (including
                      inf/nan) remain visible as orange triangles fixed on
                      the upper edge (the new minima, in red, are by
                      construction always inside the scale);
  --scale-misfit /    axis scale (log for chi2 by default; symlog is
  --scale-crit        useful for the BIC, which can be negative);
  --ylim-misfit /     manual limits of the y axis of panels 1 and 3.
  --ylim-crit
"""
import argparse
import re

import h5py
import numpy as np


def read_chain(path):
    """Dict of arrays sorted by model index."""
    rows = []
    with h5py.File(path, "r") as f:
        for name in f:
            m = re.fullmatch(r"model_(\d+)", name)
            if not m:
                continue
            a = f[name].attrs
            rows.append((int(m.group(1)), float(a.get("log_prob", np.nan)),
                         float(a.get("chi2_rid", np.nan)), float(a.get("k", np.nan)),
                         float(a.get("criterion", np.nan)),
                         float(a.get("accepted", 1)),
                         str(a.get("criterion_name", "bic"))))
    if not rows:
        raise SystemExit(f"{path!r}: no group 'model_XXXXXXXXX' found")
    rows.sort(key=lambda r: r[0])
    return dict(idx=np.array([r[0] for r in rows]), logp=np.array([r[1] for r in rows]),
                chi2=np.array([r[2] for r in rows]), k=np.array([r[3] for r in rows]),
                crit=np.array([r[4] for r in rows]),
                accepted=np.array([r[5] for r in rows]) > 0,
                name=rows[0][6])


def improvement_mask(crit):
    """True where the criterion is strictly lower than all the previous ones."""
    mask, best = np.zeros(crit.size, bool), np.inf
    for i, v in enumerate(crit):
        if np.isfinite(v) and v < best:
            best, mask[i] = v, True
    return mask


def clip_axis(ax, x, y, pct):
    """Limits the y axis to the `pct`-th percentile of the finite values and draws
    as triangles on the upper edge the off-scale points (including inf/nan)."""
    fin = np.isfinite(y)
    if not fin.any():
        return 0
    logscale = ax.get_yscale() == "log"
    yy = y[fin]
    if logscale:
        yy = yy[yy > 0]
        if yy.size == 0:
            return 0
        lo, hi = np.log10(yy.min()), np.log10(np.percentile(yy, pct))
        pad = 0.08 * max(hi - lo, 1e-9)
        top, bot = 10 ** (hi + pad), 10 ** (lo - pad)
    else:
        lo, hi = yy.min(), np.percentile(yy, pct)
        pad = 0.08 * max(hi - lo, 1e-12)
        top, bot = hi + pad, lo - pad
    ax.set_ylim(bot, top)
    out = ~np.isfinite(y) | (y > top)
    if out.any():
        ax.plot(x[out], np.full(out.sum(), top), "^", color="tab:orange", ms=7, ls="none",
                clip_on=False, zorder=4, label=f"off scale ({out.sum()})")
    return int(out.sum())


def main():
    ap = argparse.ArgumentParser(description="misfit, number of parameters and criterion vs evaluated model")
    ap.add_argument("h5")
    ap.add_argument("--misfit", choices=("chi2", "logprob"), default="chi2",
                    help="quantity of the first panel (default reduced chi2)")
    ap.add_argument("--output", help="output PNG (default: <h5>_inversion.png)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--clip", type=float, default=None, metavar="PCT",
                    help="limits the y axis of the misfit and criterion panels to the PCT-th percentile "
                         "(e.g. 95); off-scale points are shown as triangles on the edge")
    ap.add_argument("--scale-misfit", choices=("log", "linear", "symlog"), default=None,
                    help="scale of panel 1 (default: log for chi2, linear for logprob)")
    ap.add_argument("--scale-crit", choices=("linear", "log", "symlog"), default="linear",
                    help="scale of the criterion panel (default linear; symlog if BIC<0 with outliers)")
    ap.add_argument("--ylim-misfit", type=float, nargs=2, metavar=("MIN", "MAX"))
    ap.add_argument("--ylim-crit", type=float, nargs=2, metavar=("MIN", "MAX"))
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    d = read_chain(args.h5)
    x = d["idx"] - 1
    best = improvement_mask(d["crit"])
    crit_label = d["name"].upper()
    if args.misfit == "chi2" and np.isfinite(d["chi2"]).any():
        y1, l1 = d["chi2"], "reduced chi2"
    else:
        y1, l1 = d["logp"], "log_probability"
    panels = [(y1, l1), (d["k"], "no. of parameters k"), (d["crit"], crit_label)]

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 9))
    acc = d["accepted"]
    for ax, (y, label) in zip(axes, panels):
        ax.plot(x[acc], y[acc], "-", color="tab:blue", lw=1.0, zorder=1)
        ax.plot(x[acc], y[acc], ".", color="tab:blue", ms=5, zorder=2, label="accepted")
        if (~acc).any():
            ax.plot(x[~acc], y[~acc], "x", color="gray", ms=5, ls="none", zorder=2,
                    label="rejected")
        ax.plot(x[best], y[best], "o", color="red", ms=7, ls="none", zorder=3,
                label=f"new minimum {crit_label} ({best.sum()})")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    # axis scales
    sc1 = args.scale_misfit or ("log" if (args.misfit == "chi2" and np.all(y1[np.isfinite(y1)] > 0))
                                else "linear")
    if sc1 == "log" and not np.all(y1[np.isfinite(y1)] > 0):
        sc1 = "symlog"
    axes[0].set_yscale(sc1)
    sc3 = args.scale_crit
    if sc3 == "log" and not np.all(d["crit"][np.isfinite(d["crit"])] > 0):
        sc3 = "symlog"
    axes[2].set_yscale(sc3)
    # limits: manual or by percentile
    for ax, y, lim in ((axes[0], y1, args.ylim_misfit), (axes[2], d["crit"], args.ylim_crit)):
        if lim is not None:
            ax.set_ylim(*lim)
        elif args.clip:
            n = clip_axis(ax, x, y, args.clip)
            if n:
                print(f"{n} off-scale points in the panel '{ax.get_ylabel()}' (orange triangles)")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].set_xlabel("evaluated model (0 = optimized initial)")
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    if best.any():
        ib = int(np.nonzero(best)[0][-1])
        axes[0].set_title(f"{len(x)} evaluated models; minimum {crit_label} = "
                          f"{d['crit'][ib]:.6g} (k={d['k'][ib]:.0f}, model {x[ib]})")
    fig.tight_layout()
    out = args.output or re.sub(r"\.h5$", "", args.h5) + "_inversion.png"
    fig.savefig(out, dpi=args.dpi)
    print(f"{len(x)} models, {best.sum()} new minima of {crit_label}. Plot: {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
