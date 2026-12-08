#!/usr/bin/env python
"""Posteriors of luminosity distance and best-fit log-likelihood for one event: one corner
plot with the four rules and cogwheel overlaid (2D 50 % and 90 % regions, and the two
marginals). Rules (a), (b), (c) from `run_event.py`; rule (d) from the event's P3 run.
Writes `figs/posteriors_<event>.png` next to this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import COLORS, OUT  # noqa: E402
from common import cogwheel_set, dotpe_set, wquantile  # noqa: E402

PAR = ("d_L", "b")
NAMES = {
    "a": r"$\log\mathcal{L}$ selection",
    "b": "$\\log\\mathcal{L}$ selection\n+ phase marginalization",
    "c": "Priority sampling",
    "d": "Priority sampling\n+ phase marginalization",
    "cog": "cogwheel",
}
AXIS = {"d_L": r"luminosity distance $d_L$ [Mpc]", "b": r"best-fit $\log\mathcal{L}$"}


# ── Plot ──


def regions(ax, x, y, w, bins, color) -> None:
    """50 % (dashed) and 90 % (solid) highest-density regions of a weighted 2D histogram."""
    h, xe, ye = np.histogram2d(x, y, bins, weights=w)
    hs = np.sort(h.ravel())[::-1]
    cs = np.cumsum(hs) / hs.sum()
    lev90, lev50 = (float(hs[np.searchsorted(cs, q)]) for q in (0.9, 0.5))
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    ax.contour(xc, yc, h.T, levels=[lev90, lev50], colors=color,
               linewidths=1.4, linestyles=["solid", "dashed"])  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event", default="GW230609_010824")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = {r["event"]: r for r in json.loads((HERE / "events.json").read_text())["candidates"]}
    row = sel[a.event]
    sets = {"cog": cogwheel_set(Path(row["cogwheel_run"]))}
    for arm in "abcd":
        rd = Path(row["priority_run"]) if arm == "d" else OUT / a.event / arm
        sets[arm] = dotpe_set(rd)

    allx = {p: np.concatenate([s.d[p] for s in sets.values()]) for p in PAR}
    allw = np.concatenate([s.w / s.w.sum() for s in sets.values()])
    lim = {p: wquantile(allx[p], allw, [0.002, 0.998]) for p in PAR}
    bins = {p: np.linspace(*lim[p], 40) for p in PAR}

    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(2, 2, figsize=(9, 9),
                           gridspec_kw={"width_ratios": [3, 1.4], "height_ratios": [1.4, 3],
                                        "wspace": 0.05, "hspace": 0.05})  # fmt: skip
    top, corner, main, side = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    for key in ("cog", "a", "b", "c", "d"):
        s, col = sets[key], "black" if key == "cog" else COLORS[key]
        lw = 2.2 if key == "cog" else 1.5
        top.hist(s.d["d_L"], bins["d_L"], weights=s.w, histtype="step", color=col,
                 density=True, lw=lw)  # fmt: skip
        side.hist(s.d["b"], bins["b"], weights=s.w, histtype="step", color=col,
                  density=True, lw=lw, orientation="horizontal")  # fmt: skip
        regions(main, s.d["d_L"], s.d["b"], s.w, [bins["d_L"], bins["b"]], col)
        corner.plot([], [], color=col, lw=2, label=NAMES[key])
    corner.plot([], [], color="k", lw=1.4, ls="solid", label="90 % region")
    corner.plot([], [], color="k", lw=1.4, ls="dashed", label="50 % region")
    corner.axis("off")
    corner.legend(loc="center", fontsize=10, frameon=False, handlelength=1.8,
                  borderaxespad=0)  # fmt: skip
    main.set_xlim(*lim["d_L"])
    main.set_ylim(*lim["b"])
    top.set_xlim(*lim["d_L"])
    side.set_ylim(*lim["b"])
    top.set_xticklabels([])
    top.set_yticks([])
    side.set_xticks([])
    side.set_yticklabels([])
    main.set_xlabel(AXIS["d_L"])
    main.set_ylabel(AXIS["b"])
    fig.suptitle(a.event, fontsize=14, y=0.92)
    out = HERE / "figs" / f"posteriors_{a.event}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
