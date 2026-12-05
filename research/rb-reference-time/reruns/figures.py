#!/usr/bin/env python
"""Figures of the rerun report (design.md, "Figure chain").

Usage: python figures.py FIGDIR

1. GW240531_040326: histograms of `bestfit_lnlike`, production and rerun, with 45.58 (the
   exact best fit of production's best sample) and cogwheel's largest `lnl` marked.
2. GW240531_040326: one-dimensional marginals of production, rerun and cogwheel.
3. GW240507_041632: one-dimensional marginals of production and rerun.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / "artifacts/research/rb-reference-time/reruns"
O4B = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4b-pe-paper/artifacts/pe")
RUNS = {
    "GW240531_040326": {
        "production (before the fix)": O4B / "dotpe/GW240531_040326/run_2",
        "rerun (after the fix)": ART / "GW240531_040326",
        "cogwheel": O4B / "cogwheel/GW240531_040326/CartesianIntrinsicIASPrior/"
        "GW240531_040326/run_1",
    },
    "GW240507_041632": {
        "production (before the fix)": O4B / "dotpe/GW240507_041632/run_6",
        "rerun (after the fix)": ART / "GW240507_041632",
    },
}
COLORS = ["#3d6fc8", "#c8553d", "0.3"]
PARAMS = {
    "mchirp": "detector-frame chirp mass [Msun]",
    "lnq": "ln mass ratio",
    "chieff": "effective spin",
    "d_luminosity": "luminosity distance [Mpc]",
    "costheta_jn": "cos(inclination)",
}


def marginals(event: str, path: Path) -> None:
    runs = {k: pd.read_feather(v / "samples.feather") for k, v in RUNS[event].items()}
    fig, axes = plt.subplots(1, len(PARAMS), figsize=(16, 3.2))
    for ax, (col, label) in zip(axes, PARAMS.items()):
        vals = [s[col].to_numpy(float) for s in runs.values() if col in s]
        lo, hi = np.percentile(np.concatenate(vals), [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for (name, s), c in zip(runs.items(), COLORS):
            if col in s:
                ax.hist(s[col], bins=bins, density=True, histtype="step", lw=1.5, color=c,
                        label=name)  # fmt: skip
        ax.set_xlabel(label)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("probability density")
    fig.suptitle(f"{event}: posterior marginals, production (before the fix) and rerun (after "
                 "the fix)", fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    figdir = Path(sys.argv[1])
    figdir.mkdir(parents=True, exist_ok=True)
    ev = "GW240531_040326"
    prod = pd.read_feather(RUNS[ev]["production (before the fix)"] / "samples.feather")
    rerun = pd.read_feather(RUNS[ev]["rerun (after the fix)"] / "samples.feather")
    cog = pd.read_feather(RUNS[ev]["cogwheel"] / "samples.feather")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(25, 50, 60)
    ax.hist(prod["bestfit_lnlike"], bins=bins, histtype="step", lw=1.5, color=COLORS[0],
            label="production (before the fix)")  # fmt: skip
    ax.hist(rerun["bestfit_lnlike"], bins=bins, histtype="step", lw=1.5, color=COLORS[1],
            label="rerun (after the fix)")  # fmt: skip
    ax.axvline(45.58, color="0.4", ls="--", lw=1,
               label="exact best fit of production's best sample (45.58)")  # fmt: skip
    ax.axvline(cog["lnl"].max(), color="0.2", ls=":", lw=1.2,
               label=f"cogwheel largest log-likelihood ({cog['lnl'].max():.2f})")  # fmt: skip
    ax.set_xlabel("log-likelihood maximized over distance (bestfit_lnlike) [nat]")
    ax.set_ylabel("posterior samples")
    ax.set_title(f"{ev}: best fit per posterior sample, before and after the fix", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "e4_fig1_bestfit.png", dpi=130)
    plt.close(fig)
    marginals(ev, figdir / "e4_fig2_marginals_GW240531.png")
    marginals("GW240507_041632", figdir / "e4_fig3_marginals_GW240507.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
