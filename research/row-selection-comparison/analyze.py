#!/usr/bin/env python
"""Figures and numbers of `design.md` from the runs of `run_event.py`.

Per event: the four rules' posterior samples and cogwheel's, the quantile shifts s and the
largest shift S of luminosity distance and best-fit log-likelihood (definitions in
`design.md`, "Glossary"). Writes `artifacts/research/row-selection-comparison/results.json`
and the figures `figs/fig<n>_*.png` next to this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/research/row-selection-comparison"
P3 = Path(
    "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4b-pe-paper/dev/"
    "priority_sampling/p3_compromised/results.json"
)
EVENTS = ("GW230609_010824", "GW240411_074140", "GW240613_011503", "GW240925_000956")
ARMS = {
    "a": "(a) top 10^7 rows",
    "b": "(b) phase marginalization, top 10^7 pairs",
    "c": "(c) priority sampling of rows",
    "d": "(d) phase marginalization and priority sampling",
}
QUANTILES = (0.05, 0.5, 0.95)
PARAMS = {"d_L": "luminosity distance [Mpc]", "b": "best-fit log-likelihood"}
COLORS = {"a": "#2a78c4", "b": "#7a4fc4", "c": "#1f9e74", "d": "#d4542a", "cog": "#555555"}


# ── Samples ──


def b_of(s: pd.DataFrame) -> np.ndarray:
    """Best-fit log-likelihood: dot-PE's column, or from cogwheel's lnl and h_h
    (dot-PE branch `research`, research/row-limit/test_mass_below_floor.py)."""
    if "bestfit_lnlike" in s:
        return s["bestfit_lnlike"].to_numpy(float)
    lnl, hh = s["lnl"].to_numpy(float), s["h_h"].to_numpy(float)
    dh = lnl + hh / 2
    return np.where(dh > 0, dh**2 / (2 * hh), 0.0)


def load(path: Path) -> dict:
    s = pd.read_feather(path)
    w = s["weights"].to_numpy(float) if "weights" in s else np.ones(len(s))
    return {"d_L": s["d_luminosity"].to_numpy(float), "b": b_of(s), "w": w / w.sum()}


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(np.asarray(q) * c[-1], c, x[o])


def shifts(x: dict, ref: dict) -> dict:
    """s per parameter and quantile, and S."""
    out = {}
    for p in PARAMS:
        qr = wquantile(ref[p], ref["w"], QUANTILES)
        qx = wquantile(x[p], x["w"], QUANTILES)
        out[p] = list((qx - qr) / (qr[-1] - qr[0]))
    out["S"] = float(max(abs(v) for p in PARAMS for v in out[p]))
    return out


# ── Figures ──


def corner_event(event: str, data: dict, res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 8, figsize=(22, 5.6),
                             gridspec_kw={"height_ratios": [1, 2.2]})  # fmt: skip
    cog = data["cog"]
    lim = {p: wquantile(np.r_[cog[p], *(data[a][p] for a in ARMS)],
                        np.r_[cog["w"], *(data[a]["w"] for a in ARMS)] / (1 + len(ARMS)),
                        [0.002, 0.998]) for p in PARAMS}  # fmt: skip
    for k, arm in enumerate(ARMS):
        top_d, top_b = axes[0, 2 * k], axes[0, 2 * k + 1]
        main, side = axes[1, 2 * k], axes[1, 2 * k + 1]
        for src, col, lab in ((cog, COLORS["cog"], "cogwheel"),
                              (data[arm], COLORS[arm], ARMS[arm])):  # fmt: skip
            bins_d = np.linspace(*lim["d_L"], 40)
            bins_b = np.linspace(*lim["b"], 40)
            top_d.hist(src["d_L"], bins_d, weights=src["w"], histtype="step", color=col,
                       density=True, lw=1.6)  # fmt: skip
            side.hist(src["b"], bins_b, weights=src["w"], histtype="step", color=col,
                      density=True, lw=1.6, orientation="horizontal")  # fmt: skip
            h, xe, ye = np.histogram2d(src["d_L"], src["b"], [bins_d, bins_b],
                                       weights=src["w"])  # fmt: skip
            hs = np.sort(h.ravel())[::-1]
            cs = np.cumsum(hs) / hs.sum()
            levels = sorted({hs[np.searchsorted(cs, q)] for q in (0.5, 0.9)})
            if len(levels) == 2 and levels[0] < levels[1]:
                main.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h.T,
                             levels=levels, colors=col, linewidths=1.4)  # fmt: skip
            main.plot([], [], color=col, lw=1.6, label=lab)
        main.set_xlim(*lim["d_L"])
        main.set_ylim(*lim["b"])
        side.set_ylim(*lim["b"])
        top_d.set_xlim(*lim["d_L"])
        main.set_xlabel(PARAMS["d_L"])
        if k == 0:
            main.set_ylabel(PARAMS["b"])
        main.legend(loc="lower left", fontsize=8, frameon=False)
        top_d.set_title(f"{ARMS[arm]}\nS = {res[arm]['S']:.2f}", fontsize=9)
        for ax in (top_d, side):
            ax.set_yticks([]) if ax is top_d else ax.set_xticks([])
        top_b.axis("off")
    fig.suptitle(f"{event}: 50 % and 90 % regions and marginals, each rule against cogwheel",
                 fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def s_figure(results: dict, B: float, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, arm in enumerate(ARMS):
        for j, ev in enumerate(results):
            ax.plot(j + (k - 1.5) * 0.15, results[ev][arm]["S"], "o", color=COLORS[arm],
                    ms=8, label=ARMS[arm] if j == 0 else None)  # fmt: skip
    ax.axhline(B, color="#888888", ls="--", lw=1.2, label=f"reference band B = {B:.3f}")
    ax.set_xticks(range(len(results)), list(results), fontsize=8)
    ax.set_ylabel("largest quantile shift S against cogwheel")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", nargs="*", default=list(EVENTS))
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    p3 = json.loads(P3.read_text())
    B = float(p3["B"])
    figs = HERE / "figs"
    figs.mkdir(exist_ok=True)
    results, checks = {}, {}
    for n, ev in enumerate(a.events):
        cog_dir = Path(p3["events"][ev]["cogwheel_run"])
        data = {"cog": load(cog_dir / "samples.feather")}
        man = json.loads((OUT / ev / "manifest.json").read_text())
        par0 = {}
        for arm in ARMS:
            rd = OUT / ev / arm
            data[arm] = load(rd / "samples.feather")
            from cogwheel.utils import read_json

            par0[arm] = read_json(rd / "Posterior.json").likelihood.par_dic_0
        checks[ev] = {
            "same_reference_waveform": all(par0[x] == par0["a"] for x in ARMS),
            "commits": sorted({man["arms"][x]["commit"] for x in ARMS}),
            "gpu": sorted({man["arms"][x]["gpu"] for x in ARMS}),
        }
        results[ev] = {arm: shifts(data[arm], data["cog"]) | {
            "summary": {k: man["arms"][arm]["summary"][k]
                        for k in ("ln_evidence", "n_effective", "n_effective_i",
                                  "n_effective_e")},
            "wall_s": man["arms"][arm]["wall_s"]} for arm in ARMS}  # fmt: skip
        corner_event(ev, data, results[ev], figs / f"fig{n + 1}_{ev}.png")
    s_figure(results, B, figs / f"fig{len(a.events) + 1}_S.png")
    (OUT / "results.json").write_text(
        json.dumps({"B": B, "results": results, "checks": checks}, indent=1)
    )
    for ev, r in results.items():
        print(ev, checks[ev], {arm: round(r[arm]["S"], 3) for arm in ARMS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
