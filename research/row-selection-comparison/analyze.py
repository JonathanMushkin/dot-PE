#!/usr/bin/env python
"""Figures and numbers of `design.md` from the runs of `run_event.py`.

Per event and rule: S over luminosity distance and best-fit log-likelihood against cogwheel,
with its bootstrap range (`common.S_with_range`), and the verdict against B' (`band.json`):
above, within or undetermined; judged events and the reading of the prediction. Writes
`artifacts/research/row-selection-comparison/results.json` and `figs/fig<n>_*.png` next to
this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from common import LEVELS, S_with_range, cogwheel_set, dotpe_set, wquantile  # noqa: E402

OUT = ROOT / "artifacts/research/row-selection-comparison"
EVENTS = ("GW230911_195324", "GW230707_124047", "GW230712_090405", "GW230814_061920")
ARMS = {
    "a": "(a) top 10^7 rows",
    "b": "(b) phase marginalization, top 10^7 pairs",
    "c": "(c) priority sampling of rows",
    "d": "(d) phase marginalization and priority sampling",
}
LABELS = {"d_L": "luminosity distance [Mpc]", "b": "best-fit log-likelihood"}
COLORS = {"a": "#2a78c4", "b": "#7a4fc4", "c": "#1f9e74", "d": "#d4542a", "cog": "#555555"}


def verdict(S: float, rng: list[float], band: float) -> str:
    """Above if S and the 16 % end exceed `band`, within if S and the 84 % end are at or
    below it, undetermined otherwise (`design.md`, "Glossary")."""
    if S > band and rng[0] > band:
        return "above"
    if S <= band and rng[1] <= band:
        return "within"
    return "undetermined"


# ── Figures ──


def corner_event(event: str, sets: dict, res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 8, figsize=(22, 5.8), gridspec_kw={"height_ratios": [1, 2.2]}
    )
    cog = sets["cog"]
    allx = {p: np.concatenate([s.d[p] for s in sets.values()]) for p in LABELS}
    allw = np.concatenate([s.w / s.w.sum() for s in sets.values()])
    lim = {p: wquantile(allx[p], allw, [0.002, 0.998]) for p in LABELS}
    bins = {p: np.linspace(*lim[p], 40) for p in LABELS}
    for k, arm in enumerate(ARMS):
        top, empty = axes[0, 2 * k], axes[0, 2 * k + 1]
        main, side = axes[1, 2 * k], axes[1, 2 * k + 1]
        r = res[arm]
        lab = (f"{ARMS[arm]}\nn_eff {r['summary']['n_effective']:.0f}, "
               f"ln Z {r['summary']['ln_evidence']:.2f}")  # fmt: skip
        for s, col, name in ((cog, COLORS["cog"], "cogwheel"), (sets[arm], COLORS[arm], lab)):
            top.hist(s.d["d_L"], bins["d_L"], weights=s.w, histtype="step", color=col,
                     density=True, lw=1.5)  # fmt: skip
            side.hist(s.d["b"], bins["b"], weights=s.w, histtype="step", color=col,
                      density=True, lw=1.5, orientation="horizontal")  # fmt: skip
            for q in wquantile(s.d["d_L"], s.w, LEVELS):
                top.axvline(q, color=col, lw=0.8, ls=":")
            for q in wquantile(s.d["b"], s.w, LEVELS):
                side.axhline(q, color=col, lw=0.8, ls=":")
            h, xe, ye = np.histogram2d(s.d["d_L"], s.d["b"], [bins["d_L"], bins["b"]],
                                       weights=s.w)  # fmt: skip
            hs = np.sort(h.ravel())[::-1]
            cs = np.cumsum(hs) / hs.sum()
            lev = sorted({float(hs[np.searchsorted(cs, q)]) for q in (0.5, 0.9)})
            if len(lev) == 2:
                main.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h.T,
                             levels=lev, colors=col, linewidths=1.3)  # fmt: skip
            main.plot([], [], color=col, lw=1.5, label=name)
        main.set_xlim(*lim["d_L"])
        main.set_ylim(*lim["b"])
        top.set_xlim(*lim["d_L"])
        side.set_ylim(*lim["b"])
        main.set_xlabel(LABELS["d_L"])
        if k == 0:
            main.set_ylabel(LABELS["b"])
        main.legend(loc="lower left", fontsize=7, frameon=False)
        top.set_title(f"S = {r['S']:.2f} ({r['S_boot_16_84'][0]:.2f}–"
                      f"{r['S_boot_16_84'][1]:.2f}), {r['verdict']}", fontsize=9)  # fmt: skip
        top.set_yticks([])
        side.set_xticks([])
        side.set_yticklabels([])
        empty.axis("off")
    fig.suptitle(f"{event}: 50 % and 90 % regions, marginals and 5/50/95 % quantiles (dotted), "
                 "each rule against cogwheel", fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def s_figure(results: dict, band: float, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, arm in enumerate(ARMS):
        for j, ev in enumerate(results):
            r = results[ev][arm]
            x = j + (k - 1.5) * 0.16
            ax.plot([x, x], r["S_boot_16_84"], color=COLORS[arm], lw=2)
            ax.plot(x, r["S"], "o", color=COLORS[arm], ms=7,
                    label=ARMS[arm] if j == 0 else None)  # fmt: skip
    ax.axhline(band, color="#888888", ls="--", lw=1.2, label=f"B' = {band:.3f}")
    ax.set_xticks(range(len(results)), list(results), fontsize=8)
    ax.set_ylabel("S against cogwheel (bootstrap 16–84 %)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", nargs="*", default=list(EVENTS))
    ap.add_argument(
        "--d-from-p3",
        action="store_true",
        help="take rule (d) from the event's existing P3 run (`priority_run` in "
        "events.json: same incoherent selection, extrinsic samples and seed as "
        "production, made before the reference-time fix) instead of a run of "
        "run_event.py",
    )
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    from cogwheel.utils import read_json

    band = json.loads((HERE / "band.json").read_text())["B_prime"]
    sel = {r["event"]: r for r in json.loads((HERE / "events.json").read_text())["candidates"]}
    figs = HERE / "figs"
    figs.mkdir(exist_ok=True)
    results, checks = {}, {}
    for n, ev in enumerate(a.events):
        man = json.loads((OUT / ev / "manifest.json").read_text())
        p3 = Path(sel[ev]["priority_run"])
        if a.d_from_p3:
            man["arms"]["d"] = {
                "summary": json.loads((p3 / "summary_results.json").read_text()),
                "wall_s": None,
                "commit": f"P3 run {p3}",
                "gpu": "none (CPU)",
            }
        sets = {"cog": cogwheel_set(Path(sel[ev]["cogwheel_run"]))}
        par0, res = {}, {}
        for k, arm in enumerate(ARMS):
            rd = p3 if a.d_from_p3 and arm == "d" else OUT / ev / arm
            sets[arm] = dotpe_set(rd)
            par0[arm] = read_json(rd / "Posterior.json").likelihood.par_dic_0
            t = S_with_range(sets[arm], sets["cog"], seed=10 * n + k)
            t["verdict"] = verdict(t["S"], t["S_boot_16_84"], band)
            t["summary"] = {key: man["arms"][arm]["summary"][key]
                            for key in ("ln_evidence", "n_effective", "n_effective_i",
                                        "n_effective_e")}  # fmt: skip
            t["wall_s"] = man["arms"][arm]["wall_s"]
            res[arm] = t
        results[ev] = res
        checks[ev] = {
            "same_reference_waveform": all(par0[x] == par0["a"] for x in ARMS),
            "commits": sorted({man["arms"][x]["commit"] for x in ARMS}),
            "gpu": sorted({man["arms"][x]["gpu"] for x in ARMS}),
            "judged": res["a"]["verdict"] == "above" and res["d"]["verdict"] == "within",
        }
        corner_event(ev, sets, res, figs / f"fig{n + 1}_{ev}.png")
    s_figure(results, band, figs / f"fig{len(a.events) + 1}_S.png")
    judged = [ev for ev in results if checks[ev]["judged"]]
    vb = [results[ev]["b"]["verdict"] for ev in judged]
    if len(judged) < 2:
        reading = "unanswered (fewer than two judged events)"
    elif any(v == "within" for v in vb):
        reading = "disproved"
    elif all(v == "above" for v in vb):
        reading = "holds"
    else:
        reading = "not decided"
    (OUT / "results.json").write_text(json.dumps(
        {"B_prime": band, "results": results, "checks": checks, "judged": judged,
         "prediction": reading}, indent=1))  # fmt: skip
    for ev in results:
        print(ev, checks[ev], {x: (round(results[ev][x]["S"], 3), results[ev][x]["verdict"])
                               for x in ARMS})  # fmt: skip
    print("judged", judged, "prediction", reading)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
