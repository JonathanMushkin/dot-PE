#!/usr/bin/env python
"""Figures and numbers of the E1 and E2 reports, from a directory of outputs.

Usage:
  python report_figures.py --e1 DIR --e2 DIR --tag problem|solution --figdir DIR

E1 (`rows_*.json`): figure 1, Δ against the row's offset (control set); figure 2, the same for the
handoff and sweep sets; figure 3, δ against the offset (all sets), with Spearman's rank
correlation over the handoff and sweep rows. E2 (`incoherent_*.json`): the same chain with Δ_inc
and δ_inc against |τ_ref,d|. Also printed: the checks named in the designs (the bestfit_offset rows
against `three_routes.json`, the template differences, the E2 replica and bank/fresh numbers).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

THREE_ROUTES = Path(
    "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4b-pe-paper/dev/"
    "bestfit_offset/three_routes.json"
)
COLORS = {"control": "#2a7f62", "handoff": "#c8553d", "sweep": "#3d6fc8"}
# legend text: each group of runs named by what defines it (`events.json` keys are internal)
LABELS = {
    "control": "10 control runs, reference within 3.3 ms of tcoarse",
    "handoff": "6 runs of the bestfit_offset study",
    "sweep": "6 runs spanning 12-87 ms",
}
STATE = {
    "problem": "before the fix (dot-PE 2032732)",
    "solution": "after the fix (dot-PE 3950b09)",
}
X_ROW = "largest |arrival time − tcoarse| over detectors [ms]"
X_REF = "|reference arrival time in the detector − tcoarse| [ms]"


# ── Loading ──


def load_e1(d: Path) -> list[dict]:
    """One dict per row: set, event, offset, delta, deficit, and the check fields."""
    out = []
    for f in sorted(d.glob("rows_*.json")):
        x = json.loads(f.read_text())
        for name, r in x["rows"].items():
            out.append(
                {
                    "set": x["set"],
                    "event": x["event"],
                    "name": name,
                    "commit": x["commit"],
                    "dirty": x["dirty"],
                    "offset": r["offset_ms"],
                    "delta": r["delta"],
                    "deficit": r["deficit"],
                    "dotpe_lnl": r["dotpe"]["lnl"],
                    "hh_dotpe": r["dotpe"]["h_h_1Mpc"],
                    "dh_dotpe": r["dotpe"]["d_h_1Mpc"],
                    "exact_lnl": r["exact"]["lnl"],
                    "template": max(r["template_rel_diff"].values(), default=0.0),
                    "key": (x["event"], r["bank_id"], r["i"], r["e"], r["o"]),
                }  # fmt: skip
            )
    return out


def load_e2(d: Path) -> list[dict]:
    """One dict per (template, detector)."""
    out = []
    for f in sorted(d.glob("incoherent_*.json")):
        x = json.loads(f.read_text())
        for v in x["values"]:
            out.append(v | {"set": x["set"], "event": x["event"], "commit": x["commit"],
                            "dirty": x["dirty"], "abs_tau": abs(v["tau_ref_ms"])})  # fmt: skip
    return out


# ── Figures ──


def scatter(rows, xkey, ykey, sets, xlabel, ylabel, path, hline=None, title=None,
            unit="samples"):
    """Scatter of `ykey` against `xkey` for the given sets, one color per set."""
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for s in sets:
        sel = [r for r in rows if r["set"] == s]
        ax.scatter([r[xkey] for r in sel], [r[ykey] for r in sel], s=14, alpha=0.8,
                   color=COLORS[s], label=f"{LABELS[s]} ({len(sel)} {unit})")  # fmt: skip
    if hline is not None:
        for y in hline:
            ax.axhline(y, color="0.5", lw=1, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def spearman(rows, xkey, ykey):
    """Spearman's rank correlation over the handoff and sweep sets."""
    sel = [r for r in rows if r["set"] in ("handoff", "sweep")]
    res = spearmanr([r[xkey] for r in sel], [r[ykey] for r in sel])
    return float(res.statistic), len(sel)


def summarize(rows, key):
    """Per set: count, min, median, max of `key`."""
    out = {}
    for s in ("control", "handoff", "sweep"):
        v = np.array([r[key] for r in rows if r["set"] == s])
        if len(v):
            out[s] = {"n": int(len(v)), "min": float(v.min()),
                      "median": float(np.median(v)), "max": float(v.max()),
                      "max_abs": float(np.abs(v).max())}  # fmt: skip
    return out


def paired(before, after, key, match, ylabel_unit, path, unit):
    """Each point: one sample's `key` after the fix against before, colored by group."""
    b = {match(r): r for r in before}
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for s in ("handoff", "sweep", "control"):
        sel = [(b[match(r)][key], r[key]) for r in after if r["set"] == s and match(r) in b]
        ax.scatter([x for x, _ in sel], [y for _, y in sel], s=14, alpha=0.8,
                   color=COLORS[s], label=f"{LABELS[s]} ({len(sel)} {unit})")  # fmt: skip
    lo = min(min(r[key] for r in before), min(r[key] for r in after))
    hi = max(max(r[key] for r in before), max(r[key] for r in after))
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=1, ls=":", label="no change")
    for y in (-0.5, 0.5):
        ax.axhline(y, color="0.5", lw=1, ls="--")
    ax.set_xlabel("before the fix, dot-PE 2032732 [nat]")
    ax.set_ylabel("after the fix, dot-PE 3950b09 [nat]")
    ax.set_title(f"{ylabel_unit}\nsame {unit}, before and after the fix", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--e1", type=Path)
    ap.add_argument("--e2", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--figdir", type=Path, required=True)
    ap.add_argument("--before-e1", type=Path, help="problem outputs, for the paired figure")
    ap.add_argument("--before-e2", type=Path, help="problem outputs, for the paired figure")
    a = ap.parse_args()
    a.figdir.mkdir(parents=True, exist_ok=True)
    numbers = {"tag": a.tag}
    if a.e1:
        rows = load_e1(a.e1)
        numbers["e1_commits"] = sorted({(r["commit"], r["dirty"]) for r in rows})
        t = a.tag
        ylab = "dot-PE minus exact log-likelihood [nat]"
        scatter(rows, "offset", "delta", ["control"], X_ROW, ylab,
                a.figdir / f"e1_{t}_fig1_control.png", hline=[-0.5, 0.5],
                title=STATE[t])  # fmt: skip
        scatter(rows, "offset", "delta", ["handoff", "sweep"], X_ROW, ylab,
                a.figdir / f"e1_{t}_fig2_affected.png", hline=[-0.5, 0.5],
                title=STATE[t])  # fmt: skip
        rho, n = spearman(rows, "offset", "deficit")
        scatter(rows, "offset", "deficit", ["control", "handoff", "sweep"], X_ROW,
                "relative shortfall of (d|h), 1 − dot-PE / exact",
                a.figdir / f"e1_{t}_fig3_shortfall.png", hline=[0.0],
                title=f"{STATE[t]}\nrank correlation over the 12 non-control runs: "
                      f"{rho:.2f} ({n} samples)")  # fmt: skip
        if a.before_e1:
            paired(load_e1(a.before_e1), rows, "delta", lambda r: (r["event"], r["name"]),
                   "dot-PE minus exact log-likelihood",
                   a.figdir / f"e1_{t}_fig4_before_after.png", "samples")  # fmt: skip
        numbers["e1"] = {"delta": summarize(rows, "delta"),
                         "deficit": summarize(rows, "deficit"),
                         "offset": summarize(rows, "offset"),
                         "spearman_deficit_offset": rho, "n_rows": len(rows),
                         "template_rel_diff_max": max(r["template"] for r in rows)}  # fmt: skip
        if THREE_ROUTES.exists():
            prev = json.loads(THREE_ROUTES.read_text())
            diffs = []
            for ev, x in prev.items():
                for r in x["rows"].values():
                    key = (ev, str(r["bank_id"]), r["i"], r["e"], r["o"])
                    m = [q for q in rows if q["key"] == key]
                    if m:
                        # at three_routes' own distance: (i, e, o) can repeat in
                        # samples.feather with different drawn distances
                        d = r["d_luminosity"]
                        lnl = m[0]["dh_dotpe"] / d - m[0]["hh_dotpe"] / (2 * d * d)
                        diffs.append(abs(lnl - r["coherent_stage"]["lnl"]))
            numbers["e1"]["three_routes_check"] = {
                "n": len(diffs),
                "max_abs_diff_lnl": max(diffs) if diffs else None,
            }
    if a.e2:
        vals = load_e2(a.e2)
        t = a.tag
        ylab2 = "dot-PE minus exact maximum log-likelihood [nat]"
        scatter(vals, "abs_tau", "delta_inc", ["control"], X_REF, ylab2,
                a.figdir / f"e2_{t}_fig1_control.png", hline=[-0.5, 0.5],
                unit="combinations", title=STATE[t])  # fmt: skip
        scatter(vals, "abs_tau", "delta_inc", ["handoff", "sweep"], X_REF, ylab2,
                a.figdir / f"e2_{t}_fig2_affected.png", hline=[-0.5, 0.5],
                unit="combinations", title=STATE[t])  # fmt: skip
        rho, n = spearman(vals, "abs_tau", "deficit_inc")
        scatter(vals, "abs_tau", "deficit_inc", ["control", "handoff", "sweep"], X_REF,
                "relative shortfall of the maximum",
                a.figdir / f"e2_{t}_fig3_shortfall.png", hline=[0.0],
                title=f"{STATE[t]}\nrank correlation over the 12 non-control runs: "
                      f"{rho:.2f} ({n} combinations)",
                unit="combinations")  # fmt: skip
        if a.before_e2:
            paired(load_e2(a.before_e2), vals, "delta_inc",
                   lambda r: (r["event"], r["bank_id"], r["i"], r["detector"]),
                   "dot-PE minus exact maximum log-likelihood",
                   a.figdir / f"e2_{t}_fig4_before_after.png", "combinations")  # fmt: skip
        numbers["e2"] = {"delta_inc": summarize(vals, "delta_inc"),
                         "deficit_inc": summarize(vals, "deficit_inc"),
                         "spearman_deficit_tau": rho, "n_values": len(vals),
                         "commits": sorted({(v["commit"], v["dirty"]) for v in vals}),
                         "replica_max_abs_diff": max(v["replica_max_abs_diff"] for v in vals),
                         "bank_vs_fresh_max_rel": max(v["bank_vs_fresh_max_rel"] for v in vals),
                         "n_bank_vs_fresh_above_1e-3": sum(v["bank_vs_fresh_max_rel"] > 1e-3
                                                           for v in vals)}  # fmt: skip
    (a.figdir / f"numbers_{a.tag}.json").write_text(
        json.dumps(numbers, indent=1, default=str)
    )
    print(json.dumps(numbers, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
