#!/usr/bin/env python
"""E2 figures and numbers (`design.md`, "Figure chain") from the `evaluate.py` outputs.

Figure 1: the control run; figure 2: GW230529_181500 run_2 and GW230518_125908 run_3. Each panel
is δ against ln L̄_run, one point per posterior sample. Writes `figs/fig1_control.png`,
`figs/fig2_runs.png` and `figs/numbers.json` (caption numbers) next to this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "artifacts/research/lnl-vs-cogwheel/results"
CONTROL = ("GW230627_015337", "run_2")
UNDER_TEST = (("GW230529_181500", "run_2"), ("GW230518_125908", "run_3"))
INK, MUTED, MARK = "#222222", "#888888", "#2a5d9f"


def arrays(res: dict) -> dict:
    s = res["samples"]
    return {k: np.array([x[k] for x in s], float)
            for k in ("lnl_bar_exact", "lnl_bar_run", "lnl_bar_route5",
                      "ln_phase_marginalized_weight", "priority_tau", "delta_e2")}  # fmt: skip


def numbers(res: dict) -> dict:
    a = arrays(res)
    d = a["delta_e2"]
    part1 = a["lnl_bar_exact"] - a["lnl_bar_route5"]
    part2 = a["lnl_bar_route5"] - a["lnl_bar_run"]
    return {
        "n_samples": len(d),
        "std_delta": float(np.std(d)),
        "median_delta": float(np.median(d)),
        "std_exact_minus_route5": float(np.std(part1)),
        "std_route5_minus_run": float(np.std(part2)),
        "median_route5_minus_run": float(np.median(part2)),
        "n_ln_p_below_tau": int((a["ln_phase_marginalized_weight"] < a["priority_tau"]).sum()),
        "weights_change": bool(np.std(d) > 0.5),
    }


def panel(ax, res: dict, title: str) -> None:
    a = arrays(res)
    ax.plot(a["lnl_bar_run"], a["delta_e2"], "o", ms=4, color=MARK, alpha=0.6, mec="none")
    ax.axhline(np.median(a["delta_e2"]), color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel(r"$\ln\bar{L}_{\rm run}$, the run's marginalized log-likelihood of the pair [nat]",
                  fontsize=9, color=INK)  # fmt: skip
    ax.set_ylabel(r"$\delta = \ln\bar{L}_{\rm exact} - \ln\bar{L}_{\rm run}$ [nat]", fontsize=9,
                  color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(ev: str, run: str) -> dict:
        return json.loads((a.results / f"samples_{ev}_{run}.json").read_text())

    figs = HERE / "figs"
    figs.mkdir(exist_ok=True)
    out = {}
    res = load(*CONTROL)
    out[" ".join(CONTROL)] = numbers(res)
    fig, ax = plt.subplots(figsize=(6, 4))
    panel(ax, res, f"{CONTROL[0]} {CONTROL[1]} (control), dot-PE cf980d7")
    fig.tight_layout()
    fig.savefig(figs / "fig1_control.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (ev, run) in zip(axes, UNDER_TEST):
        res = load(ev, run)
        out[f"{ev} {run}"] = numbers(res)
        panel(ax, res, f"{ev} {run}, dot-PE cf980d7")
    fig.tight_layout()
    fig.savefig(figs / "fig2_runs.png", dpi=150)
    plt.close(fig)
    (figs / "numbers.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
