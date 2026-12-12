#!/usr/bin/env python
"""E1 figures and numbers (`design.md`, "Figure chain") from the `evaluate.py` outputs.

Figure 1: the control run; figure 2: GW230529_181500 run_2 and GW230518_125908 run_3. Each panel
shows c_k (step k = 1, ..., 6) and c_2..6 per posterior sample, with ±0.5 nat marked. Writes
`figs/fig1_control.png`, `figs/fig2_runs.png` and `figs/numbers.json` (caption numbers and the
script checks) next to this script.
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
THRESHOLD = 0.5  # nat
N_STEPS = 6
COLUMNS = [f"step {k}" for k in range(1, N_STEPS + 1)] + ["steps 2–6"]
INK, MUTED, MARK = "#222222", "#888888", "#2a5d9f"


# ── Numbers ──


def changes(res: dict) -> np.ndarray:
    """c_k, k = 1..6, and c_2..6 per sample; shape (n_samples, 7), nats."""
    lnl = np.array([[s["routes"][str(k)]["lnl"] for k in range(N_STEPS + 1)]
                    for s in res["samples"]])  # fmt: skip
    c = np.diff(lnl, axis=1)
    return np.column_stack([c, lnl[:, N_STEPS] - lnl[:, 1]])


def numbers(res: dict) -> dict:
    """Caption numbers and the checks of `design.md` confounders 2, 4, 5 and 8."""
    c = changes(res)
    n = len(c)
    above = (np.abs(c) > THRESHOLD).sum(axis=0)
    med = np.median(np.abs(c), axis=0)
    departs = [bool(a > 0.1 * n) for a in above]
    steps_med = med[:N_STEPS]
    ck = [s["checks"] for s in res["samples"]]
    dt = np.array([abs(x["dt_linfree_now"] - x["dt_linfree_cached"]) for x in ck])
    return {
        "n_samples": n,
        "columns": COLUMNS,
        "n_above_threshold": above.tolist(),
        "median_abs": med.tolist(),
        "departs": departs,
        "steps_departing": [k + 1 for k in range(N_STEPS) if departs[k]],
        "step_largest_median_abs": int(np.argmax(steps_med)) + 1,
        "median_recorded_lnl": float(np.median([s["recorded_lnl"] for s in res["samples"]])),
        "median_exact_minus_recorded": float(np.median(
            [s["routes"]["0"]["lnl"] - s["recorded_lnl"] for s in res["samples"]])),  # fmt: skip
        "checks": {
            "max_abs_recorded_minus_route6": max(abs(x["recorded_minus_route6_lnl"]) for x in ck),
            "max_abs_dt_now_minus_cached_s": float(dt.max()),
            "n_dt_above_1e-7_s": int((dt > 1e-7).sum()),
            "max_template_rel_diff": max(max(s["template_rel_diff"].values(), default=0.0)
                                         for s in res["samples"]),  # fmt: skip
            "max_extrinsic_abs_diff": max(max(s["extrinsic_abs_diff"].values(), default=0.0)
                                          for s in res["samples"]),  # fmt: skip
            "cross_eval": res.get("cross_eval_check"),
            "max_abs_bank_minus_gridded_fbin": res.get("max_abs_bank_minus_gridded_fbin"),
            "commit": res["commit"], "dirty": res["dirty"],
        },
    }  # fmt: skip


# ── Figures ──


def panel(ax, res: dict, title: str) -> None:
    c = changes(res)
    rng = np.random.default_rng(0)
    for j in range(c.shape[1]):
        x = j + rng.uniform(-0.18, 0.18, len(c))
        ax.plot(x, c[:, j], "o", ms=3.5, color=MARK, alpha=0.55, mec="none")
    ax.axhspan(-THRESHOLD, THRESHOLD, color="#e8e8e8", zorder=0)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    ax.axvline(N_STEPS - 0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(COLUMNS)), COLUMNS, fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_ylabel(r"change of $\ln L$ at the step, $c_k$ [nat]", fontsize=9, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--run-prefix", default="", help="prefix of the run names (solution: fix_)")
    ap.add_argument("--code", default="cf980d7", help="dot-PE commit named in the titles")
    ap.add_argument("--suffix", default="", help="suffix of the output files (solution: _solution)")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(ev: str, run: str) -> dict:
        return json.loads((a.results / f"samples_{ev}_{a.run_prefix}{run}.json").read_text())

    figs = HERE / "figs"
    figs.mkdir(exist_ok=True)
    out = {}
    res = load(*CONTROL)
    out[f"{CONTROL[0]} {a.run_prefix}{CONTROL[1]}"] = numbers(res)
    fig, ax = plt.subplots(figsize=(8, 4))
    panel(ax, res, f"{CONTROL[0]} {a.run_prefix}{CONTROL[1]} (control), dot-PE {a.code}")
    fig.tight_layout()
    fig.savefig(figs / f"fig1_control{a.suffix}.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=False)
    for ax, (ev, run) in zip(axes, UNDER_TEST):
        res = load(ev, run)
        out[f"{ev} {a.run_prefix}{run}"] = numbers(res)
        panel(ax, res, f"{ev} {a.run_prefix}{run}, dot-PE {a.code}")
    fig.tight_layout()
    fig.savefig(figs / f"fig2_runs{a.suffix}.png", dpi=150)
    plt.close(fig)
    (figs / f"numbers{a.suffix}.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, "departing", v["steps_departing"], "largest median |c_k| step",
              v["step_largest_median_abs"], "n above", v["n_above_threshold"],
              "median |c|", [round(x, 3) for x in v["median_abs"]])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
