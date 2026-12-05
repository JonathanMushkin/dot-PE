#!/usr/bin/env python
"""Figures and numbers of `xode-tolerance/` and `xode-cost/` from the per-bank JSONL files.

Writes `xode-tolerance/figs/fig{1,2,3}.png`, `xode-cost/figs/fig{1,2,3}.png` and
`<artifacts>/summary.json` (the numbers quoted in the reports).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "artifacts/research/rb-heavy-templates/xode-tolerance"
BANKS = ["bank_47", "bank_52", "bank_55", "bank_56", "bank_57", "bank_58",
         "low_q_bank_57", "very_low_q_bank_57"]  # fmt: skip
LABELS = {
    "bank_47": "bank_47 (Mc 5.7–6.0)", "bank_52": "bank_52 (Mc 8.4–9.5)",
    "bank_55": "bank_55 (Mc 13.7–18.8)", "bank_56": "bank_56 (Mc 18.8–37.5)",
    "bank_57": "bank_57 (Mc 37.5–175)", "bank_58": "bank_58 (Mc 175–240)",
    "low_q_bank_57": "low_q_bank_57 (q 0.14–0.37)",
    "very_low_q_bank_57": "very_low_q_bank_57 (q 0.05–0.14)",
}  # fmt: skip
# Okabe-Ito, fixed order
COLORS = dict(zip(BANKS, ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2",
                          "#D55E00", "#CC79A7", "#000000"]))  # fmt: skip
TOLS = ["0.001", "0.0001", "1e-05"]
TOLS_COST = ["0.001", "0.0001", "1e-05", "1e-06"]
THRESH = {0.01: "ε = 0.01 (1 nat at ρ = 10)", 0.0025: "ε = 0.0025 (1 nat at ρ = 20)"}


def load() -> dict[str, list[dict]]:
    out = {}
    for b in BANKS:
        rows = []
        for p in sorted(DATA.glob(f"{b}_*.jsonl")):
            rows += [json.loads(x) for x in p.read_text().splitlines()[1:] if x.strip()]
        out[b] = rows
    return out


def eps(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r["epsilon"].get(key, np.nan) for r in rows])


def tol_label(t: str) -> str:
    return {"0.001": "1e-3", "0.0001": "1e-4", "1e-05": "1e-5", "1e-06": "1e-6"}[t]


def legend_below(fig, ax, n=2):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=n, fontsize=8, frameon=False)


def main() -> int:
    data = load()
    summary = {"n": {b: len(r) for b, r in data.items()}}
    tdir = HERE / "xode-tolerance/figs"
    cdir = HERE / "xode-cost/figs"
    tdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    floor = 1e-7

    # ── xode-tolerance fig 1 ──
    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    for b, rows in data.items():
        x, y = eps(rows, "0.001|20"), eps(rows, "0.001|15")
        ax.scatter(np.maximum(x, floor), np.maximum(y, floor), s=14, color=COLORS[b],
                   edgecolor="white", linewidth=0.4, label=LABELS[b])
    lim = (1e-6, 2)
    ax.plot(lim, lim, color="0.6", lw=1, zorder=0)
    for t, ls in zip(THRESH, ("-", "--")):
        ax.axhline(t, color="0.4", lw=0.8, ls=ls)
        ax.axvline(t, color="0.4", lw=0.8, ls=ls)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel="ε(1e-3, start 20 Hz)  [as cogwheel on O4a data]",
           ylabel="ε(1e-3, start 15 Hz)  [as the banks]")
    ax.set_title("Waveform error at cogwheel's tolerance 1e-3, per template\n"
                 "(lines: ε = 0.01 solid, 0.0025 dashed; grey: equal error)", fontsize=10)
    fig.subplots_adjust(bottom=0.26)
    legend_below(fig, ax)
    fig.savefig(tdir / "fig1.png", dpi=130)
    plt.close(fig)

    # ── xode-tolerance fig 2 ──
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    offs = np.linspace(-0.3, 0.3, len(BANKS))
    rng = np.random.default_rng(0)
    for ax, fs in zip(axes, ("15", "20")):
        for k, (b, rows) in enumerate(data.items()):
            for j, t in enumerate(TOLS):
                e = eps(rows, f"{t}|{fs}")
                xj = j + offs[k] + rng.uniform(-0.03, 0.03, len(e))
                ax.scatter(xj, np.maximum(e, floor), s=6, color=COLORS[b],
                           label=LABELS[b] if j == 0 else None)
        for t, ls in zip(THRESH, ("-", "--")):
            ax.axhline(t, color="0.4", lw=0.8, ls=ls)
        ax.set(xticks=range(len(TOLS)), xticklabels=[tol_label(t) for t in TOLS],
               yscale="log", ylim=(1e-7, 2), xlabel="integration tolerance")
        ax.set_title(f"start {fs} Hz", fontsize=10)
    axes[0].set_ylabel("ε against the converged waveform")
    fig.suptitle("Waveform error against tolerance, per template "
                 "(lines: ε = 0.01 solid, 0.0025 dashed)", fontsize=10)
    fig.subplots_adjust(bottom=0.22)
    legend_below(fig, axes[0], n=4)
    fig.savefig(tdir / "fig2.png", dpi=130)
    plt.close(fig)

    # ── xode-tolerance fig 3 and numbers ──
    frac, fails, res = {}, {}, {}
    for b, rows in data.items():
        conv_ok = np.array(["1e-06|15" not in r["failed"] for r in rows])
        fails[b] = {"converged": int((~conv_ok).sum())}
        r_ok = [r for r, ok in zip(rows, conv_ok) if ok]
        res_b = eps(r_ok, "1e-06|20")
        res[b] = {"median": float(np.nanmedian(res_b)), "max": float(np.nanmax(res_b))}
        for fs in ("15", "20"):
            for t in TOLS:
                e = eps(r_ok, f"{t}|{fs}")
                ok = np.isfinite(e)
                fails[b][f"{t}|{fs}"] = int((~ok).sum())
                for th in THRESH:
                    frac[f"{b}|{t}|{fs}|{th}"] = float(np.mean(e[ok] > th))
                frac[f"{b}|{t}|{fs}|median"] = float(np.median(e[ok]))
                frac[f"{b}|{t}|{fs}|max"] = float(np.max(e[ok]))
    summary |= {"fractions": frac, "failures": fails, "resolution": res}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True, sharey=True)
    for i, th in enumerate(THRESH):
        for j, fs in enumerate(("15", "20")):
            ax = axes[i, j]
            for b in BANKS:
                ax.plot(range(len(TOLS)), [100 * frac[f"{b}|{t}|{fs}|{th}"] for t in TOLS],
                        marker="o", ms=4, color=COLORS[b], label=LABELS[b])
            ax.set_title(f"start {fs} Hz, ε > {th:g}", fontsize=10)
            ax.set(xticks=range(len(TOLS)), xticklabels=[tol_label(t) for t in TOLS])
            if j == 0:
                ax.set_ylabel("templates above threshold [%]")
            if i == 1:
                ax.set_xlabel("integration tolerance")
    fig.suptitle("Fraction of templates above the 1-nat thresholds, per bank", fontsize=10)
    fig.subplots_adjust(bottom=0.2, hspace=0.3)
    legend_below(fig, axes[0, 0], n=4)
    fig.savefig(tdir / "fig3.png", dpi=130)
    plt.close(fig)

    # ── xode-cost figs ──
    def seconds(rows, t):
        return np.array([r["seconds"].get(t, np.nan) for r in rows])

    for name, ratio in (("fig1", False), ("fig2", True)):
        fig, ax = plt.subplots(figsize=(8, 5.8))
        for k, (b, rows) in enumerate(data.items()):
            base = seconds(rows, "0.001")
            for j, t in enumerate(TOLS_COST):
                y = seconds(rows, t) / (base if ratio else 1)
                xj = j + offs[k] + rng.uniform(-0.03, 0.03, len(y))
                ax.scatter(xj, y, s=6, color=COLORS[b], label=LABELS[b] if j == 0 else None)
        ax.set(xticks=range(len(TOLS_COST)), xticklabels=[tol_label(t) for t in TOLS_COST],
               yscale="log", xlabel="integration tolerance",
               ylabel="t(tol) / t(1e-3)" if ratio else "time per call on the 378 bins [s]")
        ax.set_title(("Cost ratio per template, same process" if ratio
                      else "Time per XODE call on the bank bins, per template"), fontsize=10)
        fig.subplots_adjust(bottom=0.25)
        legend_below(fig, ax, n=3)
        fig.savefig(cdir / f"{name}.png", dpi=130)
        plt.close(fig)
    cost = {}
    fig, ax = plt.subplots(figsize=(8, 5.8))
    for k, (b, rows) in enumerate(data.items()):
        base = seconds(rows, "0.001")
        med, p90 = [], []
        for t in TOLS_COST:
            r = seconds(rows, t) / base
            r = r[np.isfinite(r)]
            med.append(float(np.median(r)))
            p90.append(float(np.percentile(r, 90)))
            cost[f"{b}|{t}"] = {"median_ratio": med[-1], "p90_ratio": p90[-1],
                                "median_s": float(np.nanmedian(seconds(rows, t)))}
        x = np.arange(len(TOLS_COST)) + offs[k]
        ax.plot(x, med, "o", color=COLORS[b], ms=5, label=LABELS[b])
        ax.vlines(x, med, p90, color=COLORS[b], lw=1.5)
    ax.set(xticks=range(len(TOLS_COST)), xticklabels=[tol_label(t) for t in TOLS_COST],
           yscale="log", xlabel="integration tolerance", ylabel="t(tol) / t(1e-3)")
    ax.set_title("Cost ratio per bank: median (dot) to 90th percentile (bar top)", fontsize=10)
    fig.subplots_adjust(bottom=0.25)
    legend_below(fig, ax, n=3)
    fig.savefig(cdir / "fig3.png", dpi=130)
    plt.close(fig)
    summary["cost"] = cost
    summary["hosts"] = {b: sorted({json.loads(p.read_text().splitlines()[0])["header"]["host"]
                                   for p in DATA.glob(f"{b}_*.jsonl")}) for b in BANKS}
    (DATA.parent / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"n": summary["n"], "failures": fails, "resolution": res}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
