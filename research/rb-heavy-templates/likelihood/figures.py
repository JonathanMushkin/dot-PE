#!/usr/bin/env python
"""Figures and numbers of the likelihood experiment (`design.md`, "Figure chain").

Reads `<artifacts>/likelihood/{problem,solution}/<bank>.jsonl` and writes
`figs/<run>_fig{1,2,3}.png`, `figs/solution_fig4.png` and
`<artifacts>/likelihood/summary.json` (the numbers quoted in the reports).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO / "artifacts/research/rb-heavy-templates/likelihood"
FIGS = HERE / "figs"
RUNS = ("problem", "solution")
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
MARKERS = dict(zip(BANKS, "osD^v<>P"))


# ── Data ──


def load(run: str) -> dict:
    """{bank: {"header": dict, "rows": [entry, ...]}}."""
    out = {}
    for b in BANKS:
        p = DATA / run / f"{b}.jsonl"
        if not p.exists():
            continue
        lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        headers = [x["header"] for x in lines if "header" in x]
        rows = {x["k"]: x for x in lines if "header" not in x}  # a resumed job: last wins
        out[b] = {"headers": headers, "rows": [rows[k] for k in sorted(rows)]}
    return out


def delta(entry: dict, label: str) -> float:
    e = entry.get(label) or {}
    if e.get("failed") or e.get("delta") is None:
        return math.nan
    return float(e["delta"])


def eps_valid(entry: dict) -> float | None:
    """ε_det of a converged-signal evaluation that did not fail; None otherwise."""
    e = entry.get("drawn") or {}
    return None if e.get("failed") else e.get("eps_det")


def eps_problem(problem: dict) -> dict:
    """ε_det of the problem run per (bank, k): the x axis of figures 1, 2 and 4."""
    return {(b, r["k"]): eps_valid(r) for b, d in problem.items() for r in d["rows"]}


X_NONE = 2.5e-4  # x position of templates without ε_det (converged evaluation failed)


def summary(run: str, data: dict) -> dict:
    out = {"banks": {}, "headers": {}}
    all_c, all_d = [], []
    fails, flags = Counter(), Counter()
    for b, d in data.items():
        c = np.array([delta(r, "control") for r in d["rows"]])
        x = np.array([delta(r, "drawn") for r in d["rows"]])
        all_c += list(c)
        all_d += list(x)
        for r in d["rows"]:
            for lab in ("control", "drawn"):
                e = r.get(lab) or {}
                if e.get("failed"):
                    fails[(lab, str(e["failed"])[:60])] += 1
                calls = (e.get("template_calls", []) + e.get("signal_calls", [])
                         + e.get("eps_calls", []))  # fmt: skip
                flags[f"{lab}: XODE retried"] += any(c.get("retried") for c in calls)
                flags[f"{lab}: dot-PE repeats"] += any(c.get("fallbacks") for c in calls)
                flags[f"{lab}: cap short"] += any(c.get("cap_short") for c in calls)
            flags["drawn: conv_tol 1e-6"] += (r.get("drawn") or {}).get("conv_tol") == 1e-6
        ok_c, ok_d = c[np.isfinite(c)], x[np.isfinite(x)]
        out["banks"][b] = {
            "n": len(d["rows"]),
            "control": {"n_ok": len(ok_c), "above_1": int(np.sum(np.abs(ok_c) > 1)),
                        "max_abs": float(np.max(np.abs(ok_c))) if len(ok_c) else None},
            "drawn": {"n_ok": len(ok_d), "above_1": int(np.sum(np.abs(ok_d) > 1)),
                      "max_abs": float(np.max(np.abs(ok_d))) if len(ok_d) else None},
        }  # fmt: skip
        out["headers"][b] = [{k: h.get(k) for k in ("commit", "dirty", "dotpe",
                                                     "script_sha256", "run_tolerance_sha256",
                                                     "xode_solver_at_start",
                                                     "xode_tolerance_at_start")}
                             for h in d["headers"]]  # fmt: skip
    c, x = np.array(all_c), np.array(all_d)
    ok_c, ok_d = c[np.isfinite(c)], x[np.isfinite(x)]
    max_c = float(np.max(np.abs(ok_c)))
    out["total"] = {
        "n": len(c),
        "control_ok": len(ok_c), "control_above_1": int(np.sum(np.abs(ok_c) > 1)),
        "control_frac_above_1": float(np.mean(np.abs(ok_c) > 1)),
        "control_max_abs": max_c,
        "drawn_ok": len(ok_d), "drawn_above_1": int(np.sum(np.abs(ok_d) > 1)),
        "drawn_frac_above_1": float(np.mean(np.abs(ok_d) > 1)),
        "drawn_above_control_max": int(np.sum(np.abs(ok_d) > max_c)),
        "drawn_max_abs": float(np.max(np.abs(ok_d))),
        "drawn_median_abs": float(np.median(np.abs(ok_d))),
        "control_median_abs": float(np.median(np.abs(ok_c))),
    }  # fmt: skip
    same = [r for d in data.values() for r in d["rows"] if np.isfinite(delta(r, "drawn"))]
    cs = np.array([delta(r, "control") for r in same])
    out["total"] |= {
        "same_set_n": len(same),
        "same_set_control_above_1": int(np.sum(np.abs(cs) > 1)),
        "same_set_control_max_abs": float(np.max(np.abs(cs))),
        "same_set_drawn_above_control_max": int(np.sum(
            np.abs([delta(r, "drawn") for r in same]) > np.max(np.abs(cs)))),
        "conv_tol_1e-6_valid": sum((r.get("drawn") or {}).get("conv_tol") == 1e-6
                                   for r in same),
    }  # fmt: skip
    eps = np.array([eps_valid(r) or np.nan
                    for d in data.values() for r in d["rows"]], float)  # fmt: skip
    ok_e = eps[np.isfinite(eps)]
    out["eps_det"] = {"n": len(ok_e), "median": float(np.median(ok_e)),
                      "below_0.005": int(np.sum(ok_e < 0.005)),
                      "frac_below_0.005": float(np.mean(ok_e < 0.005)),
                      "above_0.05": int(np.sum(ok_e > 0.05)),
                      "max": float(np.max(ok_e))}  # fmt: skip
    out["failures"] = {f"{k[0]}: {k[1]}": v for k, v in sorted(fails.items())}
    out["flags"] = dict(flags)
    return out


# ── Figures ──


def legend_below(fig, ax, n=2):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=n, fontsize=8, frameon=False)


def scatter_delta(data: dict, eps_x: dict, label: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.2))
    fig.subplots_adjust(bottom=0.27)
    n_missing, n_none, y_all = 0, 0, [1.0]
    for b, d in data.items():
        xs, ys, mk = [], [], []
        for r in d["rows"]:
            x, y = eps_x.get((b, r["k"])), delta(r, label)
            if not np.isfinite(y):
                n_missing += 1
                continue
            if x is None:
                x = X_NONE
                n_none += 1
            xs.append(x)
            ys.append(y)
            mk.append(eps_valid(r) is not None
                      and (r.get("drawn") or {}).get("conv_tol") == 1e-6)
        xs, ys, mk = np.array(xs, float), np.array(ys, float), np.array(mk, bool)
        y_all += list(np.abs(ys))
        ax.scatter(xs[~mk], ys[~mk], s=16, color=COLORS[b], marker=MARKERS[b],
                   edgecolor="white", linewidth=0.4, label=LABELS[b])  # fmt: skip
        if mk.any():
            ax.scatter(xs[mk], ys[mk], s=40, facecolor="none", edgecolor=COLORS[b],
                       marker=MARKERS[b], linewidth=1.0)  # fmt: skip
    for y in (1, -1):
        ax.axhline(y, color="0.4", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1)
    if n_none:
        ax.axvspan(X_NONE / 1.6, X_NONE * 1.6, color="0.9", zorder=0)
        ax.text(X_NONE, 0.995, f"no ε_det ({n_none})", ha="center", va="top", fontsize=7,
                transform=ax.get_xaxis_transform())  # fmt: skip
    y_max = 2.0 * max(y_all)
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel("ε_det of the bank waveform without the fix (problem run)")
    ax.set_ylabel("Δ = lnL_dotPE − lnL_exact  [nat]")
    ax.set_title(title + (f"\n({n_missing} templates without Δ not shown)"
                          if n_missing else ""), fontsize=10)  # fmt: skip
    ax.grid(alpha=0.25, lw=0.5)
    legend_below(fig, ax, n=2)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def bars(data: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    fig.subplots_adjust(bottom=0.32)
    x = np.arange(len(BANKS))
    tops = []
    for j, (label, name, color) in enumerate((("drawn", "signal converged", "#0072B2"),
                                              ("control", "control (signal = bank waveform)",
                                               "#999999"))):  # fmt: skip
        frac, text = [], []
        for b in BANKS:
            # the templates whose converged-signal evaluation did not fail, for both bars
            rows = [r for r in data.get(b, {"rows": []})["rows"]
                    if np.isfinite(delta(r, "drawn"))]  # fmt: skip
            v = np.array([delta(r, label) for r in rows])
            frac.append(100 * np.mean(np.abs(v) > 1) if len(v) else np.nan)
            text.append(f"{int(np.sum(np.abs(v) > 1))}/{len(v)}")
        ax.bar(x + (j - 0.5) * 0.38, frac, 0.36, color=color, label=name)
        for xi, f, t in zip(x, frac, text):
            ax.text(xi + (j - 0.5) * 0.38, (0 if np.isnan(f) else f) + 0.5, t,
                    ha="center", va="bottom", fontsize=6, rotation=90)  # fmt: skip
        tops.append(np.nanmax(frac) if np.any(np.isfinite(frac)) else 0)
    ax.set_xticks(x, [LABELS[b] for b in BANKS], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("templates with |Δ| > 1 nat  [%]")
    ax.set_ylim(0, max(10.0, 1.35 * max(tops)))
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def eps_compare(problem: dict, solution: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    fig.subplots_adjust(bottom=0.27)
    ep = eps_problem(problem)
    n = 0
    for b, d in solution.items():
        xs, ys, mk = [], [], []
        for r in d["rows"]:
            x, y = ep.get((b, r["k"])), eps_valid(r)
            if x is not None and y is not None:
                xs.append(x)
                ys.append(max(y, 1e-9))
                mk.append((r.get("drawn") or {}).get("conv_tol") == 1e-6)
        xs, ys, mk = np.array(xs, float), np.array(ys, float), np.array(mk, bool)
        n += len(xs)
        ax.scatter(xs[~mk], ys[~mk], s=16, color=COLORS[b], marker=MARKERS[b],
                   edgecolor="white", linewidth=0.4, label=LABELS[b])  # fmt: skip
        if mk.any():
            ax.scatter(xs[mk], ys[mk], s=40, facecolor="none", edgecolor=COLORS[b],
                       marker=MARKERS[b], linewidth=1.0)  # fmt: skip
    ax.axhline(0.005, color="0.4", lw=0.8, ls="--")
    ax.plot([1e-9, 10], [1e-9, 10], color="0.7", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 5)
    ax.set_xlabel("ε_det without the fix (problem run)")
    ax.set_ylabel("ε_det with the fix (solution run)")
    ax.set_title("4. Waveform error of the bank waveform, before and after the fix\n"
                 f"({n} templates; dashed: 0.005; grey: equal; open: converged at 1e-6)",
                 fontsize=10)  # fmt: skip
    ax.grid(alpha=0.25, lw=0.5)
    legend_below(fig, ax, n=2)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ── Main ──


def main() -> int:
    FIGS.mkdir(exist_ok=True)
    data = {run: load(run) for run in RUNS}
    ep = eps_problem(data["problem"])
    out = {}
    for run in RUNS:
        if not data[run]:
            continue
        name = "without the fix" if run == "problem" else "with the fix"
        scatter_delta(data[run], ep, "control",
                      f"1. Control ({name}): signal = the bank waveform itself",
                      FIGS / f"{run}_fig1.png")  # fmt: skip
        scatter_delta(data[run], ep, "drawn",
                      f"2. Signal = converged waveform ({name}); open: converged at 1e-6",
                      FIGS / f"{run}_fig2.png")  # fmt: skip
        bars(data[run], f"3. Templates with |Δ| > 1 nat, per bank ({name})",
             FIGS / f"{run}_fig3.png")  # fmt: skip
        out[run] = summary(run, data[run])
    if data["solution"]:
        eps_compare(data["problem"], data["solution"], FIGS / "solution_fig4.png")
    (DATA / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({r: out[r]["total"] | {"eps_det": out[r]["eps_det"]} for r in out},
                     indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
