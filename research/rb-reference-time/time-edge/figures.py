#!/usr/bin/env python
"""E3 figures and edge table from `time_edge.json` (design.md, "Figure chain").

Usage: python figures.py TIME_EDGE_JSON FIGDIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#c8553d", "#3d6fc8", "#2a7f62"]


def main() -> int:
    data = json.loads(Path(sys.argv[1]).read_text())
    figdir = Path(sys.argv[2])
    figdir.mkdir(parents=True, exist_ok=True)
    for key, ylabel, name in (("delta", "dot-PE minus exact log-likelihood [nat]", "fig1_delta"),
                              ("exact_lnl", "exact log-likelihood [nat]", "fig2_exact")):  # fmt: skip
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for (ev, r), c in zip(data["runs"].items(), COLORS):
            x = [q["arrival_minus_ref_ms"] for q in r["curve"]]
            ax.plot(x, [q[key] for q in r["curve"]], "-o", ms=3, lw=1.5, color=c,
                    label=f"{ev} (prior's detector {r['ref_det']})")  # fmt: skip
            idx = r["detectors"].index(r["ref_det"])
            centre = 1e3 * r["t0_refdet"] - r["tau_ref_ms"][idx]
            for edge in (centre - 1e3 * r["dt0"], centre + 1e3 * r["dt0"]):
                ax.axvline(edge, color=c, lw=0.8, ls=":")
        if key == "delta":
            for y in (-0.5, 0.5):
                ax.axhline(y, color="0.5", lw=1, ls="--")
        ax.set_xlabel(
            "arrival time − reference arrival time, in the prior's detector [ms]"
        )
        ax.set_ylabel(ylabel)
        ax.set_title("after the fix (dot-PE 3950b09)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / f"e3_{name}.png", dpi=130)
        plt.close(fig)
    rows = ["| run | prior edge | arrival time relative to the reference, reference detector [ms] | "
            "largest |arrival time − reference arrival time| over detectors [ms] | "
            "dot-PE minus exact log-likelihood [nat] | "
            "exact log-likelihood [nat] |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for ev, r in data["runs"].items():
        for name, q in (("lower", r["curve"][0]), ("upper", r["curve"][-1])):
            rows.append(f"| {ev} | {name} | {q['arrival_minus_ref_ms']:.1f} | "
                        f"{q['residual_offset_ms']:.1f} | {q['delta']:.2f} | "
                        f"{q['exact_lnl']:.1f} |")  # fmt: skip
    (figdir / "e3_edges.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    for ev, r in data["runs"].items():
        c = r["curve"]
        big = [q for q in c if abs(q["delta"]) > 0.5]
        print(ev, "max|Δ|", max(abs(q["delta"]) for q in c), "n|Δ|>0.5", len(big),
              "min |arrival-ref| with |Δ|>0.5",
              min((abs(q["arrival_minus_ref_ms"]) for q in big), default=None),
              "max exact where |Δ|>0.5", max((q["exact_lnl"] for q in big), default=None),
              "peak exact", max(q["exact_lnl"] for q in c))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
