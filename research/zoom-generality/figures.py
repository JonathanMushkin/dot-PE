"""Tables 1-2 (markdown) and figures 3-4 of design.md from OUT/*.json.

python research/zoom-generality/figures.py   # writes research/zoom-generality/figs/
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT  # noqa: E402

FIGS = Path(__file__).resolve().parent / "figs"
COLOURS = {"C3": "#4e79a7", "C7": "#f28e2b", "C9": "#59a14f"}


def table_correctness():
    rows = json.loads((OUT / "correctness.json").read_text())
    lines = [
        "| Configuration | n_eff of prior weights | largest D / threshold (parameter) "
        "| mean prior weight ± SE | pass |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['configuration']} | {r['n_eff_prior_weights']:.0f} | "
            f"{r['max_ks_ratio']:.2f} ({r['max_ks_parameter']}) | "
            f"{r['mean_prior_weight']:.3f} ± {r['se_prior_weight']:.3f} | "
            f"{'yes' if r['pass'] else 'no'} |"
        )
    return "\n".join(lines)


def table_compat():
    rows = json.loads((OUT / "backward_compat.json").read_text())
    lines = [
        "| Case | Seed | largest abs. difference, sampled and standard parameters "
        "| spread of Δ log_prior_weights | Δ log_prior_weights | pass |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['seed']} | {r['max_abs_diff_params']:.1e} | "
            f"{r['dlogw_spread']:.1e} | {r['dlogw_value']:.1e} | "
            f"{'yes' if r['pass'] else 'no'} |"
        )
    return "\n".join(lines)


def figure_efficiency(rows, posterior, path, ylim):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for k, config in enumerate(["C3", "C7", "C9"]):
        eff = [
            r["efficiency"]
            for r in rows
            if r["posterior"] == posterior
            and r["config"] == config
            and r["efficiency"] is not None
        ]
        x = k + np.linspace(-0.12, 0.12, len(eff))
        ax.scatter(x, eff, s=22, color=COLOURS[config], zorder=3)
        if eff:
            ax.hlines(np.mean(eff), k - 0.25, k + 0.25, color="0.2", lw=1.5, zorder=4)
    ax.set_xticks(range(3), ["C3", "C7", "C9"])
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlabel("Zoomer coordinates")
    ax.set_ylabel("efficiency ε = n_eff(w) / N")
    ax.set_title(f"Posterior {posterior}: points = seeds, bar = mean", fontsize=9)
    ax.grid(axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    (FIGS / "table1_correctness.md").write_text(table_correctness() + "\n")
    (FIGS / "table2_backward_compat.md").write_text(table_compat() + "\n")
    rows = json.loads((OUT / "efficiency.json").read_text())
    eff = [r["efficiency"] for r in rows if r["efficiency"] is not None]
    ylim = (10 ** np.floor(np.log10(min(eff))), 1.0)
    figure_efficiency(rows, "P0", FIGS / "fig3_efficiency_P0.png", ylim)
    figure_efficiency(rows, "P1", FIGS / "fig4_efficiency_P1.png", ylim)
    summary = {}
    for r in rows:
        summary.setdefault((r["posterior"], r["config"]), []).append(r["efficiency"])
    with open(FIGS / "efficiency_summary.md", "w") as f:
        f.write("| Posterior | C | ε per seed | mean ε | n_eff(w1) per seed |\n")
        f.write("|---|---|---|---|---|\n")
        for (post, config), vals in sorted(summary.items()):
            n1 = [
                r["n_eff_B1"]
                for r in rows
                if r["posterior"] == post and r["config"] == config
            ]
            ok = [v for v in vals if v is not None]
            per_seed = ", ".join("fail" if v is None else f"{v:.4f}" for v in vals)
            n1_text = ", ".join(f"{n:.0f}" for n in n1)
            f.write(
                f"| {post} | {config} | {per_seed} | {np.mean(ok):.4f} | {n1_text} |\n"
            )
    print((FIGS / "table1_correctness.md").read_text())
    print((FIGS / "table2_backward_compat.md").read_text())
    print((FIGS / "efficiency_summary.md").read_text())


if __name__ == "__main__":
    main()
