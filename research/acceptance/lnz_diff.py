"""Decompose the GPU-vs-production ln Z difference of a production-recycled (bestfit) run, per bank.

Rows are matched on (i, e, o). ln Z_k = logsumexp(ln_posterior over kept rows) - ln N_k, so the
difference splits into rows kept by only one run and value differences on shared rows.
Run as an LSF CPU job (about 48 GB, 2 min per event).
Usage: python research/acceptance/lnz_diff.py EVENT
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

REPO = Path("/home/projects/barakz/jonatahm/dot-pe-future")
ev = sys.argv[1]
idx = json.load(open(REPO / "research/acceptance/kwargs/ps/index.json"))[ev]
A = Path(idx["production_rundir"])
B = REPO / f"artifacts/research/acceptance/ps/{ev}_prod"
cols = ["i", "e", "o", "lnl_marginalized", "ln_posterior", "bestfit_lnlike", "d_h_1Mpc", "h_h_1Mpc"]
sa, sb = json.load(open(A / "summary_results.json")), json.load(open(B / "summary_results.json"))
print(ev, "ln Z prod", sa["ln_evidence"], "gpu", sb["ln_evidence"], "diff", sb["ln_evidence"] - sa["ln_evidence"])
for bank in sorted(p.name for p in (A / "banks").iterdir() if (p / "prob_samples.feather").exists()):
    a = pd.read_feather(A / "banks" / bank / "prob_samples.feather", columns=cols)
    b = pd.read_feather(B / "banks" / bank / "prob_samples.feather", columns=cols)
    m = a.merge(b, on=["i", "e", "o"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m["_merge"] == "both"
    only_a, only_b = m["_merge"] == "left_only", m["_merge"] == "right_only"
    lse = lambda x: logsumexp(x) if len(x) else -np.inf
    LA, LB = lse(a.ln_posterior), lse(b.ln_posterior)
    print(f"\n{bank}: rows prod {len(a)} gpu {len(b)} shared {both.sum()} only-prod {only_a.sum()} only-gpu {only_b.sum()}")
    print(f"  logsumexp ln_posterior: prod {LA:.5f} gpu {LB:.5f} diff {LB - LA:+.5f}")
    print(f"  shared rows: prod {lse(m.ln_posterior_a[both]):.5f} gpu {lse(m.ln_posterior_b[both]):.5f}")
    print(f"  only-prod rows: {lse(m.ln_posterior_a[only_a]):.5f}; only-gpu rows: {lse(m.ln_posterior_b[only_b]):.5f}")
    print(f"  bestfit_lnlike threshold (min kept): prod {a.bestfit_lnlike.min():.4f} gpu {b.bestfit_lnlike.min():.4f}")
    s = m[both]
    w = np.exp(s.ln_posterior_a - s.ln_posterior_a.max()); w /= w.sum()
    for c in ("ln_posterior", "lnl_marginalized", "bestfit_lnlike", "d_h_1Mpc", "h_h_1Mpc"):
        d = s[f"{c}_b"] - s[f"{c}_a"]
        rel = d / s[f"{c}_a"].abs().clip(lower=1e-300)
        print(f"  {c:17s} gpu-prod: weighted mean {np.sum(w * d):+.3e}  median {d.median():+.3e}  "
              f"p1/p99 {d.quantile(.01):+.3e}/{d.quantile(.99):+.3e}  max|d| {d.abs().max():.3e}  "
              f"median|rel| {rel.abs().median():.2e}")
    # the weighted-mean ln_posterior shift on shared rows ~ its ln Z contribution
    top = s.loc[(s.ln_posterior_b - s.ln_posterior_a).abs().nlargest(5).index,
                ["i", "e", "o", "ln_posterior_a", "ln_posterior_b", "bestfit_lnlike_a", "bestfit_lnlike_b",
                 "h_h_1Mpc_a", "h_h_1Mpc_b"]]
    print("  largest |d ln_posterior| rows:\n" + top.to_string())
    ca = json.load(open(A / "banks" / bank / "intrinsic_sample_processor_cache.json"))
    cb = json.load(open(B / "banks" / bank / "intrinsic_sample_processor_cache.json"))
    k = [x for x in ca if x in cb]
    dd = np.array([cb[x] - ca[x] for x in k])
    print(f"  dt_linfree gpu-prod over {len(k)} templates: max|d| {np.abs(dd).max():.3e} s, median|d| {np.median(np.abs(dd)):.3e} s")
