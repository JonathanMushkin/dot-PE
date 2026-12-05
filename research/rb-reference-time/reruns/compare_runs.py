#!/usr/bin/env python
"""E4 measures: max best fit, ln Z, n_eff and marginal JS of two runs (design.md).

The JS divergence and its bootstrap floor are copied from `research/acceptance/compare.py`
(branch gpu-v2): 50 bins over the pooled 0.5-99.5 percentile range, floor = median JS over 20
bootstrap pairs of the reference run.

Usage: python compare_runs.py REF_RUNDIR OTHER_RUNDIR [--ess N] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = ["mchirp", "lnq", "chieff", "d_luminosity", "costheta_jn"]
N_BINS, N_BOOT = 50, 20


def _hist(x, edges):
    h, _ = np.histogram(x, bins=edges)
    tot = h.sum()
    return h / tot if tot > 0 else None


def js_bits(p, q) -> float:
    """Jensen-Shannon divergence of two histograms, in bits."""
    if p is None or q is None:
        return np.nan
    m = 0.5 * (p + q)

    def kl(a, b):
        ok = a > 0
        return np.sum(a[ok] * np.log2(a[ok] / b[ok]))

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def js_pair(xa, xb) -> tuple[float, float]:
    """JS [bits] of two sample sets and its floor (median over N_BOOT bootstrap pairs of A)."""
    xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
    lo, hi = np.percentile(np.r_[xa, xb], [0.5, 99.5])
    if not hi > lo:
        return 0.0, 0.0
    e = np.linspace(lo, hi, N_BINS + 1)
    js = js_bits(_hist(xa, e), _hist(xb, e))
    rng = np.random.default_rng(0)
    floor = np.median([js_bits(_hist(rng.choice(xa, len(xa)), e),
                               _hist(rng.choice(xa, len(xa)), e))
                       for _ in range(N_BOOT)])  # fmt: skip
    return js, float(floor)


def floor_ess(xa, xb, n_ess: int) -> float:
    """Median JS [bits] between 20 pairs of independent draws of `n_ess` rows of A, on the
    same bins as `js_pair(xa, xb)`."""
    xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
    lo, hi = np.percentile(np.r_[xa, xb], [0.5, 99.5])
    if not hi > lo:
        return 0.0
    e = np.linspace(lo, hi, N_BINS + 1)
    rng = np.random.default_rng(1)
    return float(np.median([js_bits(_hist(rng.choice(xa, n_ess), e),
                                    _hist(rng.choice(xa, n_ess), e))
                            for _ in range(N_BOOT)]))  # fmt: skip


def summary(rd: Path) -> dict:
    f = rd / "summary_results.json"
    return json.loads(f.read_text()) if f.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--ess", type=int, help="n_ess for floor_ess (draws from REF)")
    a = ap.parse_args()
    sa, sb = (pd.read_feather(x / "samples.feather") for x in (a.ref, a.other))
    ra, rb = summary(a.ref), summary(a.other)
    res = {
        "ref": str(a.ref),
        "other": str(a.other),
        "n_ref": len(sa),
        "n_other": len(sb),
    }
    for tag, s, r in (("ref", sa, ra), ("other", sb, rb)):
        for col in ("bestfit_lnlike", "lnl"):
            if col in s:
                res[f"max_{col}_{tag}"] = float(s[col].max())
        for k in ("ln_evidence", "n_effective_i", "n_effective_e"):
            if k in r:
                res[f"{k}_{tag}"] = float(r[k])
    if "ln_evidence_ref" in res and "ln_evidence_other" in res:
        res["d_ln_evidence"] = res["ln_evidence_other"] - res["ln_evidence_ref"]
    for c in PARAMS:
        if c in sa and c in sb:
            js, floor = js_pair(sa[c].to_numpy(float), sb[c].to_numpy(float))
            res[f"js_{c}"], res[f"js_floor_{c}"] = js, floor
            if a.ess:
                fe = floor_ess(sa[c].to_numpy(float), sb[c].to_numpy(float), a.ess)
                res[f"js_floor_ess_{c}"] = fe
                res[f"js_within_2_floor_ess_{c}"] = bool(js <= 2 * fe)
    print(json.dumps(res, indent=1))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
