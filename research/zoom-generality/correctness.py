"""Correctness of the prior weights for 14 coordinate configurations (design.md
"Correctness / Weights"). Writes OUT/correctness.json."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALIGNED,
    C3,
    C7,
    C9,
    OUT,
    PRIOR_KWARGS,
    SAMPLED,
    ks_threshold,  # noqa: E402
    n_eff,
    reference_draws,
    weighted_ks,
)

from dot_pe.zoom import ConditionalPriorSampler, Zoomer, draw_from_zoomer  # noqa: E402

SEED = 11
N = 20_000
CONFIGS = [("C3", C3, {}), ("C7", C7, {}), ("C9", C9, {})]
for extra in [
    "cumchidiff",
    "cums1r_s1z",
    "cums2r_s2z",
    "costheta_jn",
    "abs_costheta_jn",
    "phi_jl_hat",
    "phi12",
]:
    CONFIGS.append((f"C3+{extra}", C3 + (extra,), {}))
CONFIGS += [
    ("(mchirp, lnq)", ("mchirp", "lnq"), {}),
    ("(cumchidiff, phi12)", ("cumchidiff", "phi12"), {}),
    (
        "aligned-spin C3+cumchidiff+abs_costheta_jn",
        C3 + ("cumchidiff", "abs_costheta_jn"),
        {"aligned_spin": True},
    ),
    ("q_max 0.5, C7", C7, {"q_max": 0.5}),
]


def hand_set_zoomer(cond, params):
    """Broad Gaussian of design.md: mean at 0.3 of each range (offset 0 for a periodic
    coordinate), standard deviation 0.35 of the range, correlation 0.3^|i-j|."""
    ranges = [cond.coordinate_range(p) for p in params]
    mean = np.array(
        [
            0.0 if p in cond.periodic_zoom_params else lo + 0.3 * (hi - lo)
            for p, (lo, hi) in zip(params, ranges)
        ]
    )
    sd = np.array([0.35 * (hi - lo) for lo, hi in ranges])
    idx = np.arange(len(params))
    corr = 0.3 ** np.abs(idx[:, None] - idx[None, :])
    zoomer = Zoomer(engine_seed=SEED, params=params)
    zoomer.mean, zoomer.cov = mean, corr * np.outer(sd, sd)
    zoomer.distribution = stats.multivariate_normal(mean=zoomer.mean, cov=zoomer.cov)
    return zoomer


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = reference_draws()
    rows = []
    for label, params, options in CONFIGS:
        q_max = options.get("q_max", 1.0)
        aligned = options.get("aligned_spin", False)
        ref = (
            reference[reference["lnq"] <= np.log(q_max) + 1e-12]
            if q_max < 1
            else reference
        )
        columns = ALIGNED if aligned else SAMPLED
        offsets = {p: 1.0 for p in params if p in ("phi_jl_hat", "phi12")}
        cond = ConditionalPriorSampler(
            **{**PRIOR_KWARGS, "q_max": q_max},
            aligned_spin=aligned,
            seed=SEED,
            zoom_params=params,
            angle_offsets=offsets,
        )
        zoomer = hand_set_zoomer(cond, params)
        df = draw_from_zoomer(zoomer, cond, None, N, seed=SEED)
        lw = df["log_prior_weights"].to_numpy()
        w = np.exp(lw - lw.max())
        n = n_eff(lw)
        ratios = {
            c: weighted_ks(df[c].to_numpy(float), w, ref[c].to_numpy(float))
            / ks_threshold(n, len(ref))
            for c in columns
        }
        pw = np.exp(lw)
        mean, se = float(pw.mean()), float(pw.std() / np.sqrt(len(pw)))
        rows.append(
            {
                "configuration": label,
                "params": list(params),
                "n_reference": len(ref),
                "n_eff_prior_weights": n,
                "ks_ratio": ratios,
                "max_ks_ratio": max(ratios.values()),
                "max_ks_parameter": max(ratios, key=ratios.get),
                "mean_prior_weight": mean,
                "se_prior_weight": se,
                "pass": bool(max(ratios.values()) < 1 and abs(mean - 1) < 4 * se),
            }
        )
        print(
            rows[-1]["configuration"],
            rows[-1]["max_ks_ratio"],
            mean,
            se,
            rows[-1]["pass"],
            flush=True,
        )
    (OUT / "correctness.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
