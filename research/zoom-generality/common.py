"""Shared definitions of the zoom-generality experiment (design.md)."""

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "research" / "zoom-generality"
PRIOR_KWARGS = {"mchirp_range": (10.0, 20.0), "q_min": 0.2, "q_max": 1.0, "f_ref": 50.0}
SAMPLED = [
    "mchirp",
    "lnq",
    "chieff",
    "cumchidiff",
    "costheta_jn",
    "phi_jl_hat",
    "phi12",
    "cums1r_s1z",
    "cums2r_s2z",
]
ALIGNED = ["mchirp", "lnq", "chieff", "cumchidiff", "costheta_jn"]
C3 = ("mchirp", "lnq", "chieff")
C7 = C3 + ("cumchidiff", "cums1r_s1z", "cums2r_s2z", "abs_costheta_jn")
C9 = C7 + ("phi_jl_hat", "phi12")
CONFIGS = {"C3": C3, "C7": C7, "C9": C9}

# Synthetic likelihood factors: (column, centre, width); "abs_costheta_jn" uses
# |costheta_jn|, and PERIODIC columns use the periodic difference
LIKELIHOOD = [
    ("mchirp", 14.0, 0.3),
    ("lnq", -0.5, 0.15),
    ("chieff", 0.2, 0.05),
    ("cumchidiff", 0.3, 0.12),
    ("cums1r_s1z", 0.8, 0.12),
    ("cums2r_s2z", 0.5, 0.2),
    ("abs_costheta_jn", 0.85, 0.12),
    ("phi_jl_hat", 0.2, 0.8),
    ("phi12", 3.5, 1.0),
]
PERIODIC = ("phi_jl_hat", "phi12")


def ln_likelihood(df, n_factors: int) -> np.ndarray:
    """ln L of design.md "Synthetic likelihood" with its first `n_factors` factors
    (3: posterior P0, 9: posterior P1)."""
    out = np.zeros(len(df))
    for name, centre, width in LIKELIHOOD[:n_factors]:
        if name == "abs_costheta_jn":
            d = np.abs(df["costheta_jn"].to_numpy(float)) - centre
        elif name in PERIODIC:
            d = (df[name].to_numpy(float) - centre + np.pi) % (2 * np.pi) - np.pi
        else:
            d = df[name].to_numpy(float) - centre
        out -= 0.5 * (d / width) ** 2
    return out


def n_eff(log_w: np.ndarray) -> float:
    """Effective sample size (sum w)^2 / sum w^2 of weights given as logs."""
    w = np.exp(log_w - np.max(log_w))
    return float(w.sum() ** 2 / np.sum(w**2))


def weighted_ks(x, w, y):
    """Largest difference between the weighted empirical CDF of `x` and the empirical
    CDF of `y`."""
    order = np.argsort(x)
    x, w = x[order], w[order] / w.sum()
    grid = np.sort(np.concatenate([x, y]))
    cdf_x = np.concatenate([[0.0], np.cumsum(w)])[
        np.searchsorted(x, grid, side="right")
    ]
    cdf_y = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def ks_threshold(n, m, alpha=1e-4):
    """c(alpha) sqrt((n + m) / (n m)), c(alpha) = sqrt(-ln(alpha / 2) / 2)."""
    return float(np.sqrt(-0.5 * np.log(alpha / 2)) * np.sqrt((n + m) / (n * m)))


def reference_draws(n=400_000, seed=3):
    """Draws of IntrinsicIASPrior with the experiment's prior (design.md)."""
    from cogwheel.gw_prior import IntrinsicIASPrior

    prior = IntrinsicIASPrior(
        mchirp_range=PRIOR_KWARGS["mchirp_range"],
        q_min=PRIOR_KWARGS["q_min"],
        f_ref=PRIOR_KWARGS["f_ref"],
    )
    return prior.generate_random_samples(n, seed=seed)
