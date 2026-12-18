"""Zoomer Gaussians over more IntrinsicIASPrior coordinates than (mchirp, lnq, chieff).

A bank drawn by `draw_from_zoomer` and weighted by exp(`log_prior_weights`) must reproduce
the IntrinsicIASPrior in every sampled coordinate, whatever coordinates the Gaussian
covers, including the folded |costheta_jn| and Gaussians truncated near the bounds.
"""

import json

import numpy as np
import pytest
from cogwheel.gw_prior import IntrinsicIASPrior
from scipy import stats

from dot_pe.zoom import (
    DEFAULT_ZOOM_PARAMS,
    ConditionalPriorSampler,
    Zoomer,
    draw_from_zoomer,
    ensure_sampled_columns,
    fit_zoomer,
    prior_weight_diagnostics,
)

PRIOR_KWARGS = {"mchirp_range": (10.0, 20.0), "q_min": 0.2, "q_max": 1.0, "f_ref": 50.0}
SAMPLED = ["mchirp", "lnq", "chieff", "cumchidiff", "costheta_jn", "phi_jl_hat", "phi12",
           "cums1r_s1z", "cums2r_s2z"]  # fmt: skip
EXTENDED = ("mchirp", "lnq", "chieff", "cumchidiff", "cums1r_s1z", "cums2r_s2z",
            "abs_costheta_jn")  # fmt: skip
SIGNED = ("mchirp", "lnq", "chieff", "cumchidiff", "costheta_jn")
N_BANK = 20_000


# ── Helpers ──


@pytest.fixture(scope="module")
def prior_samples():
    """Draws of the target prior (sampled and standard parameters)."""
    prior = IntrinsicIASPrior(
        mchirp_range=PRIOR_KWARGS["mchirp_range"], q_min=PRIOR_KWARGS["q_min"],
        f_ref=PRIOR_KWARGS["f_ref"],
    )  # fmt: skip
    return prior.generate_random_samples(N_BANK, seed=3)


def weighted_ks(x, w, y):
    """Two-sample Kolmogorov-Smirnov statistic between weighted `x` and unweighted `y`,
    and the effective sample size of the weights."""
    order = np.argsort(x)
    x, w = x[order], w[order] / w.sum()
    grid = np.sort(np.concatenate([x, y]))
    cdf_x = np.concatenate([[0.0], np.cumsum(w)])[np.searchsorted(x, grid, side="right")]
    cdf_y = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    n_eff = 1.0 / np.sum(w**2)
    return float(np.max(np.abs(cdf_x - cdf_y))), float(n_eff)


def ks_threshold(n1, n2, alpha=1e-3):
    """Two-sample KS critical value (asymptotic)."""
    c = np.sqrt(-0.5 * np.log(alpha / 2))
    return c * np.sqrt((n1 + n2) / (n1 * n2))


def bank(prior_samples, params, select=None, n_sig=2.5, seed=1):
    """Fit a Zoomer over `params` on (a selection of) prior draws and draw a bank."""
    fit_df = prior_samples if select is None else prior_samples[select(prior_samples)]
    fit_df = fit_df.iloc[:3000].reset_index(drop=True)
    zoomer, cond, bounds = fit_zoomer(
        fit_df, np.ones(len(fit_df)), PRIOR_KWARGS, seed=seed, n_sig=n_sig, params=params
    )
    return draw_from_zoomer(zoomer, cond, bounds, N_BANK, seed=seed), zoomer


# ── Tests ──


@pytest.mark.parametrize("params", [DEFAULT_ZOOM_PARAMS, EXTENDED, SIGNED],
                         ids=["default", "extended", "signed_costheta"])  # fmt: skip
def test_weighted_bank_reproduces_prior(prior_samples, params):
    """Weighted marginals of every sampled coordinate match the prior draws (KS)."""
    df, _ = bank(prior_samples, params)
    w = np.exp(df["log_prior_weights"].to_numpy() - df["log_prior_weights"].max())
    for col in SAMPLED:
        d, n_eff = weighted_ks(df[col].to_numpy(float), w, prior_samples[col].to_numpy(float))
        assert d < ks_threshold(n_eff, len(prior_samples)), (col, d, n_eff)


@pytest.mark.parametrize("params", [EXTENDED, SIGNED], ids=["extended", "signed_costheta"])
def test_weights_normalized_near_bounds(params):
    """A Gaussian centred near the bounds (|costheta_jn| 0.9, cumchidiff 0.05, cums1r_s1z
    0.95) loses a sizeable part of its probability outside them. Its widths (0.3 in the
    unit-range coordinates, a third of the range in mchirp, lnq, chieff) keep the whole
    prior box covered, so the mean weight exp(log_prior_weights) must be 1, the prior and
    the truncation-normalized proposal (with the factor 1/2 of a folded sign) being
    normalized densities."""
    cond = ConditionalPriorSampler(**PRIOR_KWARGS, seed=2, zoom_params=params)
    centre = {"mchirp": 15.0, "lnq": np.log(0.2) / 2, "chieff": 0.0, "cumchidiff": 0.05,
              "cums1r_s1z": 0.95, "cums2r_s2z": 0.5, "abs_costheta_jn": 0.9,
              "costheta_jn": 0.9}  # fmt: skip
    width = {"mchirp": 10.0 / 3, "lnq": -np.log(0.2) / 3, "chieff": 2.0 / 3}
    zoomer = Zoomer(engine_seed=2, params=params)
    zoomer.mean = np.array([centre[p] for p in params])
    zoomer.cov = np.diag([width.get(p, 0.3 if p != "costheta_jn" else 0.6) ** 2 for p in params])
    zoomer.distribution = stats.multivariate_normal(mean=zoomer.mean, cov=zoomer.cov)
    bounds = {i: cond.coordinate_range(p) for i, p in enumerate(params)}
    df = draw_from_zoomer(zoomer, cond, bounds, N_BANK, seed=2)
    w = np.exp(df["log_prior_weights"].to_numpy())
    mean, err = w.mean(), w.std() / np.sqrt(len(w))
    assert abs(mean - 1.0) < 5 * err, (mean, err)
    inside = zoomer._compute_bounded_cdf(zoomer._normalize_bounds(bounds, len(params)))
    assert inside < 0.6  # the test does exercise the truncation


def test_folded_sign(prior_samples):
    """abs_costheta_jn: |costheta_jn| from the Gaussian, sign + or - with probability 1/2."""
    df, _ = bank(prior_samples, EXTENDED)
    c = df["costheta_jn"].to_numpy()
    frac_neg = np.mean(c < 0)
    assert abs(frac_neg - 0.5) < 4 * np.sqrt(0.25 / len(c)), frac_neg
    assert np.all(np.abs(c) <= 1.0)


def test_default_is_three_dimensional(prior_samples):
    """Default coordinates are (mchirp, lnq, chieff) with the prior bounds of before."""
    zoomer, cond, bounds = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0
    )
    assert zoomer.params == DEFAULT_ZOOM_PARAMS == cond.zoom_params
    assert bounds == {0: (10.0, 20.0), 1: (float(np.log(0.2)), 0.0), 2: (-1.0, 1.0)}
    assert cond.remaining_sampled_params == [
        "cumchidiff", "costheta_jn", "phi_jl_hat", "phi12", "cums1r_s1z", "cums2r_s2z"
    ]  # fmt: skip


def test_serialization(tmp_path, prior_samples):
    """Zoomer and ConditionalPriorSampler JSON record the coordinates; old 3-D JSON
    (without them) loads as the default."""
    zoomer, cond, _ = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0, params=EXTENDED
    )
    zoomer.to_json(tmp_path / "z.json")
    cond.to_json(tmp_path / "c.json")
    z2 = Zoomer.from_json(tmp_path / "z.json")
    c2 = ConditionalPriorSampler.from_json(tmp_path / "c.json")
    assert z2.params == EXTENDED and c2.zoom_params == EXTENDED
    np.testing.assert_allclose(z2.mean, zoomer.mean)

    old = json.loads((tmp_path / "z.json").read_text())
    old.pop("params")
    old["mean"], old["cov"] = old["mean"][:3], [r[:3] for r in old["cov"][:3]]
    (tmp_path / "old_z.json").write_text(json.dumps(old))
    oldc = json.loads((tmp_path / "c.json").read_text())
    oldc.pop("zoom_params")
    (tmp_path / "old_c.json").write_text(json.dumps(oldc))
    z3 = Zoomer.from_json(tmp_path / "old_z.json")
    c3 = ConditionalPriorSampler.from_json(tmp_path / "old_c.json")
    assert z3.params is None and c3.zoom_params == DEFAULT_ZOOM_PARAMS
    bounds = {0: (10.0, 20.0), 1: (np.log(0.2), 0.0), 2: (-1.0, 1.0)}
    df = draw_from_zoomer(z3, c3, bounds, 50, seed=0)
    assert np.all(np.isfinite(df["log_prior_weights"]))


def test_ensure_sampled_columns(prior_samples):
    """Sampled coordinates missing from a frame of standard parameters are recovered."""
    cond = ConditionalPriorSampler(**PRIOR_KWARGS)
    cols = ["costheta_jn", "phi_jl_hat", "cums1r_s1z", "cums2r_s2z", "cumchidiff"]
    full = prior_samples.iloc[:200].reset_index(drop=True)
    stripped = full.drop(columns=cols)
    out = ensure_sampled_columns(stripped, cond, cols)
    for c in cols:
        np.testing.assert_allclose(out[c].to_numpy(), full[c].to_numpy(), atol=1e-8)
    assert set(stripped.columns).isdisjoint(cols)  # input not modified


def test_coordinate_validation():
    """Unsupported, missing, duplicate and aligned-spin-incompatible coordinates raise."""
    for bad in [("mchirp", "lnq", "chieff", "phi_jl_hat"), ("mchirp", "lnq"),
                ("mchirp", "lnq", "chieff", "costheta_jn", "abs_costheta_jn")]:  # fmt: skip
        with pytest.raises(ValueError):
            ConditionalPriorSampler(**PRIOR_KWARGS, zoom_params=bad)
    with pytest.raises(ValueError):
        ConditionalPriorSampler(**PRIOR_KWARGS, aligned_spin=True, zoom_params=EXTENDED)


def test_zoomer_conditional_sampler_mismatch(prior_samples):
    """A Zoomer and a conditional sampler with different coordinates are refused."""
    zoomer, _, bounds = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0, params=EXTENDED
    )
    with pytest.raises(ValueError):
        draw_from_zoomer(zoomer, ConditionalPriorSampler(**PRIOR_KWARGS), bounds, 10, seed=0)


def test_prior_weight_diagnostics():
    """Equal weights have efficiency 1; one dominant weight has efficiency near 1/n."""
    d = prior_weight_diagnostics(np.zeros(100))
    assert d["efficiency"] == pytest.approx(1.0) and d["max_weight_fraction"] == pytest.approx(0.01)
    lw = np.zeros(100)
    lw[0] = 50.0
    assert prior_weight_diagnostics(lw)["efficiency"] < 0.02
