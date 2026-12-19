"""Zoomer Gaussians over any set of IntrinsicIASPrior coordinates.

A bank drawn by `draw_from_zoomer` and weighted by exp(`log_prior_weights`) must
reproduce the target prior in every sampled coordinate, whatever coordinates the
Gaussian covers: subsets without mchirp, lnq, chieff, the folded |costheta_jn|, periodic
angles (rotated by their centre angle), aligned-spin mode, q_max < 1, and Gaussians
truncated near the bounds.
"""

import json
import warnings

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
    prior_kwargs_from_bank_config,
    prior_weight_diagnostics,
)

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
EXTENDED = (
    "mchirp",
    "lnq",
    "chieff",
    "cumchidiff",
    "cums1r_s1z",
    "cums2r_s2z",
    "abs_costheta_jn",
)
ALL = EXTENDED + ("phi_jl_hat", "phi12")
SIGNED = ("mchirp", "lnq", "chieff", "cumchidiff", "costheta_jn")
N_BANK = 20_000


# ── Helpers ──


@pytest.fixture(scope="module")
def prior_samples():
    """Draws of the target prior (sampled and standard parameters)."""
    prior = IntrinsicIASPrior(
        mchirp_range=PRIOR_KWARGS["mchirp_range"],
        q_min=PRIOR_KWARGS["q_min"],
        f_ref=PRIOR_KWARGS["f_ref"],
    )
    return prior.generate_random_samples(N_BANK, seed=3)


def weighted_ks(x, w, y):
    """Two-sample Kolmogorov-Smirnov statistic between weighted `x` and unweighted `y`,
    and the effective sample size of the weights."""
    order = np.argsort(x)
    x, w = x[order], w[order] / w.sum()
    grid = np.sort(np.concatenate([x, y]))
    cdf_x = np.concatenate([[0.0], np.cumsum(w)])[
        np.searchsorted(x, grid, side="right")
    ]
    cdf_y = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    n_eff = 1.0 / np.sum(w**2)
    return float(np.max(np.abs(cdf_x - cdf_y))), float(n_eff)


def ks_threshold(n1, n2, alpha=1e-3):
    """Two-sample KS critical value (asymptotic)."""
    c = np.sqrt(-0.5 * np.log(alpha / 2))
    return c * np.sqrt((n1 + n2) / (n1 * n2))


def assert_reproduces(df, reference, columns):
    """The prior-weighted bank `df` matches `reference` draws in every column (KS)."""
    w = np.exp(df["log_prior_weights"].to_numpy() - df["log_prior_weights"].max())
    for col in columns:
        d, n_eff = weighted_ks(
            df[col].to_numpy(float), w, reference[col].to_numpy(float)
        )
        assert d < ks_threshold(n_eff, len(reference)), (col, d, n_eff)


def bank(prior_samples, params, prior_kwargs=PRIOR_KWARGS, aligned_spin=False, seed=1):
    """Fit a Zoomer over `params` on prior draws and draw a bank."""
    fit_df = prior_samples.iloc[:3000].reset_index(drop=True)
    zoomer, cond, bounds = fit_zoomer(
        fit_df,
        np.ones(len(fit_df)),
        prior_kwargs,
        seed=seed,
        zoom_params=params,
        aligned_spin=aligned_spin,
    )
    return draw_from_zoomer(zoomer, cond, bounds, N_BANK, seed=seed), zoomer, cond


# ── Correctness of the weights ──


@pytest.mark.parametrize(
    "params",
    [
        DEFAULT_ZOOM_PARAMS,
        EXTENDED,
        SIGNED,
        ALL,
        ("mchirp", "lnq"),
        ("cumchidiff", "phi12"),
    ],
    ids=["default", "extended", "signed_costheta", "all", "masses_only", "no_masses"],
)
def test_weighted_bank_reproduces_prior(prior_samples, params):
    """Weighted marginals of every sampled coordinate match the prior draws (KS)."""
    df, _, _ = bank(prior_samples, params)
    assert_reproduces(df, prior_samples, SAMPLED)


def test_aligned_spin_extra_coordinates(prior_samples):
    """Aligned-spin mode with cumchidiff and the folded inclination in the Gaussian."""
    params = ("mchirp", "lnq", "chieff", "cumchidiff", "abs_costheta_jn")
    df, _, _ = bank(prior_samples, params, aligned_spin=True)
    assert_reproduces(df, prior_samples, ALIGNED)
    assert np.all(df[["s1x_n", "s1y_n", "s2x_n", "s2y_n"]].to_numpy() == 0.0)


def test_q_max_below_one(prior_samples):
    """q_max 0.5: the target is the IAS prior truncated to lnq <= ln 0.5."""
    prior_kwargs = {**PRIOR_KWARGS, "q_max": 0.5}
    reference = prior_samples[prior_samples["lnq"] <= np.log(0.5)]
    df, _, _ = bank(reference, EXTENDED, prior_kwargs=prior_kwargs)
    assert df["lnq"].max() <= np.log(0.5)
    assert_reproduces(df, reference, SAMPLED)


@pytest.mark.parametrize(
    "params", [EXTENDED, SIGNED, ALL], ids=["extended", "signed_costheta", "all"]
)
def test_weights_normalized_near_bounds(params):
    """A Gaussian centred near the bounds (|costheta_jn| 0.9, cumchidiff 0.05,
    cums1r_s1z 0.95, phi12 offset 2.5 of 3.14) loses a sizeable part of its probability
    outside them.
    Its widths (0.3 in the unit-range coordinates, 2 rad in the angles, a third of the
    range in mchirp, lnq, chieff) keep the whole prior box covered, so the mean weight
    exp(log_prior_weights) must be 1, the prior and the truncation-normalized proposal
    being normalized densities."""
    offsets = {p: 6.0 for p in params if p in ("phi_jl_hat", "phi12")}
    cond = ConditionalPriorSampler(
        **PRIOR_KWARGS, seed=2, zoom_params=params, angle_offsets=offsets
    )
    centre = {
        "mchirp": 15.0,
        "lnq": np.log(0.2) / 2,
        "chieff": 0.0,
        "cumchidiff": 0.05,
        "cums1r_s1z": 0.95,
        "cums2r_s2z": 0.5,
        "abs_costheta_jn": 0.9,
        "costheta_jn": 0.9,
        "phi_jl_hat": 0.0,
        "phi12": 2.5,
    }
    width = {
        "mchirp": 10.0 / 3,
        "lnq": -np.log(0.2) / 3,
        "chieff": 2.0 / 3,
        "costheta_jn": 0.6,
        "phi_jl_hat": 2.0,
        "phi12": 2.0,
    }
    zoomer = Zoomer(engine_seed=2, params=params)
    zoomer.mean = np.array([centre[p] for p in params])
    zoomer.cov = np.diag([width.get(p, 0.3) ** 2 for p in params])
    zoomer.distribution = stats.multivariate_normal(mean=zoomer.mean, cov=zoomer.cov)
    df = draw_from_zoomer(zoomer, cond, None, N_BANK, seed=2)
    w = np.exp(df["log_prior_weights"].to_numpy())
    mean, err = w.mean(), w.std() / np.sqrt(len(w))
    assert abs(mean - 1.0) < 5 * err, (mean, err)
    inside = zoomer._compute_bounded_cdf(
        zoomer._normalize_bounds(cond.coordinate_bounds(), len(params))
    )
    assert inside < 0.6  # the test does exercise the truncation


# ── Coordinates ──


def test_folded_sign(prior_samples):
    """abs_costheta_jn: |costheta_jn| from the Gaussian, sign + or - with probability
    1/2;
    with seed None the signs are not fixed."""
    df, zoomer, cond = bank(prior_samples, EXTENDED)
    c = df["costheta_jn"].to_numpy()
    frac_neg = np.mean(c < 0)
    assert abs(frac_neg - 0.5) < 4 * np.sqrt(0.25 / len(c)), frac_neg
    assert np.all(np.abs(c) <= 1.0)
    a = draw_from_zoomer(zoomer, cond, None, 200, seed=None)["costheta_jn"]
    b = draw_from_zoomer(zoomer, cond, None, 200, seed=None)["costheta_jn"]
    assert not np.array_equal(np.sign(a), np.sign(b))


def test_periodic_angle_across_seam(prior_samples):
    """A posterior in phi12 centred on the 0 / 2 pi seam: the centre angle is the
    circular mean, the Gaussian is narrow (not split over the range), the drawn angles
    stay in [0, 2 pi), and the weighted bank still reproduces the prior."""
    df = prior_samples.iloc[:3000].reset_index(drop=True)
    phi = df["phi12"].to_numpy()
    distance = np.minimum(phi, 2 * np.pi - phi)
    weights = np.exp(-0.5 * (distance / 0.4) ** 2)
    params = ("mchirp", "lnq", "chieff", "phi12")
    zoomer, cond, bounds = fit_zoomer(
        df, weights, PRIOR_KWARGS, seed=4, zoom_params=params
    )
    mu = cond.angle_offsets["phi12"]
    assert min(mu, 2 * np.pi - mu) < 0.1, mu
    assert bounds[3] == (-np.pi, np.pi)
    assert np.sqrt(zoomer.cov[3, 3]) < 0.6
    out = draw_from_zoomer(zoomer, cond, bounds, N_BANK, seed=4)
    assert out["phi12"].between(0, 2 * np.pi).all()
    assert_reproduces(out, prior_samples, ["phi12", "phi_jl_hat"])


def test_default_is_three_dimensional(prior_samples):
    """Default coordinates are (mchirp, lnq, chieff) with the prior bounds of before,
    and
    the uniform draws keep their column order."""
    zoomer, cond, bounds = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0
    )
    assert zoomer.params == DEFAULT_ZOOM_PARAMS == cond.zoom_params
    assert bounds == {0: (10.0, 20.0), 1: (float(np.log(0.2)), 0.0), 2: (-1.0, 1.0)}
    assert cond.remaining_sampled_params == [
        "cumchidiff",
        "costheta_jn",
        "phi_jl_hat",
        "phi12",
        "cums1r_s1z",
        "cums2r_s2z",
    ]


def test_sample_with_other_coordinates():
    """`sample` takes Zoomer coordinates other than mchirp, lnq, chieff by keyword."""
    cond = ConditionalPriorSampler(
        **PRIOR_KWARGS, seed=0, zoom_params=("mchirp", "phi12")
    )
    df = cond.sample(50, mchirp=12.0, phi12=1.0)
    assert len(df) == 50 and {"m1", "m2", "iota"} <= set(df.columns)
    with pytest.raises(ValueError):
        cond.sample(50, mchirp=12.0)


def test_coordinate_validation():
    """Unknown, empty, duplicate and aligned-spin-incompatible coordinates raise."""
    for bad in [("mchirp", "foo"), (), ("mchirp", "costheta_jn", "abs_costheta_jn")]:
        with pytest.raises(ValueError):
            ConditionalPriorSampler(**PRIOR_KWARGS, zoom_params=bad)
    with pytest.raises(TypeError):
        ConditionalPriorSampler(**PRIOR_KWARGS, zoom_params="mchirp")
    for bad in [EXTENDED, ("mchirp", "phi12")]:
        with pytest.raises(ValueError):
            ConditionalPriorSampler(**PRIOR_KWARGS, aligned_spin=True, zoom_params=bad)
    with pytest.raises(ValueError):
        ConditionalPriorSampler(**PRIOR_KWARGS, angle_offsets={"mchirp": 1.0})


def test_zoomer_conditional_sampler_mismatch(prior_samples):
    """A Zoomer and a conditional sampler with different coordinates are refused."""
    zoomer, _, bounds = fit_zoomer(
        prior_samples.iloc[:500],
        np.ones(500),
        PRIOR_KWARGS,
        seed=0,
        zoom_params=EXTENDED,
    )
    with pytest.raises(ValueError):
        draw_from_zoomer(
            zoomer, ConditionalPriorSampler(**PRIOR_KWARGS), bounds, 10, seed=0
        )


def test_zero_spread_coordinate(prior_samples):
    """A coordinate without spread (in-plane spins of an aligned-spin bank) raises."""
    df = prior_samples.iloc[:500].reset_index(drop=True).copy()
    df["cums1r_s1z"] = 0.0
    with pytest.raises(ValueError, match="spread"):
        fit_zoomer(
            df,
            np.ones(500),
            PRIOR_KWARGS,
            seed=0,
            zoom_params=DEFAULT_ZOOM_PARAMS + ("cums1r_s1z",),
        )


# ── Bounds, fit and sampler robustness ──


def test_bounds_must_equal_prior_ranges(prior_samples):
    """None gives the prior ranges; narrower, wider or missing bounds raise."""
    zoomer, cond, bounds = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0
    )
    a = draw_from_zoomer(zoomer, cond, bounds, 100, seed=0)
    b = draw_from_zoomer(zoomer, cond, None, 100, seed=0)
    np.testing.assert_array_equal(a["mchirp"], b["mchirp"])
    for bad in [
        {**bounds, 1: (np.log(0.2), np.log(0.5))},
        {**bounds, 0: (5.0, 25.0)},
        {0: bounds[0], 1: bounds[1]},
    ]:
        with pytest.raises(ValueError):
            draw_from_zoomer(zoomer, cond, bad, 100, seed=0)


def test_sampler_stops_when_bounds_hold_no_probability():
    """A Gaussian almost entirely outside the bounds raises instead of looping."""
    zoomer = Zoomer(engine_seed=0)
    zoomer.mean, zoomer.cov = np.array([10.0, 10.0]), np.eye(2) * 0.01
    zoomer.distribution = stats.multivariate_normal(mean=zoomer.mean, cov=zoomer.cov)
    with pytest.raises(RuntimeError):
        zoomer.sample(100, bounds={0: (0.0, 1.0), 1: (0.0, 1.0)})


def test_fit_effective_sample_size():
    """Too few effective samples raise; few warn."""
    x = np.random.default_rng(0).normal(size=(100, 3))
    w = np.zeros(100)
    w[:3] = 1.0
    with pytest.raises(ValueError, match="Effective sample size"):
        Zoomer().fit(x, w)
    w[:10] = 1.0
    with pytest.warns(UserWarning, match="Effective sample size"):
        Zoomer().fit(x, w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Zoomer().fit(x)


# ── Serialization, helpers, CLI configuration ──


def test_serialization(tmp_path, prior_samples):
    """Zoomer and ConditionalPriorSampler JSON record the coordinates and angle offsets;
    old 3-D JSON (without them) loads as the default."""
    zoomer, cond, _ = fit_zoomer(
        prior_samples.iloc[:500], np.ones(500), PRIOR_KWARGS, seed=0, zoom_params=ALL
    )
    zoomer.to_json(tmp_path / "z.json")
    cond.to_json(tmp_path / "c.json")
    z2 = Zoomer.from_json(tmp_path / "z.json")
    c2 = ConditionalPriorSampler.from_json(tmp_path / "c.json")
    assert z2.params == ALL and c2.zoom_params == ALL
    assert c2.angle_offsets == cond.angle_offsets and set(c2.angle_offsets) == {
        "phi_jl_hat",
        "phi12",
    }
    np.testing.assert_allclose(z2.mean, zoomer.mean)

    old = json.loads((tmp_path / "z.json").read_text())
    old.pop("params")
    old["mean"], old["cov"] = old["mean"][:3], [r[:3] for r in old["cov"][:3]]
    (tmp_path / "old_z.json").write_text(json.dumps(old))
    oldc = json.loads((tmp_path / "c.json").read_text())
    oldc.pop("zoom_params")
    oldc.pop("angle_offsets")
    (tmp_path / "old_c.json").write_text(json.dumps(oldc))
    z3 = Zoomer.from_json(tmp_path / "old_z.json")
    c3 = ConditionalPriorSampler.from_json(tmp_path / "old_c.json")
    assert z3.params is None and c3.zoom_params == DEFAULT_ZOOM_PARAMS
    df = draw_from_zoomer(z3, c3, None, 50, seed=0)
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


def test_prior_weight_diagnostics():
    """Equal weights have efficiency 1; one dominant weight has efficiency near 1/n;
    no finite weight gives efficiency 0."""
    d = prior_weight_diagnostics(np.zeros(100))
    assert d["efficiency"] == pytest.approx(1.0) and d[
        "max_weight_fraction"
    ] == pytest.approx(0.01)
    lw = np.zeros(100)
    lw[0] = 50.0
    assert prior_weight_diagnostics(lw)["efficiency"] < 0.02
    assert prior_weight_diagnostics(np.full(5, -np.inf))["efficiency"] == 0.0


def test_prior_kwargs_from_bank_config():
    """All three chirp-mass spellings of bank_config.json are read; missing keys
    raise."""
    base = {"q_min": 0.2, "f_ref": 50.0}
    expected = {"mchirp_range": (10.0, 20.0), "q_min": 0.2, "q_max": 1.0, "f_ref": 50.0}
    for spelling in [
        {"mchirp_range": [10, 20]},
        {"mchirp_min": 10, "mchirp_max": 20},
        {"min_mchirp": 10, "max_mchirp": 20},
    ]:
        assert prior_kwargs_from_bank_config({**base, **spelling}) == expected
    with pytest.raises(KeyError):
        prior_kwargs_from_bank_config(base)
    with pytest.raises(KeyError):
        prior_kwargs_from_bank_config(
            {"min_mchirp": 10, "max_mchirp": 20, "q_min": 0.2}
        )
