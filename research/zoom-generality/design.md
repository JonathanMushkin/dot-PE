# Design: zoom banks over any set of intrinsic coordinates

Class: feature (protocol.md, "Classification"). Branch `zoom-extra-dims`, from `size-limit`
cf980d7. The code changes are listed, with the review that motivated them, in
[review.md](review.md).

## Request

From the user, 2026-12-19: the branch has proven useful on a single case; check the code for
backward compatibility, trivial generalisations, example-specific defaults and anything else that
keeps it from being generally applicable, with reports, using cold readers. Extending the
coordinates to the whole parameter space is welcome but not required.

## Question

Is the bank drawn by `draw_from_zoomer` correctly weighted for every supported coordinate list,
and what sampling efficiency does it reach, against the existing 3-coordinate zoom, on a posterior
narrow in a few coordinates and on one narrow in all nine?

The request carries no hypothesis, so there is no prediction.

## Terms

- Sampled parameters: the nine parameters cogwheel's `IntrinsicIASPrior.sampled_params` draws,
  mchirp, lnq, chieff, cumchidiff, costheta_jn, phi_jl_hat, phi12, cums1r_s1z, cums2r_s2z.
- Zoomer coordinates C: the list of coordinates the Gaussian covers (`zoom_params`). Each is a
  sampled parameter, or `abs_costheta_jn` = |costheta_jn| (folded, sign drawn with probability
  1/2), or a periodic angle entered as its offset δ from the fit's circular mean (review.md item 5).
- Target prior π: the package's physical prior over the sampled parameters (review.md item 22).
- Proposal q: the Gaussian over C truncated to the prior ranges, times uniform densities of the
  other sampled parameters, times 1/2 for a folded sign.
- Prior weight: exp(`log_prior_weights`) = π / q, per bank sample.
- L: the synthetic likelihood below; posterior ∝ π L.
- Posterior weight: w = L π / q = L exp(`log_prior_weights`).
- Effective sample size: n_eff(w) = (Σ w)² / Σ w².
- Efficiency ε: n_eff(w) / N, with N the bank size.
- KS distance: the two-sample Kolmogorov–Smirnov statistic between the prior-weighted bank and
  draws of π, per sampled parameter, with threshold at α = 1e-3 using n_eff of the prior weights.

## Synthetic likelihood

The likelihood is a product of Gaussian factors in the sampled parameters:

ln L(x) = −½ Σ_k d_k(x)² / s_k²

where:
- d_k is the coordinate's difference from c_k;
- for costheta_jn, the difference is taken in |costheta_jn|;
- for phi_jl_hat and phi12, it is the periodic difference wrapped to [−π, π].

| k | c_k | s_k |
|---|---|---|
| mchirp | 14.0 | 0.3 |
| lnq | −0.5 | 0.15 |
| chieff | 0.2 | 0.05 |
| cumchidiff | 0.3 | 0.12 |
| cums1r_s1z | 0.8 | 0.12 |
| cums2r_s2z | 0.5 | 0.2 |
| abs costheta_jn | 0.85 | 0.12 |
| phi_jl_hat | 0.2 | 0.8 |
| phi12 | 3.5 | 1.0 |

Posterior P0 (control) uses the first three factors only: the case where coordinates beyond the
default three carry no information. Posterior P1 uses all nine. phi_jl_hat is centred 0.2 rad from
the 0 / 2π seam, so that its posterior straddles the seam.

The prior is `mchirp_range` (10, 20), `q_min` 0.2, `q_max` 1, `f_ref` 50 Hz, precessing.

## Procedure, per posterior P and seed s = 1..5

1. Stage 0: 200 000 draws of π (cogwheel `generate_random_samples`, seed s), weighted by the
   three-factor L (mchirp, lnq, chieff) for both P0 and P1. This stands for a first run.
2. Stage 1 bank B1: `fit_zoomer` with C3 on stage 0 (seed s, `n_sig` None), then
   `draw_from_zoomer`, 200 000 samples. Weights w1 = L exp(`log_prior_weights`) with the L of P.
   This stands for a previous zoom run's weighted samples.
3. Stage 2 bank B2: `fit_zoomer` with configuration C on (B1, w1), seed 100 + s, `n_sig` None,
   then `draw_from_zoomer`, N = 20 000 samples. ε of w = L exp(`log_prior_weights`) on B2.

The swept variable is C:
- C3 = (mchirp, lnq, chieff): the existing zoom.
- C7 = C3 + (cumchidiff, cums1r_s1z, cums2r_s2z, abs_costheta_jn): the branch at 1bd5328.
- C9 = C7 + (phi_jl_hat, phi12): the generalisation.

Everything else is held fixed: stage 0 and stage 1, the bank sizes, `n_sig`, the prior.

## Correctness, against the reference

Reference: 200 000 draws of π (cogwheel, seed 3). For each configuration, a bank of 20 000
samples is drawn from a Gaussian fitted on the reference draws in the box selected by P1's
centres ± 3 s_k (all nine parameters, |costheta_jn| for costheta_jn), the first 3000 of them (so the Gaussian is narrow, as in use). The
configurations are:
1. C3, C7, C9;
2. C3 plus each of the six other coordinates alone, with costheta_jn both signed and folded;
3. (mchirp, lnq) only, and (cumchidiff, phi12) only: subsets without the former required three;
4. aligned-spin with (mchirp, lnq, chieff, cumchidiff, abs_costheta_jn);
5. q_max 0.5 with C7.

Pass: for every sampled parameter the KS distance is below its threshold. These checks are also
unit tests (`tests/test_zoom_extra_dims.py`).

Backward compatibility, against the base commit: the downstream rebuild call (a Zoomer hydrated
without `params`, the spec's `bounds`, `draw_from_zoomer(zoomer, cond, bounds, n, seed)`) is run
with cf980d7 and with this branch on the same inputs, three seeds. Pass: identical sampled
parameters and standard parameters. The `log_prior_weights` must differ by one constant per bank,
the run-to-run noise of scipy's bounded CDF (below 1e-5).

## Measure

ε, dimensionless, per (P, C, seed); summary: the mean over the five seeds.

## Figure chain

1. Is the prior-weighted bank the prior, for each configuration? Table: configuration, largest
   ratio of KS distance to threshold over the nine parameters, mean prior weight ± its standard
   error.
2. Does the default path reproduce the base commit's banks? Table: seed, largest absolute
   difference over the sampled and standard parameters, spread of the `log_prior_weights`
   difference.
3. Control P0: ε for C3, C7, C9, one point per seed, and the mean per C.
4. P1: the same figure, same axes.

## Confounders

- Fit noise from the finite effective sample size of B1: five seeds; raw values shown.
- n_eff of B1 for P1 is about 200 (estimated from the widths, not measured), at least 5 times
  the dimension 9 (`Zoomer.fit` warns below that). If it is smaller for some seed, the
  value is recorded in the report.
- scipy bounded-CDF noise: a constant per bank, cancels in ε.
- `n_sig` is None for every fit, the CLI default, so the dimension dependence of `n_sig`
  (review.md item 12) does not enter.

## Compute

Each (P, C, seed) is a few CPU minutes, mostly the per-row prior transform. All run in one LSF job,
physics-short, 1 core. The unit tests and the full CPU suite run through LSF before any result.
