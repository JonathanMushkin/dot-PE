# Design: zoom banks over any set of intrinsic coordinates

Class: feature (protocol.md, "Classification"). Branch `zoom-extra-dims`, from `size-limit`
cf980d7. The code changes are listed in [review.md](review.md), with the review that
motivated them.

## Request

From the user, 2026-12-19:
- the branch has proven useful on a single case;
- check the code for backward compatibility, trivial generalisations and example-specific
  defaults, and for anything else that keeps it from being generally applicable;
- write reports, and use cold readers.

Extending the coordinates to the whole parameter space is welcome but not required.

## Question

For the coordinate lists of "Correctness" below, three questions:
1. Is the bank drawn by `draw_from_zoomer` correctly weighted?
2. Does the default path give the base commit's banks?
3. What sampling efficiency does the bank reach against the existing 3-coordinate zoom, on a posterior narrow in three coordinates and on one narrow in all nine?

The protocol's feature experiment shows correctness against a reference and performance. The backward-compatibility part belongs to the correctness side: the request names it, and o4b-pe-paper rebuilds stored banks through this path.

The request carries no hypothesis, so there is no prediction.

## Terms

- Sampled parameters: the nine parameters of cogwheel's `IntrinsicIASPrior.sampled_params`, namely mchirp, lnq, chieff, cumchidiff, costheta_jn, phi_jl_hat, phi12, cums1r_s1z and cums2r_s2z.
- Standard parameters: the parameters a waveform is generated from (m1, m2, s1z, s2z, iota, s1x_n, s1y_n, s2x_n, s2y_n, f_ref). They come from the sampled parameters through cogwheel's `prior.transform`.
- Zoomer coordinates C: the list of coordinates the Gaussian covers (`zoom_params` in `ConditionalPriorSampler`). Each one is either:
  - a sampled parameter;
  - `abs_costheta_jn` = |costheta_jn|, folded, with the sign drawn + or − with probability 1/2;
  - a periodic angle (phi_jl_hat, phi12), entered as its offset from a centre angle μ (`angle_offsets`). The offset is wrapped to [−T/2, T/2), with T = 2·3.14159… rad the period (review.md item 5).
- Target prior p_target: the package's physical prior over the sampled parameters. It is cogwheel's `UniformDetectorFrameMassesPrior` (or dot-PE's `UniformDetectorFrameMassesPriorWithQMax` when q_max < 1), times `UniformEffectiveSpinPrior`, times `UniformDiskInplaneSpinsIsotropicInclinationPrior`, as in `dot_pe/sample_banks_flexible.py` `DefaultPhysicalPrior`. With q_max = 1, it equals `IntrinsicIASPrior` without its fixed f_ref and zero tides.
- Proposal q: the product of:
  - the Gaussian over C, truncated to the coordinate ranges (`ConditionalPriorSampler.coordinate_range`);
  - uniform densities of the other sampled parameters;
  - 1/2 for a folded sign.
- Bounded CDF Z: the Gaussian's probability inside the coordinate ranges (scipy `multivariate_normal.cdf`), which normalises the truncated Gaussian.
- Prior weight: exp(`log_prior_weights`) = p_target / q, for each bank sample.
- L: the synthetic likelihood below. The posterior is ∝ p_target L.
- Posterior weight: w = L p_target / q = L exp(`log_prior_weights`).
- Effective sample size of weights v: n_eff(v) = (Σ v)² / Σ v².
- Efficiency ε: n_eff(w) / N, with N the bank size.
- Weighted KS distance D: the largest absolute difference between two CDFs, for one sampled parameter:
  - the weighted empirical CDF of the bank under its prior weights;
  - the empirical CDF of M reference draws.
- Its threshold is c(α) sqrt((n + M) / (n M)), where:
  - n = n_eff of the prior weights;
  - c(α) = sqrt(−½ ln(α/2));
  - α = 1e-4.
- Downstream rebuild call: o4b-pe-paper `rerun/src/o4rerun/banks/ad_hoc.py` `build_ad_hoc_bank`. It does three things:
  - builds a Zoomer from a stored spec (mean, covariance and engine seed, no `params`);
  - builds a ConditionalPriorSampler with the default coordinates;
  - calls `draw_from_zoomer(zoomer, cond, bounds, n, seed)` with the spec's bounds.

## Correctness

### Weights

Reference draws: 400 000 draws of `IntrinsicIASPrior` (`mchirp_range` (10, 20), `q_min` 0.2, `f_ref` 50 Hz) from cogwheel `generate_random_samples`, seed 3. Their distribution is p_target for q_max = 1. Two configurations need their own reference:
- For q_max = 0.5, the reference is the subset of those draws with lnq ≤ ln 0.5. p_target there is the q_max = 1 prior truncated to that range: same functional form, `dot_pe/mass_prior.py`.
- For aligned-spin mode, the comparison is restricted to mchirp, lnq, chieff, cumchidiff and costheta_jn, whose marginals the aligned-spin target shares with the reference.

For each configuration, the Gaussian is set by hand, not fitted, so that it is broad and the prior weights have a large n_eff:
- the mean sits at 0.3 of each coordinate's range from its lower bound;
- for a periodic coordinate, the mean is at offset 0, with centre angle μ = 1.0 rad;
- the standard deviation is 0.35 of the range;
- the correlation between coordinates i and j is 0.3^|i−j|.

The engine seed is 11, the conditional-sampler seed 11, and the `draw_from_zoomer` seed (which seeds the folded signs) is 11. N = 20 000.

The 14 configurations:
1. C3, C7, C9 (defined under "Efficiency").
2. C3 plus one of cumchidiff, cums1r_s1z, cums2r_s2z, costheta_jn, abs_costheta_jn, phi_jl_hat, phi12 (7 configurations).
3. (mchirp, lnq) and (cumchidiff, phi12): lists without the formerly required three.
4. Aligned-spin with (mchirp, lnq, chieff, cumchidiff, abs_costheta_jn).
5. q_max 0.5 with C7.

Pass, for each configuration:
- D is below its threshold for every compared sampled parameter;
- the mean prior weight is within 4 standard errors of 1.

There are about 120 KS tests at α = 1e-4, so the expected number of false failures is 0.014. A single exceedance fails the configuration.

### Backward compatibility

The downstream rebuild call is run with dot_pe at cf980d7 (`git archive`) and with this branch, on the same inputs. There are three cases, each with seeds 1, 2, 3:
1. precessing, q_max 1;
2. aligned-spin, q_max 1;
3. precessing, q_max 0.5.

In each case, the Zoomer's mean and covariance come from cf980d7's `fit_zoomer` with equal weights (all ones), seed s and `n_sig` None, on the first 3000 reference draws (with lnq ≤ ln 0.5 for case 3). Its bounds are those of cf980d7's `fit_zoomer`, and the bank has 5000 samples.

Pass:
- the largest absolute difference over all sampled and standard parameters is exactly 0;
- the difference in `log_prior_weights` (branch − base) is one constant per bank: its spread (max − min) is below 1e-10;
- that constant, which is the run-to-run noise of the bounded CDF Z, is below 1e-4 in absolute value.

## Efficiency

### Synthetic likelihood

ln L(x) = −½ Σ_k d_k(x)² / s_k²

where:
- d_k is the difference between parameter k and c_k;
- for costheta_jn, the difference is taken in |costheta_jn|;
- for phi_jl_hat and phi12, it is the periodic difference wrapped to [−T/2, T/2).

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

There are two posteriors:
- **P1** uses all nine factors. phi_jl_hat is centred 0.2 rad from the seam at 0 and T, so its posterior straddles the seam.
- **P0** uses the first three factors only. It is the control: the case where the coordinates beyond the default three carry no information.

P0 can change how P1 is read. If adding coordinates that the posterior does not constrain costs much efficiency, the extension is not free.

The prior is `mchirp_range` (10, 20), `q_min` 0.2, `q_max` 1, `f_ref` 50 Hz, precessing.

### Procedure, for each seed s = 1..5

1. Stage 0: draw 200 000 samples of `IntrinsicIASPrior` (cogwheel `generate_random_samples`, seed s). Weight them by the three-factor L (mchirp, lnq, chieff). This stands for a first run.
2. Stage 1 bank B1: run `fit_zoomer` with C3 on stage 0 (seed s, `n_sig` None), then `draw_from_zoomer` with 200 000 samples. B1 is the same bank for P0 and P1. Its weights, w1 = L exp(`log_prior_weights`), use the L of the posterior: three factors for P0, nine for P1. B1 stands for a previous zoom run's weighted samples. n_eff(w1) is recorded. Rough estimate for P1: the six extra factors on uniform draws keep about 1 % of the weight, times about 0.7 for the 3-D proposal, times 200 000, which gives about 1000–2000.
3. Stage 2 bank B2: run `fit_zoomer` with configuration C on (B1, w1), seed 100 + s, `n_sig` None, then `draw_from_zoomer` with N = 20 000 samples. Record ε of w = L exp(`log_prior_weights`) on B2.

The swept variable is C:
- C3 = (mchirp, lnq, chieff): the existing zoom.
- C7 = C3 + (cumchidiff, cums1r_s1z, cums2r_s2z, abs_costheta_jn): the branch at 1bd5328.
- C9 = C7 + (phi_jl_hat, phi12): the generalisation.

Everything else is held fixed: stages 0 and 1, the bank sizes, `n_sig` and the prior.

Failure rule: if `fit_zoomer` raises for some (posterior, C, seed), that is recorded as a failure, with no reseeding. If n_eff(w1) is below 45 (5 × 9) for some seed, that value is recorded and the seed is kept.

### Measure

ε, dimensionless, for each (posterior, C, seed). The summary is the mean over the five seeds.

## Figure chain

In this order:
1. Is the prior-weighted bank equal to the target prior, for each configuration? Table with these columns:
   - configuration;
   - n_eff of the prior weights;
   - largest ratio D / threshold over the compared parameters;
   - mean prior weight ± its standard error;
   - pass.
2. Does the default path give the base commit's banks? Table with these columns:
   - case and seed;
   - largest absolute difference over sampled and standard parameters;
   - spread and value of the `log_prior_weights` difference;
   - pass.
3. Control P0: ε for C3, C7 and C9, one point per seed, with the mean for each C. The ε axis is logarithmic.
4. P1: the same figure, with the same axes.

## Confounders

- Fit noise from the finite effective sample size of B1. It is handled by the five seeds, and the raw values are shown.
- The bounded-CDF noise is a constant for each bank, so it cancels in ε. In the compatibility table it is bounded by the tolerance.
- `n_sig` is None for every fit, the CLI default. So the dependence of `n_sig` on the dimension (review.md item 12) does not enter.

## Compute

One row of a bank takes about 0.3 ms, measured: 20 000 rows of C9 in 6.2 s, and 20 000 prior draws in 4.5 s.
- Each seed takes about 2.5 min: 200 000 prior draws, B1 with 200 000 rows, and six B2 banks of 20 000 rows.
- Correctness takes about 3 min.

Everything runs in one LSF job, physics-short, 1 core, about 20 min. The unit tests and the full CPU suite run through LSF before any result.

## Notes

- 2026-12-19, after the results: the report calls the proposal density g instead of q, because q is also the mass ratio (q_min, q_max). It also calls the seed j instead of s, because s_k is a width. The quantities are unchanged.
