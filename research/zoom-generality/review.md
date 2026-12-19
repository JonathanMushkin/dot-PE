# Code review of the zoom module: findings and dispositions

Branch `zoom-extra-dims`, reviewed at 1bd5328 (base `size-limit` cf980d7). Two reviewer agents
read `dot_pe/zoom/` without the context of the event that motivated the branch:
- reader A: correctness and generality of the proposal and of `log_prior_weights`;
- reader B: API, backward compatibility, hard-coded configuration.

Their findings are merged below, numbered once. "Disposition" is one of:
- fix: changed on this branch;
- document: behaviour kept, docstring states it;
- limitation: kept, listed in the report's Limitations.

The constraint behind several dispositions: o4b-pe-paper `rerun/src/o4rerun/banks/ad_hoc.py`
rebuilds stored ad-hoc banks by calling `draw_from_zoomer(zoomer, cond, bounds, n, seed)` with a
Zoomer hydrated from a spec (no `params`) and the spec's `bounds`, and
`dev/ad_hoc_refit/package_draw_check.py` checks that the rebuilt draws are identical. The default
path must therefore keep its random streams and its handling of `bounds` exactly.

## Correctness of the weights

1. With the bounds `fit_zoomer` returns, `log_prior_weights` is exactly log(target / proposal) for
   every allowed coordinate list, precessing and aligned-spin, including the folded
   `abs_costheta_jn` (both readers; checked by snippet: mean weight 1 within errors for 7-D
   precessing, 4-D, 5-D aligned-spin, q_max 0.5). No change.
2. `bounds` passed to `draw_from_zoomer` are not checked against the prior ranges. Wider or
   missing bounds let draws outside the prior through with finite weights (the target densities
   do not return −inf outside their ranges); narrower bounds leave part of the prior uncovered
   and bias the evidence low. Disposition: **fix**. `bounds=None` derives them from
   `cond_sampler.coordinate_range`; given bounds must equal those ranges to 1e-9 relative, else
   `ValueError`. Downstream specs hold the ranges `fit_zoomer` produced, so they pass.
3. The bounded-CDF normalisation Z is deterministic to ~1e-3 relative for correlated 9-D
   covariances (reader A). A constant factor in all weights shifts ln Z by at most that; well
   below the 1-nat tolerance. Limitation.

## Generality of the coordinates

4. mchirp, lnq and chieff are required coordinates; nothing in the weights needs this. **Fix**:
   any non-empty subset of the prior's sampled parameters; the others are drawn uniformly.
5. phi_jl_hat and phi12 are refused as periodic. **Fix**: a periodic coordinate enters the
   Gaussian as δ = ((φ − μ + π) mod 2π) − π, with μ the weighted circular mean of the fit samples,
   truncated to [−π, π] and mapped back with φ = (μ + δ) mod 2π. The map is a rotation of the
   circle (Jacobian 1, a bijection onto [0, 2π)), so the weights stay exact. μ is stored in the
   ConditionalPriorSampler (`angle_offsets`). A posterior with two modes in one angle is not
   fitted well by one Gaussian (limitation).
6. The coordinate kinds were a hand-written list. **Fix**: periodic and folded coordinates are read
   from cogwheel's `periodic_params` and `folded_reflected_params` of the prior.
7. The `abs_costheta_jn` range (0, max |range|) assumes a range symmetric about 0. **Fix**: assert
   it.
8. `sample()` and `sample_array()` accept only (mchirp, lnq, chieff). **Fix**: they take the other
   coordinates as keyword arguments; the default call is unchanged.
9. A coordinate with (near) zero spread in the fit samples, e.g. in-plane spins recomputed from an
   aligned-spin bank, gives a covariance equal to the jitter and collapsed weights. **Fix**:
   `fit_zoomer` raises if a coordinate's weighted standard deviation is below 1e-6 of its range.

## Robustness of the fit and the sampler

10. Covariance from few effective samples: effective sample size 1 gives NaN; below the dimension
    the covariance is singular and the bounded CDF raises `LinAlgError` (reader A, verified).
    **Fix**: `Zoomer.fit` raises a clear `ValueError` when the weights' effective sample size is
    at most the dimension, and warns below 5 × dimension. No shrinkage (it would change fits of
    existing callers); limitation.
11. `Zoomer.sample` loops forever when almost none of the Gaussian lies inside the bounds
    (`max_iter` None). **Fix**: Z is computed before the loop (and reused for the
    normalisation); with `max_iter` None the loop stops with `RuntimeError` after
    10 × count / (Z × batch) + 10 batches; Z = 0 raises at once. Draws are unchanged.
12. `n_sig` inflates the covariance so that the farthest sample, at any weight, lies within n_sig
    Mahalanobis distances; that distance grows with dimension and with low-weight outliers.
    **Document** (changing it changes every refit); limitation.
13. Absolute jitter 1e-12 in coordinate units (reader A). Harmless for these coordinates;
    limitation.

## Seeds and reproducibility

14. The `seed` argument of `draw_from_zoomer` does not seed the Gaussian (`zoomer.engine_seed`)
    or the uniform draws (`cond_sampler.seed`); both engines are re-created per call, so repeated
    calls return the same bank. **Document** (the downstream rebuild relies on these streams).
15. With `seed=None` the folded sign used a fixed seed 0. **Fix**: fresh entropy when `seed` is
    None; unchanged for an integer seed.

## CLI (`zoom_iteration.main`), all older than the branch

16. bank_config keys: `main()` reads `mchirp_range` or `mchirp_min`/`mchirp_max`; the package's
    bank builders write `min_mchirp`/`max_mchirp`, giving `KeyError`; `q_min` and `f_ref` silently
    become None when missing. **Fix**: one helper accepting all three spellings, clear error for
    missing keys.
17. `--approximant` defaults to IMRPhenomXODE and overwrites the bank's approximant label.
    **Fix**: default None, meaning the previous bank's approximant.
18. No aligned-spin mode in the CLI. **Fix**: inferred from the approximant
    (`cogwheel.waveform.APPROXIMANTS[...].aligned_spins`), with `--aligned-spin` /
    `--precessing` to override.
19. Zoom metadata is not recorded. **Fix**: the new bank_config.json records `zoom` (coordinates,
    angle offsets, n_sig, previous rundir, seed). Open file handles closed.
20. Multi-bank rundirs (`bank_folder` a list or dict) are not supported. **Fix**: clear
    `ValueError`; limitation.
21. The Hellinger diagnostic uses untruncated densities with correlated draws (reader A). Kept as
    a diagnostic; limitation.
22. The target prior is the package's physical prior (uniform detector-frame masses, uniform
    effective spin, isotropic in-plane spins and inclination), as in `sample_banks.py`; a bank
    built for another prior (e.g. `power_law_mass_prior`) cannot be zoomed correctly, and
    bank_config does not record the prior. Limitation.
23. `prior_weight_diagnostics` fails on all-non-finite input. **Fix**.

## Documentation

24. `ConditionalPriorSampler` docstring and the commented examples are outdated (wrong module
    name, `sample(m1=...)` arguments that never existed); `Zoomer`, a generic class, documents
    dot-PE coordinates. **Fix**.

## Tests

25. Missing: q_max < 1, aligned-spin draws with extra coordinates, periodic coordinates, the CLI
    config helper, bound validation, the hang guard, the downstream rebuild path against the base
    commit. **Fix**: added to `tests/test_zoom_extra_dims.py` and
    `research/zoom-generality/backward_compat.py`.
