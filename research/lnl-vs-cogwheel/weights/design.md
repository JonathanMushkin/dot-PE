# E2 design: does dot-PE's log-likelihood error change the posterior weights?

Class: measurement (protocol "Classification"). It runs on dot-PE cf980d7, the commit that made
the runs below, on branch `lnl-vs-cogwheel`. Request: [`../REQUEST.md`](../REQUEST.md), "whether
that departure changes the posterior weights". The step at which the log-likelihood departs is
experiment E1, [`../steps/design.md`](../steps/design.md).

## Question

What is the standard deviation, over a run's posterior samples, of δ: the exact log-likelihood
of the sample's pair, marginalized over distance and phase, minus the value of the same quantity
that set the pair's posterior weight in the run? exp(δ) is the factor by which the exact
likelihood would change the pair's posterior weight. A constant δ leaves the normalized posterior
weights unchanged; a spread of δ changes them. The report answers yes (the weights change) for a
run whose standard deviation exceeds 0.5 nat, the per-sample threshold of E1 ("Change at a
step").

No prediction: the request carries no hypothesis about the weights.

## Control

GW230627_015337 run_2, chosen by the rule of E1 ("Control"). It comes first in every figure.

## Runs, samples and what is held fixed

The three runs and the 200 posterior samples per run of E1 ("Runs, samples and what is held
fixed"). For each sample, its pair is its bank template i and extrinsic sample e.

Swept variable: the computation of the marginalized log-likelihood, the run's or exact. Held
fixed: the runs, the samples, the event data, the phase grid of `n_phi` phases, the distance
prior, and `par_dic_0` and `asd_drift` of the run's likelihood.

## Measure

### Marginalized log-likelihood of a pair, exact

    ln L̄_exact(i, e) = ln Σ_o exp( ln L_D((d|h)_o, (h|h)_o) )

- o: the phase index, 0 to `n_phi` − 1, phase 2π o / `n_phi` (`phi_ref` of
  `standardize_samples`).
- (d|h)_o, (h|h)_o: the inner products at 1 Mpc of the pair at phase o from E1's route 0
  (FFT-grid inner products, waveform from the event's f_min). The waveform's harmonic modes are
  computed once per sample (`_get_h_f(..., by_m=True)`); phase o multiplies mode m by
  exp(i m (2π o / `n_phi` − `phi_ref`)), cogwheel's convention (`WaveformGenerator`).
- ln L_D: the log-likelihood marginalized over distance with dot-PE's distance prior, cogwheel
  `LookupTable().lnlike_marginalized((d|h)_o, (h|h)_o)`.

### Marginalized log-likelihood of a pair, the run's

    ln L̄_run(i, e) = ln p − (ln π_row − ln L_D,row) + ln N_k

- ln p: the sample's `ln_phase_marginalized_weight`, ln W − ln N_k, with W the sum over the pair's
  accepted phases of the prior weights of i and e times exp(ln L_D) (`dot_pe_gpu/coherent.py`,
  module docstring).
- ln π_row: the sample's `ln_posterior`, ln L_D plus the log prior weights of i and e at the
  sample's phase.
- ln L_D,row: the sample's `lnl_marginalized`, ln L_D at the sample's phase.
- ln N_k: the bank's `N_k` in `summary_results.json` (`per_bank_results`), one constant per run.

So ln L̄_run is the log of the sum over the accepted phases of exp(ln L_D), with the run's GPU inner
products and the GPU's distance-marginalization lookup: the quantity that set the weight.

### Marginalized log-likelihood of a pair, dot-PE's CPU evaluation

    ln L̄_route5(i, e) = ln Σ_o exp( ln L_D((d|h)_o, (h|h)_o) )

- (d|h)_o, (h|h)_o: the inner products at 1 Mpc of the pair at phase o from E1's route 5
  (dot-PE's CPU evaluation from (i, e, o), `get_dh_hh_ieo`, which returns all `n_phi` phases).
- o, ln L_D: as for ln L̄_exact.

It splits δ into ln L̄_exact − ln L̄_route5 and ln L̄_route5 − ln L̄_run (confounder 2).

### δ

    δ(i, e) = ln L̄_exact(i, e) − ln L̄_run(i, e)

The statistic is the standard deviation of δ over the run's 200 posterior samples, in nats. The
samples are drawn with probability proportional to the posterior weight (E1), so it is the
posterior-weighted standard deviation over pairs.

## Glossary

- pair: a bank template and an extrinsic sample, with all `n_phi` phases
  (`o4a-o4b-joint-paper/glossary.md`, line 18).
- ln L̄_exact, ln L̄_run, ln L_D, ln p, ln π_row, ln L_D,row, ln N_k, W, δ: defined under
  "Measure", including ln L̄_route5.
- accepted phases: the phases of a pair whose rows pass the GPU kernel's cut on best-fit
  log-likelihood (`dot_pe_gpu/coherent.py`, `bestfit_of` and the module docstring).
- (d|h), (h|h), route 0, route 5, exact value, i, e, o, `n_phi`, `par_dic_0`, `asd_drift`, f_min,
  harmonic modes, posterior sample, standardized parameters: as in the glossary of E1.
- distance prior: the prior on luminosity distance of dot-PE's distance marginalization, built
  into cogwheel's `LookupTable` (default arguments, as `inference.postprocess`).
- posterior weight of a pair: p; with priority sampling, a kept pair's weight is max(p, τ)
  (`dot_pe/priority_sampling.py`, module docstring), which this measure does not include
  (confounder 3).
- τ: the sample's `priority_tau`, on the scale of ln p.

## Figure chain

1. Control run: does δ vary across the posterior samples? Scatter of δ against ln L̄_run, one point
   per posterior sample. The caption gives the standard deviation and the median of δ; the
   standard deviation of its two parts, ln L̄_exact − ln L̄_route5 and ln L̄_route5 − ln L̄_run
   (ln L̄_route5, dot-PE's CPU value, defined under "Measure"; confounder 2);
   and the number of the 200 samples whose ln p is below their τ (confounder 3).
2. GW230529_181500 run_2 and GW230518_125908 run_3: does δ vary across the posterior samples? The
   same axes and caption contents, one panel per run.

## Confounders and how each is fixed

1. Phase convention: the rotation of the exact modes must match cogwheel's phase. The script
   evaluates route 0 directly at a second phase of each sample (o + `n_phi`/4) and requires the
   rotated value to equal it to 1e-6 nat, and stops otherwise.
2. Which phases are summed: the run sums over the accepted phases; ln L̄_exact sums over all
   `n_phi`. The GPU kernel's cut compares a row's best-fit log-likelihood with a running maximum
   over the extrinsic blocks already processed for the same intrinsic block, so it does not cut
   the first extrinsic block, and it sets the best fit of rows with (d|h) ≤ 0 to 0
   (`dot_pe_gpu/coherent.py`). Which phases were accepted is not stored. The difference between
   the two sums is part of δ, since it is part of what set the run's weights. The script also
   records ln L̄ from E1's route 5 (dot-PE's CPU arithmetic, all `n_phi` phases, cogwheel's
   `LookupTable`) and its difference from ln L̄_run, which carries the GPU inner products, the GPU
   lookup and the phase subset together; the standard deviation of each part is in the
   captions.
3. Priority-sampling weights: the posterior weight of a kept pair is max(p, τ), not p. For a pair
   with p < τ, a change of p by exp(δ) changes its weight only where p exp(δ) exceeds τ. The
   caption gives the number of such samples; δ is reported for all.
4. `asd_drift`, waveform convergence: as E1 confounders 1 and 3.

## Test code

`../evaluate.py` (E1, "Test code") computes ln L̄_exact and ln L̄_run in the same job.
`figures.py` in this folder makes the figures.
