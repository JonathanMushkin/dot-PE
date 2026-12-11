# Does dot-PE's log-likelihood error change the posterior weights?

On two low-mass events, dot-PE's log-likelihood of its posterior samples lies below the exact value
of its own likelihood object (companion report
[`../steps/2026-12-12_problem.md`](../steps/2026-12-12_problem.md)). An error that is the same for
every sample leaves the posterior unchanged; one that varies from sample to sample reweights it.
This measurement gives how much the error of the quantity that sets each posterior weight varies
across the posterior.

Results made with dot-PE cf980d7 (its `dot_pe/` and `dot_pe_gpu/` unchanged on branch
`lnl-vs-cogwheel`, commit 7259159, where the test code lives). Data: o4a-pe-paper rundirs
`artifacts/pe/dotpe/GW230627_015337/run_2`, `GW230529_181500/run_2` and `GW230518_125908/run_3`, all
made by dot-PE cf980d7 on the GPU. Design: [`design.md`](design.md). Supersedes nothing.

## Question and answer

What is the standard deviation, over a run's posterior samples, of δ: the exact log-likelihood of
the sample's pair, marginalized over distance and phase, minus the value of the same quantity that
set the pair's posterior weight in the run?

It is 1.06 nat on GW230529_181500 run_2, 0.29 nat on GW230518_125908 run_3 and 0.065 nat on the
control GW230627_015337 run_2, so by the design's threshold of 0.5 nat the posterior weights change
on GW230529_181500 and not on the other two runs (δ, pair and the runs are defined in "Setup").

No prediction (the request carries no hypothesis about the weights).

## Setup

### Runs and posterior samples

The three runs and 200 posterior samples per run of the companion report ("Runs and posterior
samples"); GW230627_015337 run_2 is the control. A posterior sample is a row of the run's
`samples.feather`. Those rows are themselves a draw from dot-PE's kept pairs with probability
proportional to the posterior weight (their `weights` are all 1), so the 200 rows drawn uniformly
from them, by `numpy.random.default_rng(0).choice`, are distributed as the posterior.

Each run has 100 orbital phases (`n_phi`). A pair is a bank template i and an extrinsic sample e
with all `n_phi` phases (o4a-o4b-joint-paper `glossary.md`); each sample belongs to one pair and
carries one phase index o of it. Below, (d|h)_o and (h|h)_o are the inner product of the data with
the template and the norm of the template, at 1 Mpc, for the pair at phase index o, divided by
`asd_drift`² and summed over detectors (as (d|h)_1Mpc, (h|h)_1Mpc of the companion report,
"Log-likelihood at distance D"); a superscript names how they are computed.

The posterior weight of a pair in dot-PE is the prior weight of its template and of its extrinsic
sample (the ratio of the prior to the distribution each was drawn from; `log_prior_weights` of the
bank and of the extrinsic samples) times its likelihood summed over phases, p below.

### Log-likelihood marginalized over distance

    ln L_D(d_h, h_h) = LookupTable().lnlike_marginalized(d_h, h_h)

- d_h, h_h: (d|h) and (h|h) at 1 Mpc of one combination of template, extrinsic sample and phase.
- ln L_D: the log-likelihood marginalized over luminosity distance with dot-PE's distance prior
  (cogwheel `LookupTable`, default arguments, as `inference.postprocess`).

### Weight of a pair and priority sampling

    ln p = ln W − ln N_k,   W = Σ_(accepted o) w_i w_e exp( ln L_D((d|h)_o^run, (h|h)_o^run) )
    p̃ = max(p, τ)

- ln p: the sample's `ln_phase_marginalized_weight` (`dot_pe_gpu/coherent.py`).
- w_i, w_e: the prior weights of template i and extrinsic sample e.
- (d|h)_o^run, (h|h)_o^run: the inner products the GPU kernel computed in the run.
- accepted o: the phases whose rows passed the GPU kernel's cut on best-fit log-likelihood (the
  log-likelihood maximized over distance), which drops rows more than 20 nat below a running maximum
  (`dot_pe_gpu/coherent.py`).
- ln N_k: the log of the bank's `N_k` (`summary_results.json`), the number of (template, extrinsic
  sample, phase) combinations of the bank, one constant per run.
- p̃: the weight of a kept pair under priority sampling (Duffield et al. 2007;
  `dot_pe/priority_sampling.py`), which keeps a subset of the pairs.
- ln τ: the sample's `priority_tau`, the log of the priority-sampling threshold, the largest
  priority key dropped.

On every run, none of the 200 samples has ln p below ln τ, so p̃ = p for every sample.

### Marginalized log-likelihood of a pair, exact

    ln L̄_exact(i, e) = ln Σ_o exp( ln L_D((d|h)_o^exact, (h|h)_o^exact) )

- o: the phase index, 0 to 99, phase 2π o / 100.
- (d|h)_o^exact, (h|h)_o^exact: the exact inner products (cogwheel's FFT-grid inner products of the
  run's `Posterior.json` likelihood), from the waveform's harmonic modes computed once per sample
  and rotated to each phase by exp(i m (2π o / 100 − `phi_ref`)), m the azimuthal number of the
  mode.
- ln L_D: as defined above.

This is the log of the sum over phases; the log-likelihood marginalized over phase with a uniform
prior is it minus ln 100, a constant that cancels in δ. The same holds for the two quantities below.

### Marginalized log-likelihood of a pair, the run's

    ln L̄_run(i, e) = ln p − (ln π_row − ln L_D,row) + ln N_k

- ln p, ln N_k: as under "Weight of a pair and priority sampling".
- ln π_row: the sample's `ln_posterior`, ln L_D at the sample's phase plus ln w_i + ln w_e.
- ln L_D,row: the sample's `lnl_marginalized`, ln L_D at the sample's phase.

ln π_row − ln L_D,row = ln w_i + ln w_e, so ln L̄_run = ln Σ_(accepted o) exp(ln L_D((d|h)_o^run,
(h|h)_o^run)), the log of the sum over the accepted phases of exp(ln L_D) with the GPU's inner
products and distance-marginalization lookup. It is the quantity that set the weight.

### Marginalized log-likelihood of a pair, dot-PE's CPU evaluation

    ln L̄_route5(i, e) = ln Σ_o exp( ln L_D((d|h)_o^route5, (h|h)_o^route5) )

- (d|h)_o^route5, (h|h)_o^route5: from dot-PE's CPU evaluation from (i, e, o), route 5 of the
  companion report (the stored bank waveform with its cached linear-free time shift, the shift that
  aligns the template's (2,2) mode with the reference waveform, and `get_dh_hh_ieo`), at all 100
  phases.

### δ

    δ(i, e) = ln L̄_exact(i, e) − ln L̄_run(i, e)

exp(δ) is the factor by which the exact likelihood would change the pair's posterior weight. The
statistic is the standard deviation of δ over the 200 samples, in nats: the posterior-weighted
standard deviation over pairs. The weights change on a run if it exceeds 0.5 nat (the per-sample
threshold of the companion report).

### Checks

The rotated exact modes reproduce the exact value computed directly at a second phase (o + 25) to
1e-6 nat on every sample.

## Figures

Does δ vary across the posterior samples of the control run?

![control](figs/fig1_control.png)

Figure 1. GW230627_015337 run_2 (control). δ, the exact minus the run's marginalized log-likelihood
of the sample's pair, against ln L̄_run, the run's value, one point per posterior sample (200);
dotted line: median δ. Standard deviation of δ 0.065 nat, median 0.076 nat. Standard deviation of ln
L̄_exact − ln L̄_route5 (exact minus dot-PE's CPU value) 0.065 nat, of ln L̄_route5 − ln L̄_run (CPU
minus the run's value) 0.001 nat. Samples whose ln p, the log weight of the pair, is below ln τ, the
log of the priority-sampling threshold (Setup): 0.

On the control, δ has a standard deviation of 0.065 nat, far below 0.5 nat.

Does δ vary across the posterior samples of the two runs under test?

![runs](figs/fig2_runs.png)

Figure 2. Left: GW230529_181500 run_2. Right: GW230518_125908 run_3. Same axes as figure 1: δ
against ln L̄_run. Standard deviation of δ: left 1.056 nat, right 0.286 nat; median δ: left 2.083,
right 0.797 nat. Standard deviation of ln L̄_exact − ln L̄_route5 (exact minus CPU): left 1.056,
right 0.286 nat; of ln L̄_route5 − ln L̄_run (CPU minus run): 0.000 nat on both. Samples with ln p
below ln τ: 0 on both.

On GW230529_181500 the standard deviation of δ is 1.06 nat and on GW230518_125908 0.29 nat. On both,
all of it is in the exact minus CPU part; the GPU's inner products, its lookup and the sum over
accepted phases add no spread (standard deviation 0.000 nat).

## Observations after the experiment

The median of δ, the exact minus the run's marginalized log-likelihood (2.08 and 0.80 nat), is
within 0.03 nat of the median of the exact minus the recorded log-likelihood at the sample's drawn
distance and phase of the same samples (2.06 and 0.80 nat; `../steps/figs/numbers.json`,
`median_exact_minus_recorded`): marginalizing over distance and phase does not reduce the error.

## Limitations

1. Three runs, 200 samples each. The standard deviation of δ, the exact minus the run's marginalized
   log-likelihood, is over posterior samples, not over all pairs dot-PE kept.
2. The threshold of 0.5 nat is a reading aid; GW230518_125908, at 0.29 nat, reweights the posterior
   by factors exp(±0.29) in standard deviation, which this report counts as unchanged.
3. Whether the reweighting moves posterior medians of the physical parameters is not measured.
4. The exact value depends on IMRPhenomXODE as configured in the conda env `o4a-pe`.

## Reproduction

The `evaluate.py` jobs of the companion report ("Reproduction") write every quantity used here; then

    python research/lnl-vs-cogwheel/weights/figures.py

Caption numbers: `figs/numbers.json`.
