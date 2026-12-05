# Two production runs repeated with the fix

The fix places the relative-binning reference waveform of each detector at the arrival time of
the reference parameters in that detector. The coherent- and incoherent-stage reports show that
it corrects the log-likelihood of individual samples. This report shows what it does to whole
runs, for the two runs named in the request's acceptance tests 2 and 3: GW240531_040326, where
the request found losses of up to 5 nat per sample, and GW240507_041632, where it found the
smallest losses, 0.4 to 1.9 nat. The request calls the second its control; it is not one of
the ten control runs of the coherent-stage report.

Both reruns used the fix of dot-PE commit 3950b09 (branch `fix/rb-reference-time`; the reruns
record the worktree commit b0b9971, whose `dot_pe` is identical to 3950b09) and copy their production
run's `run_kwargs.json`, with only the dot-PE code and the output folder changed. The production
runs, read in place, are GW240531_040326 `run_2` of o4b-pe-paper (made by dot-PE 6f6739f) and
GW240507_041632 `run_6` (made by 4516a13). Both have the same `get_summary` as the base commit
2032732. No earlier report is superseded.

## Questions and answers

Does the GW240531_040326 rerun reach a best fit at least as good as the exact best fit of
production's best sample? Yes: its largest distance-maximized log-likelihood is 47.7 nat,
against 40.1 nat in production, 45.6 nat for the exact value of production's best sample, and
47.5 nat for cogwheel's largest log-likelihood.

Are the five posterior marginals of the GW240507_041632 rerun within sampling noise of
production's? Yes: for every marginal, the Jensen–Shannon divergence between rerun and
production is below twice the divergence expected from sampling noise alone.

## Predictions and accept numbers

The predictions, quoted from `design.md`, are "best fit near cogwheel's" for GW240531_040326
and "posterior unchanged within sampling noise" for GW240507_041632. The design fixed these
numbers before the reruns were submitted. GW240531_040326 is accepted if
its largest `bestfit_lnlike` is at least 45.1 nat: 45.58 nat, the exact best fit of production's
best sample from the coherent-stage experiment, minus that experiment's tolerance of 0.5 nat.
GW240507_041632 is accepted if each marginal's divergence from production is at most twice
floor_ess. floor_ess is the median divergence between 20 pairs of independent draws of 339
samples from production's posterior, 339 being production's smaller effective sample size. Both
were accepted.

## Setup

### Runs

The GW240531_040326 rerun is a full rerun: the incoherent stage, the extrinsic-sample draw and
the coherent stage are all recomputed, with production's seed. The GW240507_041632 rerun
recomputes the incoherent and coherent stages but reuses production's extrinsic samples, so
that a new extrinsic draw cannot move its posterior. Both ran with 8 cores and 128 GB on
`physics-medium`, with 7 workers and profiling on, as production did. Three keyword arguments
that `mp_inference.run` no longer takes were dropped (`i_int_start` 0,
`coherent_score_min_n_effective_prior` 100, `n_phi_incoherent` None); their values are those
the code now fixes internally.

### Measures

The best fit of a posterior sample is `bestfit_lnlike`, its log-likelihood maximized over
distance. ln Z is the run's log-evidence (`summary_results.json`), and `n_effective_i` and
`n_effective_e` are its effective numbers of intrinsic and extrinsic samples.

The Jensen–Shannon divergence between two runs, for one parameter, compares their histograms
of that parameter over 50 bins spanning the pooled 0.5 to 99.5 percentiles, in bits; 0 means
identical. The parameters are the detector-frame chirp mass, the log of the mass ratio, the
effective spin, the luminosity distance and the cosine of the inclination. cogwheel's samples do
not carry the inclination, so only four are compared with cogwheel. floor_ess is defined above.

## Figures

Where do the GW240531_040326 rerun's samples sit, against production's, in best fit?

![GW240531_040326 best fit per sample](figs/e4_fig1_bestfit.png)

The whole distribution moves up: the median best fit goes from 34.0 to 38.6 nat. Production's
samples lie between 32.6 and 40.1 nat; the rerun's lie between 36.4 and 47.7 nat, which is beyond production's best
sample's exact value (45.6 nat) and cogwheel's largest (47.5 nat).

Did the GW240531_040326 posterior move?

![GW240531_040326 marginals](figs/e4_fig2_marginals_GW240531.png)

Not beyond sampling noise. The largest divergence from production is in distance, 0.053 bits,
and the others are 0.015 to 0.023 bits. By the rule used for GW240507_041632, with 305 samples,
production's smaller effective sample size, twice floor_ess is 0.12 to 0.13 bits for every
marginal, above all five divergences. The divergences from cogwheel are 0.12 bits in chirp
mass and 0.07 bits in distance for the rerun, against 0.11 and 0.04 bits for production; the
differences between these are also within that noise.

Are the marginals of GW240507_041632 within sampling noise?

![GW240507_041632 marginals](figs/e4_fig3_marginals_GW240507.png)

Yes. The divergences from production are 0.003 to 0.015 bits, against twice floor_ess of 0.086
to 0.116 bits.

All numbers, by run:

| run | largest best fit [nat] | ln Z | n_effective_i | n_effective_e | wall time [h] | peak memory [GB] |
|---|---|---|---|---|---|---|
| GW240531_040326, production | 40.1 | −0.42 | 3413 | 306 | 1.37 | not recorded |
| GW240531_040326, rerun | 47.7 | 2.86 | 3223 | 391 | 1.79 | 33.2 |
| GW240531_040326, cogwheel | 47.5 (largest log-likelihood) | 3.25 | | | | |
| GW240507_041632, production | 59.9 | 15.94 | 339 | 1208 | 1.87 | not recorded |
| GW240507_041632, rerun | 61.9 | 16.95 | 404 | 946 | 2.79 | 31.3 |

| Jensen–Shannon divergence [bits] | chirp mass | ln mass ratio | effective spin | distance | cos inclination |
|---|---|---|---|---|---|
| GW240531_040326, rerun against production | 0.023 | 0.017 | 0.015 | 0.053 | 0.021 |
| GW240531_040326, rerun against cogwheel | 0.125 | 0.045 | 0.091 | 0.073 | |
| GW240531_040326, production against cogwheel | 0.106 | 0.022 | 0.077 | 0.041 | |
| GW240507_041632, rerun against production | 0.003 | 0.015 | 0.009 | 0.004 | 0.004 |
| GW240531_040326, 2 × floor_ess (305 samples) | 0.119 | 0.126 | 0.134 | 0.126 | 0.120 |
| GW240507_041632, 2 × floor_ess (339 samples) | 0.086 | 0.107 | 0.116 | 0.114 | 0.099 |

## Wall time and memory

The design's rule that the wall time be at most 1.2 times production's fails: 1.31 times for
GW240531_040326 and 1.49 times for GW240507_041632. These timings cannot isolate the fix. The fix
adds work only in the setup stage, which took 44 s against 36 s (GW240531_040326) and 23 s
against 25 s (GW240507_041632).

For GW240531_040326 the comparison is not like for like: production loaded precomputed
incoherent results (its incoherent stage took 0.4 s), while the rerun computed them (2958 s).
Its coherent stage took 3218 s against production's 4605 s, with 135,896 templates surviving the
incoherent stage against 245,865.

For GW240507_041632 the rerun's coherent stage took 9022 s for 393 blocks of 512 templates, 23.0
s per block. On production's own inputs (409 blocks), production took at most 16.4 s per block
and an o4b-pe-paper rerun of those inputs (job 833282, 2026-11-26) 19.6 s per block, a spread of
20 % between two jobs on the same inputs. Peak memory was 33.2 and 31.3 GB, within the 128 GB
limit.

## Observations after the experiment

In GW240531_040326 the rerun's ln Z of 2.86 is within 0.4 of cogwheel's 3.25, against −0.42 in
production. In GW240507_041632 ln Z rose by 1.0 and the largest best fit by 2.0 nat; the request measured
losses of 0.4 to 1.9 nat in that run's samples before the fix.

## Limitations

Two runs were repeated, once each. The sampling-noise rule uses draws of the effective sample
size from production's posterior; it is not a measured spread between repeated runs. The wall times come from different hosts and are not timing benchmarks. Code
changes between production's commits and the fix commit other than the fix (masks of numerically
broken rows: dce2acd, 4516a13, 2130054) can drop rows; `mp_inference` does not log how many.

## Reproduction

From the `fix/rb-reference-time` worktree, `dot_pe` at 3950b09:

```bash
A=$PWD/artifacts/research/rb-reference-time/reruns
python3 research/lsf_submit.py --name e4_GW240531 --env dot-pe --cores 8 --mem-mb 128000 \
  --queue physics-medium --walltime-min 360 -- \
  $PWD/research/rb-reference-time/reruns/run_rerun.py --dotpe $PWD --event GW240531_040326 --out $A
python3 research/lsf_submit.py --name e4_GW240507 --env dot-pe --cores 8 --mem-mb 128000 \
  --queue physics-medium --walltime-min 360 -- \
  $PWD/research/rb-reference-time/reruns/run_rerun.py --dotpe $PWD --event GW240507_041632 \
  --out $A --extrinsic-from-production
# comparisons: see the commands in design.md; figures:
python research/rb-reference-time/reruns/figures.py research/rb-reference-time/reruns/figs
```

LSF jobs 143688 and 143689 (2026-12-05).
