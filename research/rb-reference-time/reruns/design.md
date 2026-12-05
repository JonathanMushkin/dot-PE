# E4 design: reruns with the fix

Class: measurement of the fix's effect on two production runs, on the fix commit. Request: the
request's acceptance tests 2 and 3 (`HANDOFF_dotpe_reference_time.md`). They are two yes/no questions. Both are kept in one design and
one report, under separate headings, because the request states them as one acceptance step and
they share the code and the setup (decision row in `../progress.md`).

The production runs serve as the runs before the fix:
- GW240531_040326 `run_2` was made with dot-PE 6f6739f (its `timing.json`; adopted from
  `seed_experiment/GW240531_040326/seed_240531040328_drop15/run_0`);
- GW240507_041632 `run_6` with 4516a13.

`get_summary` is the same in both and in the base commit 2032732.

## Questions

1. GW240531_040326, the affected run: does the rerun's largest `bestfit_lnlike` reach the exact
   best fit of production's best row?
2. GW240507_041632, the control: are the rerun's five posterior marginals within sampling noise
   of production's?

## Prediction (from the request) and accept numbers, fixed before submission

1. GW240531, "best fit near cogwheel's". Accept if the rerun's max `bestfit_lnlike` ≥ 45.1 nat.
   - 45.58 nat is the exact distance-maximized log-likelihood, (d|h)² / (2 (h|h)) on the FFT
     grid, of production's largest-`bestfit_lnlike` row (E1 output,
     `rows_GW240531_040326.json`, code-independent).
   - 0.5 nat is E1's per-row tolerance.
   - cogwheel's largest `lnl` (47.54 nat) is reported alongside, without a threshold. cogwheel
     is not limited to the bank's templates, and its `lnl` is at the sampled distance, not
     maximized over distance.
2. GW240507, "posterior unchanged within sampling noise". Accept if, for each marginal, the JS
   divergence between rerun and production is at most 2 × floor_ess. floor_ess is the median JS
   between 20 pairs of independent draws of n_ess rows from production's `samples.feather`, with
   n_ess = min(`n_effective_i`, `n_effective_e`) of production (339 for this run).

## What is swept and what is held fixed

- Swept: the dot-PE code, production's commit against the fix commit.
- Held fixed, both runs: `run_kwargs.json` (banks, event data, n_ext, n_phi, n_t, block sizes,
  seed, `max_incoherent_lnlike_drop`, `size_limit`), `n_workers` = 7 and `profile` = True (as
  production's `timing.json`).
- GW240531: a full rerun, as the request asks. The incoherent selection and the extrinsic draw
  are redone with the production seed.
- GW240507: production's `extrinsic_samples.feather` is passed (`extrinsic_samples=`), so that
  the extrinsic draw is not a source of difference. The incoherent stage is redone, because the
  fix changes it (E2). This departs from protocol "Data and compute" (recycle both the incoherent
  stage and the extrinsic samples), as the decision row in `../progress.md` records.

## Runs

The production `run_kwargs.json` is copied, with these changes:
1. `rundir` is a new folder under `artifacts/research/rb-reference-time/reruns/`;
2. `event_dir` is removed;
3. "None" strings become None;
4. for GW240507, `extrinsic_samples` is production's file;
5. the dot-PE code is the fix commit, through `--dotpe`.

Keys that `mp_inference.run` no longer takes (`i_int_start`, `coherent_score_min_n_effective_prior`,
`n_phi_incoherent`) are dropped. They are listed in `rerun_info.json`; their production values
equal what the code now fixes internally.

Profile `pe`: 8 cores, 128000 MB, `physics-medium`, `-W` 6 h. Expected wall time from production
`timing.json`: 1.37 h (GW240531) and 1.87 h (GW240507).

## Measures

- max `bestfit_lnlike` over `samples.feather`, in nats.
- ln Z, `n_effective_i`, `n_effective_e` from `summary_results.json`, and Δ ln Z = rerun minus
  production.
- JS: the Jensen–Shannon divergence, in bits, between two runs' marginal histograms (50 bins over
  the pooled 0.5–99.5 percentile range) of `mchirp`, `lnq`, `chieff`, `d_luminosity` and
  `costheta_jn`. cogwheel's `samples.feather` has no `costheta_jn`, so there are four against
  cogwheel.
- floor_ess: defined under Prediction, item 2.
- Wall time (`rerun_info.json`) and peak memory (`bhist -l`). Handoff point 4, "no worse": wall
  time at most 1.2 × production's (node variation), and peak memory within the 128 GB job limit.
  Production's peak memory was not recorded.

## Glossary

- `bestfit_lnlike`: a row's log-likelihood maximized over distance (`samples.feather`).
- cogwheel `lnl`: the log-likelihood column of cogwheel's `samples.feather` for the same event
  (`o4b-pe-paper/artifacts/pe/cogwheel/GW240531_040326/CartesianIntrinsicIASPrior/GW240531_040326/run_1`).
- ln Z: `ln_evidence`, the log-evidence of the run.
- `n_effective_i`, `n_effective_e`: the effective numbers of intrinsic and extrinsic samples
  (`summary_results.json`).
- marginals: `mchirp` (chirp mass), `lnq` (log mass ratio), `chieff` (effective spin),
  `d_luminosity`, `costheta_jn`.
- JS, floor_ess: see Measures and Prediction.

## Figure chain

1. GW240531: where do the rerun's rows sit against production's? Histograms of `bestfit_lnlike`
   for production and the rerun, with 45.58 and cogwheel's 47.54 marked.
2. GW240531: did the posterior move? Marginals of production, the rerun and cogwheel, as one-
   dimensional histograms.
3. GW240507: are the marginals within noise? Marginals of production and the rerun.
4. Table, both runs: ln Z, n_eff, max `bestfit_lnlike`, JS and floor_ess per marginal, wall time
   and peak memory, for production, rerun and (GW240531) cogwheel.

## Confounders and how each is fixed

1. GW240531's incoherent selection and extrinsic draw change with the fix. Named, not removed (the
   request asks for a full rerun). Question 1 compares a maximum, which a different draw can lower.
   The threshold leaves 0.5 nat for that.
2. Code changes other than the fix, between production's commits and the fix commit. These are
   the masks of numerically broken rows: dce2acd and 4516a13 (non-positive (h|h), small best-fit
   distance) and 2130054 (incoherent bound, tolerance 20 nat). They drop only rows that are
   numerically broken. `mp_inference` does not log the count. dcf9ed9 (priority row selection)
   and f83123f (seed pool) change nothing at their defaults. Named as a limitation.
3. GW240507's incoherent selection changes with the fix. Named. Its effect is part of what the
   control tests.

## Commands

```bash
A=artifacts/research/rb-reference-time/reruns
python research/rb-reference-time/reruns/compare_runs.py \
  <o4b>/artifacts/pe/dotpe/GW240507_041632/run_6 $A/GW240507_041632 --ess 339 --json $A/cmp_GW240507.json
python research/rb-reference-time/reruns/compare_runs.py \
  <o4b>/artifacts/pe/dotpe/GW240531_040326/run_2 $A/GW240531_040326 --json $A/cmp_GW240531_prod.json
python research/rb-reference-time/reruns/compare_runs.py \
  <o4b>/artifacts/pe/cogwheel/GW240531_040326/CartesianIntrinsicIASPrior/GW240531_040326/run_1 \
  $A/GW240531_040326 --json $A/cmp_GW240531_cogwheel.json
```

n_ess = 339 is production's min(`n_effective_i` 339.27, `n_effective_e` 1208.4), rounded down.

## Note, 2026-12-05 (after results)

Names only, no change to the experiment. Groups of runs are named by what defines them ("the six
`bestfit_offset` runs", "the six runs at spread reference times", "the three control runs") in
place of the coined "handoff set", "sweep set" and "control set"; "fractional deficit δ" is now
"relative shortfall s"; a row's "offset" is now its "largest arrival time after `tcoarse`". The
user flagged the coined names as meaningless.

