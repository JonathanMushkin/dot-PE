# E4 design: full reruns with the fix

Class: measurement of the fix's effect on two production runs, on the fix commit. Request: the
handoff's acceptance tests 2 and 3.

The production runs serve as the base-commit runs. They were made with 4516a13, whose
`get_summary` is identical to that of the base commit 2032732 (see `../progress.md`, row
"branch").

## Questions

1. GW240531_040326 `run_2`, the affected run: is the rerun's largest `bestfit_lnlike` within 1 nat
   of cogwheel's largest `lnl`, 47.5? Production's is 40.1.
2. GW240507_041632 `run_6`, the control: is each of the five posterior marginals of the rerun
   within sampling noise of production?

Each is a yes/no answer, and the two are reported in the same report under separate headings.
Δ ln Z and the marginal shifts are also stated for GW240531, against production and against
cogwheel, as the request asks, without a threshold.

## Prediction (from the request)

1. GW240531: "best fit near cogwheel's".
2. GW240507: "posterior unchanged within sampling noise". The loss there was 0.4 to 1.9 nat in
   the request's rows.

Accept and reject numbers, fixed before submission:

1. GW240531: accept if max `bestfit_lnlike` ≥ 46.5.
2. GW240507: accept if every marginal's Jensen–Shannon divergence against production is at most
   max(0.02 bits, 2 × the bootstrap floor). This is the regime-1 rule of
   `research/acceptance/compare.py`, copied into `compare_runs.py`.

## Runs

The production `run_kwargs.json` is copied, with three changes:
1. `rundir` is a new folder under `artifacts/research/rb-reference-time/reruns/`;
2. `event_dir` is removed;
3. the dot-PE code is the fix commit, through `--dotpe`.

As in production (`o4a_pe_paper.pe_lib.dotpe.run_dotpe`), `n_workers` = 7 and `profile` = True.
Keys that `mp_inference.run` no longer takes are dropped and listed in `rerun_info.json`, with
their values. Profile `pe`: 8 cores, 128000 MB, `physics-medium`, `-W` 6 h. Expected wall time
from production `timing.json`: 1.37 h (GW240531) and 1.87 h (GW240507). Expected peak memory: at
most production's, within the 128 GB cap.

The seed is the production seed. The extrinsic draw depends on the templates that the incoherent
stage selects, and these can change with the fix, so the rerun is not like-for-like row by row.

## Measures

- max `bestfit_lnlike` over `samples.feather`, in nats.
- ln Z: `summary_results.json` `ln_evidence`, and its difference from production.
- JS: the Jensen–Shannon divergence, in bits, between two runs' marginal histograms (50 bins over
  the pooled 0.5–99.5 percentile range) of `mchirp`, `lnq`, `chieff`, `d_luminosity` and
  `costheta_jn`. Its bootstrap floor is the median JS between 20 pairs of bootstrap resamples of
  the reference run (`compare.py`'s `js_pair`).
- Wall time (`rerun_info.json`) and peak memory (`bhist -l`), against production (handoff
  point 4).

## Glossary

- `bestfit_lnlike`: a row's log-likelihood maximized over distance (`samples.feather`).
- cogwheel `lnl`: the log-likelihood column of cogwheel's `samples.feather` for the same event.
- ln Z: the log-evidence of the run.
- n_eff: `n_effective_i`, `n_effective_e` of `summary_results.json`, reported alongside ln Z.
- marginals: `mchirp` (chirp mass), `lnq` (log mass ratio), `chieff` (effective spin),
  `d_luminosity`, `costheta_jn`.

## Figure chain

1. GW240531: where do the rerun's rows sit against production's? Histograms of `bestfit_lnlike`
   for production and the rerun, with cogwheel's largest `lnl` marked.
2. GW240531: did the posterior move? Marginals of production, the rerun and cogwheel, as one-
   dimensional histograms.
3. GW240507: are the marginals unchanged? Marginals of production and the rerun, with JS and floor
   in a table.

## Confounders and how each is fixed

1. The incoherent selection and the extrinsic draw can change with the fix. This is named, not
   removed: the request asks for full reruns. The control's sampling-noise rule absorbs draw noise
   at the bootstrap-floor level.
2. Code differences other than the fix between 4516a13 and the fix commit: the incoherent-bound
   mask (`likelihood_calculating.incoherent_bound_mask`, tolerance 20 nat), which drops rows whose
   best fit exceeds the incoherent bound. It can only remove numerically broken rows. The count
   of rows it removes is not logged by `mp_inference`, so this is named as a limitation.
