# Request: dot-PE and cogwheel give the same posteriors but different log-likelihood values

Date: 2026-12-12. From the o4a-pe-paper / o4b-pe-paper analysis session, by the user's instruction.
Analysis repos: `/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper` (O4a, GW23…)
and `.../o4b-pe-paper` (O4b, GW24… and GW25…). Paths below without a repo prefix are in
o4b-pe-paper. Do not edit the analysis repos or `/home/projects/barakz/jonatahm/dot-PE` (shared
checkout); work here, under `research/`, following `research/protocol.md`.

## The request

On the events reviewed so far, dot-PE and cogwheel agree on the posterior (chirp-mass medians
within 0.3 % on 30 of 31 events), yet the log-likelihood values the two codes attach to their
posterior samples differ. The user reads this as a likelihood-computation problem rather than a
posterior-sampling problem, but that is not proven. The task is to find out where the
log-likelihood difference comes from, in dot-PE's code, and to say whether it is a defect. The
analysis repos will use any evidence found along the way.

## What is already explained

Two mechanisms are known and handled; they are background, not the question.

- Relative-binning reference time. dot-PE placed the relative-binning reference at `tcoarse`;
  fixed in PR #26 (`research/rb-reference-time/`, merged into gpu-v2, cf980d7). All numbers in
  "What is not explained" come from runs made with cf980d7.
- asd_drift. Each code computes cogwheel's `compute_asd_drift(par_dic_0)` at its own reference
  parameters, so the two codes' likelihoods differ by a factor per detector, and the log-likelihood
  by an amount proportional to the log-likelihood. Handled by cogwheel reruns with dot-PE's
  asd_drift imposed (`--asd-drift-from`). Procedure and the GW230608_205047 example:
  `dev/bestfit_offset/likelihood_objects_GW230608_205047.md`, `asd_drift_posterior_*.md`.

## What is not explained

1. Recorded versus exact log-likelihood on dot-PE's own posterior samples (2026-12-11,
   `dev/bestfit_offset/cross_eval_<EVENT>_<run>_posterior.md` and `.json`, made by
   `dev/bestfit_offset/cross_eval.py --n-posterior 200`). Two hundred posterior draws per code are
   evaluated exactly (FFT inner products `_compute_d_h`, `_compute_h_h`, at the sample's own
   distance) under dot-PE's `Posterior.json` likelihood and cogwheel's `Sampler.json` likelihood,
   and compared with the `lnl` column each code recorded.

   | event, dot-PE run (o4a-pe-paper) | exact minus dot-PE's recorded lnl, dot-PE draws: 5 / 50 / 95 % | same for cogwheel's draws and cogwheel's recorded lnl | cogwheel object minus dot-PE object, same sample |
   |---|---|---|---|
   | GW230529_181500, run_2 | −0.35 / +2.06 / +3.04 | −0.03 / +0.00 / +0.03 | −0.29 |
   | GW230518_125908, run_3 | +0.13 / +0.80 / +1.18 | −0.03 / +0.00 / +0.02 | −0.05 |

   dot-PE's recorded value sits below the exact value of its own likelihood object, by an amount
   that varies from sample to sample (standard deviation 1.07 for GW230529_181500, 0.32 for
   GW230518_125908); cogwheel's recorded value equals its exact value. Reweighting dot-PE's draws
   by exp(exact − recorded) brings their median exact log-likelihood to 70.57 against cogwheel's
   70.77 for GW230529_181500 (from 69.30), and to 92.31 against 94.02 for GW230518_125908 (from
   92.13), so on GW230518_125908 a deficit of about 1.7 remains after the correction.

2. The likelihood sieve (`dev/likelihood_sieve/`: `README.md` for the result, `PLAN.md` for the
   term definitions, `sieve.md` for the table, `sieve.py`, per-event `results/*.json` with every
   evaluated row per detector, `asd_drift` and `par_dic_0` of both objects). On production runs
   (before cf980d7), the "other dot-PE" term, the exact value of a row under dot-PE's own
   likelihood minus dot-PE's binned value with the reference moved to the arrival time, is 2.9 for
   GW230529_181500, 0.6 for GW230518_125908 and GW230904_152545, −0.9 for GW240925_005809 (dot-PE
   above the exact value), and within ±0.2 on every other event in the sieve. The "other object" term (the
   two likelihood objects at the same parameters, asd_drift matched) is 0.0 on every event.

3. Posterior bulk versus posterior bulk across 31 reruns (`dev/seedpool_reruns/review.md`,
   `review.csv`, `review.py`; dot-PE cf980d7 on GPU, priority sampling). Weighted median of
   dot-PE's posterior lnl minus cogwheel's, against cogwheel's asd_drift-matched run where one
   exists: from −2.49 (GW230529_181500, 3.2 % of its best fit 77) and −2.18 (GW230518_125908) to
   +3.53 (GW230814_230901, best fit 896, dot-PE above). Chirp-mass medians agree to 0.3 % except
   GW230728_083628 (compared there with the cogwheel production run).

## What was ruled out

- Bank waveforms: stored, regenerated and freshly computed waveforms agree
  (`dev/likelihood_sieve/bank_waveform_check.md`).
- XODE frequency grid and start frequency: no effect at the level that matters
  (`dev/likelihood_sieve/xode_grid_check.md`).
- Event data: the strain and whitening filter inside both likelihood objects equal the clean data
  file (`dev/bestfit_offset/cross_eval.md`).

## Leads, not tested

- GW230529_181500 is the lowest-mass event of the set (chirp mass 2.03, long inspiral) and carries
  the largest error; GW230518_125908 (chirp mass 2.94) the next.
- The two codes' relative-binning reference parameters differ: for GW230529_181500, dot-PE's
  `par_dic_0` has masses 2.95 and 1.85, cogwheel's 3.71 and 1.52 (`dev/likelihood_sieve/
  results/GW230529_181500.json`). The bank waveforms use `fbin` from 15 to 1600 Hz in 378 bins,
  cogwheel 20 to 1600 Hz in 378 bins (all events).
- `research/rb-heavy-templates/README.md` here: a separate relative-binning error for heavy
  templates (GW231102_052214), also sample-dependent and also present in stored values.

## Artifacts

- dot-PE runs: `o4a-pe-paper/artifacts/pe/dotpe/<EVENT>/run_N/` (`samples.feather` with `lnl`,
  `d_h_1Mpc`, `h_h_1Mpc`; `prob_samples.feather`; `Posterior.json`; `run_kwargs.json`; banks under
  `artifacts/banks/ad_hoc/<EVENT>/bank_k`). GW230529_181500 run_2, GW230518_125908 run_3.
- cogwheel runs: `<repo>/artifacts/pe/cogwheel/<EVENT>/CartesianIntrinsicIASPrior/<EVENT>/run_N/`
  (`samples.feather`, `Sampler.json`); run_0 for both events above.
- Clean data: `<repo>/artifacts/data/clean_data/<EVENT>.npz`.
- Environment: conda env `o4a-pe` (`source /home/projects/barakz/jonatahm/miniconda3/etc/profile.d/
  conda.sh && conda activate o4a-pe`); LSF only, nothing on the login node.

## What would answer it

A problem report under `research/lnl-vs-cogwheel/` that names the step in dot-PE where its
recorded log-likelihood departs from the exact value of its own likelihood object on the samples
above, and whether that departure changes the posterior weights; or, if it does not come from
dot-PE's computation, the evidence that shows it.
