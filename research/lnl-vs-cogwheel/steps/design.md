# E1 design: the step at which dot-PE's log-likelihood departs from the exact value

Class: bug fix, problem experiment (protocol "Classification"). It runs on dot-PE cf980d7, the
commit that made the runs below, on branch `lnl-vs-cogwheel` (from cf980d7). Request:
[`../REQUEST.md`](../REQUEST.md) (2026-12-12, o4a/o4b analysis session, by the user's instruction).
The weights question of the request is experiment E2, [`../weights/design.md`](../weights/design.md).

## Question

Between the exact log-likelihood of dot-PE's own likelihood object and the log-likelihood dot-PE
records for a posterior sample, which of the six steps listed under "Routes and steps" changes
the log-likelihood by more than 0.5 nat on more than 10 % of the posterior samples of a run?
If no single step does on a run, the answer names the step with the largest median absolute
change.

## Prediction (from the request)

The request reads the difference as a likelihood-computation problem, not a posterior-sampling
problem, and lists the start frequency of the waveform as ruled out ("What was ruled out",
o4b-pe-paper `dev/likelihood_sieve/xode_grid_check.md`). For the control run it records an "other
dot-PE" sieve term of +0.0.

1. On GW230529_181500 run_2 and GW230518_125908 run_3, the step that departs, or, if none does,
   the step with the largest median |c_k|, is a step of the computation of (d|h) and (h|h):
   step 2, 3, 4 or 6. It is not step 1 (the start frequency of the waveform) and not step 5 (the
   run's representation of the sample).
2. On the control run, no step departs.

"Departs" is defined under "Measure". Disproved if any of these holds, on GW230529_181500 run_2
or on GW230518_125908 run_3 for items 1 and 2:
1. step 1 departs, or carries the largest median |c_k|;
2. step 5 departs, or carries the largest median |c_k|;
3. any step departs on the control run.

## Control

GW230627_015337 run_2 (o4a-pe-paper). The rule, fixed before any value of this experiment was
computed: among the 31 dot-PE cf980d7 reruns of o4b-pe-paper `dev/seedpool_reruns/review.csv`,
the run of lowest detector-frame chirp mass (column `mchirp_dotpe`) whose "other dot-PE" term in
every row of `dev/likelihood_sieve/sieve.md` is within ±0.2. It has chirp mass 6.41, detectors H
and L, and "other dot-PE" +0.0. The rule picks the run closest in chirp mass to the runs under
test among those where the sieve saw no departure. It comes first in every figure. Its known
differences from the runs under test are confounder 6.

## Runs, samples and what is held fixed

Runs (o4a-pe-paper `artifacts/pe/dotpe/<event>/<run>`, all made by dot-PE cf980d7 on the GPU with
`row_selection="phase_marginalized_priority"`, `n_phi` 100, one bank each):
1. GW230627_015337 run_2, the control (detectors H and L);
2. GW230529_181500 run_2 (detector L only; chirp mass 2.03; bank approximant IMRPhenomXODE);
3. GW230518_125908 run_3 (detectors H and L; chirp mass 2.94).

Posterior samples per run: 200 rows of the run's `samples.feather`, drawn without replacement with
probability proportional to `weights` by `numpy.random.default_rng(0).choice` (o4b-pe-paper
`src/o4a_pe_paper/results_lib/gallery.py` `weighted_draws`, `n=200`, `seed=0`), the draw of
o4b-pe-paper `dev/bestfit_offset/cross_eval.py --n-posterior 200`. In these runs `weights` are all
1, so the draw is uniform over the posterior samples. Runs 2 and 3 thereby use the same samples as
the request's table.

Swept variable: the route (below), from 0 to 6. Held fixed: the runs, the samples, each sample's
parameters and drawn distance D, the event data, the bank waveforms and extrinsic samples of the
run, the bank's `fbin`, and `par_dic_0`, the gridded `fbin` and `asd_drift` of the run's
likelihood.

## Routes and steps

Each route gives (d|h) and (h|h) at 1 Mpc for a posterior sample; its log-likelihood is lnL (below)
at the sample's D. Route k differs from route k − 1 in one respect, and that difference is
step k.

0. Exact. cogwheel's `_compute_d_h` and `_compute_h_h` on the FFT grid, with the likelihood of the
   run's `Posterior.json`, at the sample's standardized parameters. The waveform is computed on
   the FFT grid, so it starts at the event's f_min (20 Hz). This is "exact dot-PE" of the
   request's table.
1. Exact from the bank's start frequency. As route 0, but the waveform at the detectors is
   computed on the union of the FFT grid and the bank's `fbin` and read at the FFT grid, so it
   starts at the bank's first frequency (15 Hz), as the bank waveforms do.
2. cogwheel's relative binning. The `Posterior.json` likelihood (cogwheel
   `RelativeBinningLikelihood` with the gridded `fbin` and the run's `par_dic_0`), its
   `_get_dh_hh_no_asd_drift` divided by `asd_drift`² and summed over detectors, at the sample's
   standardized parameters. The waveform is computed fresh at the gridded `fbin`.
3. dot-PE's relative binning on a fresh waveform. dot-PE's arithmetic, with the summary weights
   of `IntrinsicSampleProcessor.get_summary` (called by `CoherentLikelihoodProcessor`, built at
   the gridded `fbin` of its `LinearFree` object) and `LikelihoodCalculator.get_dh_hh_ieo`, on
   inputs built from the sample's standardized parameters: the harmonic modes of the waveform
   computed fresh at the gridded `fbin` as the bank computes them (`waveform_banks.get_waveform`:
   the sample's intrinsic parameters, with `l1`, `l2`, `f_ref`, `d_luminosity` and `phi_ref` from
   `config.DEFAULT_PARAMS_DICT`), with no linear-free time shift; the response and time shift of
   `ExtrinsicSampleProcessor.get_components` for `lat` = `dec`, `lon` from `ra`
   (`skyloc_angles.ra_to_lon` at the GMST of `tgps`), `psi` and the sample's `t_geocenter`; the
   phase index o, whose phase 2π o / `n_phi` is the sample's `phi_ref`.
4. Waveform at the bank's frequencies. As route 3, but the harmonic modes are computed at the
   bank's `fbin` (`bank_config.json`), as the stored bank waveforms are, and used in place of
   their values at the gridded `fbin`.
5. dot-PE's evaluation from (i, e, o). The same arithmetic on the run's own inputs: the stored
   bank waveform of template i (`load_amp_and_phase`, which applies its linear-free time shift
   from the run's cache), the response and time shift of extrinsic sample e from the run's
   `extrinsic_samples.feather`, and phase index o (the route of
   `../../rb-reference-time/coherent/run_rows.py`).
6. Stored. The sample's `d_h_1Mpc` and `h_h_1Mpc` in `samples.feather`, computed by the GPU
   kernel in the run.

Steps:
1. the start frequency of the waveform, 20 Hz to 15 Hz (route 0 to route 1);
2. relative binning with the gridded `fbin` and the run's `par_dic_0`, against the FFT-grid inner
   products of the same 15 Hz waveform (route 1 to route 2);
3. dot-PE's evaluation arithmetic against cogwheel's, on the same fresh waveform and the same
   parameters (route 2 to route 3): dot-PE's summary weights and their sums over `fbin`, its
   detector response and time shift from `lat`, `lon`, `psi` and `t_geocenter`
   (`compute_detector_responses`, `compute_extrinsic_timeshift` and the `tcoarse` factor of
   `get_components`), and its rotation of the harmonic modes to phase index o. A mismatch of the
   phase or sky conventions between dot-PE and cogwheel would appear at this step;
4. the frequencies at which the waveform is evaluated: the bank's `fbin` against the gridded
   `fbin` at which the summary weights, the reference waveform and the time shifts are evaluated
   (route 3 to route 4). In the three runs the two differ by up to 0.0021 Hz per frequency
   (confounder 8);
5. the run's representation of the sample, (i, e, o) with the stored bank waveform and its
   linear-free time shift, against the sample's standardized parameters with a fresh waveform at
   the same frequencies (route 4 to route 5). It contains the stored against the fresh waveform,
   and the time mapping of `inference.standardize_samples`, `t_geocenter` =
   `t_geocenter_linfree` minus the cached linear-free time shift of template i; the stored
   waveform carries the same time shift with the opposite sign, so the two enter together.
   Confounder 2 checks the time shift on its own;
6. the GPU kernel and the storage of its output, against dot-PE's CPU evaluation (route 5 to
   route 6).

The recorded `lnl` is lnL from route 6 at D (`dot_pe/inference.py`, `standardize_samples`), so the
request's "exact minus recorded" is minus Δ_6 (defined below). That equality holds by
construction; it is checked, not shown (confounder 5).

## Measure

### Log-likelihood at distance D

    lnL = (d|h)_1Mpc / D − (h|h)_1Mpc / (2 D²)

- (d|h)_1Mpc: the real part of the noise-weighted inner product of the data and the template at
  1 Mpc, divided by `asd_drift`² and summed over detectors.
- (h|h)_1Mpc: the noise-weighted norm of the template at 1 Mpc, divided by `asd_drift`² and
  summed over detectors.
- D: the posterior sample's `d_luminosity`, in Mpc.

### Departure from the exact value

    Δ_k = lnL_k − lnL_0

- lnL_k: lnL from route k, in nats.
- lnL_0: lnL from route 0, the exact value.

### Change at a step

    c_k = lnL_k − lnL_(k−1),   k = 1, ..., 6
    c_2..6 = lnL_6 − lnL_1

- c_k: the change of the log-likelihood at step k, in nats.
- c_2..6: the change over steps 2 to 6 together, the departure of the recorded value from the
  exact value of the 15 Hz waveform, in nats.

A change departs on a run if its absolute value exceeds 0.5 nat on more than 20 of the run's 200
posterior samples (more than 10 %). The threshold of 0.5 nat is the one of the reference-time
experiment (`../../rb-reference-time/coherent/design.md`); 10 % keeps a step that errs only on a
few samples from counting as the source of a shift of the bulk of the posterior.

## Glossary

- (d|h), (h|h): the noise-weighted inner products of the dot-PE paper (arXiv:2507.16022, sec. II),
  at 1 Mpc; columns `d_h_1Mpc`, `h_h_1Mpc`.
- lnL, Δ_k, c_k, c_2..6: defined under "Measure".
- route k, step k: defined under "Routes and steps".
- departs: defined under "Change at a step".
- exact value: route 0; the likelihood of the run's `Posterior.json` object evaluated by FFT-grid
  inner products, without relative binning.
- relative binning: the approximation of (d|h) and (h|h) by sums over `fbin` of summary weights
  times the ratio of template to reference waveform (cogwheel `RelativeBinningLikelihood`).
- summary weights: `dh_weights_dmpb`, `hh_weights_dmppb` (`sample_processing.py`,
  `IntrinsicSampleProcessor.get_summary`).
- reference waveform: the waveform at `par_dic_0`, from which the summary weights are built.
- `par_dic_0`: the reference parameters of the run's likelihood (`Posterior.json`).
- bank's `fbin`: the relative-binning frequencies of the bank (`bank_config.json`, 378
  frequencies from 15 to 1600 Hz in the three runs), at which the bank waveforms are computed.
- gridded `fbin`: the bank's `fbin` with each frequency rounded to the nearest frequency of the
  event data's FFT grid by cogwheel's `BaseRelativeBinning.fbin` setter
  (`likelihood/relative_binning.py`), as it is in `Posterior.json` and in dot-PE's `LinearFree`
  object.
- FFT grid: `event_data.frequencies` within `event_data.fslice`, from f_min to f_max of the event
  data.
- f_min: the lowest frequency of the event data used in the likelihood (20 Hz for the three runs).
- start frequency: the first frequency of the grid on which the waveform is computed; cogwheel's
  IMRPhenomXODE wrapper passes it to XODE as `f_lower`.
- IMRPhenomXODE: the precessing waveform model of the banks (`bank_config.json` `approximant`).
- harmonic modes: the waveform split by azimuthal number m (cogwheel
  `get_hplus_hcross(..., by_m=True)`; `m_arr` of the bank, [2, 1, 3, 4]).
- `asd_drift`: the per-detector correction of the noise level (cogwheel `CBCLikelihood`).
  `Posterior.json` does not store it: cogwheel recomputes it when the file is loaded
  (`RelativeBinningLikelihood._set_summary` calls `compute_asd_drift(par_dic_0)`, which is
  deterministic).
- linear-free time shift: the time shift that aligns a bank template's (2,2) mode with the
  reference's (`IntrinsicSampleProcessor.get_relative_linfree_dt_from_waveform`), cached per
  template in the run's `banks/<bank_id>/intrinsic_sample_processor_cache.json`.
- standardized parameters: the physical parameters of a posterior sample after
  `inference.standardize_samples` (columns `m1`, `m2`, `s1z`, `s2z`, `s1x_n`, `s1y_n`, `s2x_n`,
  `s2y_n`, `iota`, `l1`, `l2`, `f_ref`, `ra`, `dec`, `psi`, `phi_ref`, `t_geocenter`).
- i, e, o: the indices of the bank template, the extrinsic sample and the phase on the grid of
  `n_phi` phases (`samples.feather` columns).
- `n_phi`: the number of orbital phases of the run (`run_kwargs.json`, 100).
- D, drawn distance: the posterior sample's `d_luminosity` [Mpc], drawn by dot-PE's postprocessing
  from the distance posterior of the sample.
- posterior sample: a row of the run's `samples.feather`.
- recorded `lnl`: the column `lnl` of `samples.feather`.
- GPU kernel: dot-PE's coherent-stage computation on the GPU (`dot_pe_gpu/coherent.py`).
- chirp mass: the detector-frame chirp mass, in solar masses.
- SNR: the optimal signal-to-noise ratio of the search (`review.csv` column `snr`).
- "other dot-PE" term: the term of o4b-pe-paper `dev/likelihood_sieve/PLAN.md`, the exact
  log-likelihood of a row under dot-PE's likelihood minus dot-PE's relative-binned value with the
  reference at the arrival time.

## Figure chain

1. Control run: does any step change the log-likelihood by more than 0.5 nat? c_k against the step
   k = 1, ..., 6, and c_2..6 in a seventh column, one point per posterior sample, with ±0.5 nat
   marked. The caption gives, per column, the number of samples with absolute value above 0.5 nat
   and the median absolute value, and the median recorded `lnl` of the run.
2. GW230529_181500 run_2 and GW230518_125908 run_3: at which step does the log-likelihood depart
   from the exact value? The same axes, one panel per run, with the same caption contents.

## Confounders and how each is fixed

1. `asd_drift`: routes 0 to 5 use the `asd_drift` of the `Posterior.json` likelihood as loaded.
   The script requires the `asd_drift` of the `LinearFree` object of routes 3 to 5 to equal it
   (relative 1e-6) and stops otherwise. Route 6 is what the run computed; the run computed its
   `asd_drift` from the same `par_dic_0` by the same deterministic function.
2. The linear-free time shift of step 5: the script recomputes, with cf980d7, the linear-free time
   shift of template i from its stored waveform
   (`get_relative_linfree_dt_from_waveform` on `_load_amp_and_phase`) and records it against the
   sample's `t_geocenter_linfree` minus `t_geocenter`, which `standardize_samples` built from the
   cached value. It also records, per sample, the relative difference between the bank's
   parameters of template i and the sample's (which `standardize_samples` copies, so it shows
   only a wrong index), and whether the sample's `l1`, `l2` and `f_ref` equal
   `config.DEFAULT_PARAMS_DICT` (route 3 uses the defaults, as the bank does). The script stops
   if a sample's `l1`, `l2` or `f_ref` differs from the defaults, or if `t_geocenter_linfree`
   minus `t_geocenter` differs from the cached time shift by more than 1e-9 s. A recomputed time
   shift that differs from the cached one by more than 1e-7 s (a phase of 1e-3 rad at 1600 Hz)
   does not stop the script: it is a possible cause at step 5, and the report names it if present.
   The values are a row in `../progress.md`.
3. Waveform convergence: the exact value depends on IMRPhenomXODE's integration settings
   (`../../rb-heavy-templates/README.md`). They are held fixed: all routes use the waveform
   generators of the run's `Posterior.json` and bank configuration with cogwheel as installed in
   the conda env `o4a-pe`, where no XODE patch is active (`dot_pe/xode_settings.py` is absent in
   cf980d7). The question is about the exact value of dot-PE's own likelihood object as
   configured, not about the convergence of the waveform model; this is a limitation of the
   report.
4. Different samples than the request: the script checks that the recorded `lnl` and route 0 of
   each sample of runs 2 and 3 equal "recorded_lnl" and "exact_dotpe" of o4b-pe-paper
   `dev/bestfit_offset/cross_eval_<event>_<run>_posterior.json` to 0.01 nat, in the same order.
   The script writes its output and then exits with an error if not; the result is a row in
   `../progress.md`. The script also stops if route 0 computed from the harmonic modes differs
   from route 0 computed directly (`_get_h_f` without modes) by more than 1e-9 relative.
5. Recording: the recorded `lnl` must equal lnL of route 6 at D to 1e-6 nat. The script stops
   otherwise; a row in `../progress.md`, not a figure.
6. The control differs from the runs under test in three known ways:
   1. its waveform depends more on the start frequency: in o4b-pe-paper
      `dev/likelihood_sieve/xode_grid_check.md`, hplus of its production row with the largest
      stored best fit changes by 0.143 (relative, above 20 Hz) between the 15 Hz and 20 Hz starts,
      against 0.0016 and 0.0025 for the two runs under test. Prediction 2 may fail at step 1 for
      this reason; the report reads a departure there against this number;
   2. its SNR is 28, against 11 and 14, so a given relative error is a larger change in nats;
   3. the sieve terms of the rule come from its production run, not from run_2.
7. SNR in general: c_k in nats grows with the SNR at a fixed relative error. The threshold is in
   nats because the question is about nats of the posterior; the captions give each run's median
   recorded `lnl`.
8. Gridded against bank frequencies: the script requires the gridded `fbin` of `Posterior.json`
   and of the `LinearFree` object to be equal, and records the largest difference between the
   bank's `fbin` and the gridded `fbin` per run. Step 4 measures the effect of that difference;
   routes 2 and 3 use the gridded `fbin` throughout, so steps 2 and 3 do not contain it.

## Test code

`../evaluate.py --event EVENT --run RUN --out DIR`, one 1-core LSF job per run, with the dot-PE
of this worktree (cf980d7) on `sys.path` before the env's. It writes `samples_<event>_<run>.json`
with every route's (d|h), (h|h) and lnL per sample, the checks, and the values of E2.
`figures.py` in this folder makes the figures from those files.

## Note, 2026-12-12 (before any value)

The timing pilot (LSF job 552535) stopped at the script's check that the bank's `fbin` equals the
`fbin` of `Posterior.json`, before any route was computed. On all three runs the two differ by up
to 0.0021 Hz: cogwheel rounds `fbin` to the FFT grid when a relative-binning likelihood is built,
so dot-PE's summary weights, reference waveform and time shifts use the gridded `fbin`, while the
bank waveforms are computed at the bank's `fbin`. Route 3 put that difference inside step 4 (then
"representation"), mixed with the time mapping. Route 4 is inserted (waveform at the bank's
frequencies), so the difference is its own step; former routes 4 and 5 are now 5 and 6, and the
prediction's list of computation steps becomes 2, 3, 4 and 6 (representation: step 5). Nothing
else changes.
