# Design: dot-PE log-likelihood with bank waveforms against converged waveforms

Class: bug fix (`research/protocol.md`): a problem experiment and a solution experiment, in
this folder. Branch `fix/rb-heavy-templates`.

## Question

At a precessing template's own parameters, does dot-PE's log-likelihood, computed with the
template's bank waveform, differ from the log-likelihood of the template's converged waveform
by more than 1 nat?

The request (2026-12-05): "please take the hands-off approach to fix this", "this" being the
likelihood errors of GW231102_052214 traced in `../progress.md` to IMRPhenomXODE's numerical
settings. Revised 2026-12-06 (see "Notes"): the cause is the few solver steps through which
XODE fits the precession angles, and the fix resamples the solver's output; this experiment measures
what the waveform error does to the log-likelihood, before and after the fix.

## Prediction

From the explorations (`../progress.md`, jobs 163077–163157). A bank waveform differs from the
converged one by δh. With data d = n + h_c (noise n, converged signal h_c) and the log-likelihood
at fixed parameters and distance D, the change is

    Δ = Re(n | δh) / D − (δh | δh) / (2 D²),

exact apart from the relative-binning error: a noise term with standard deviation ρ ε_det and a
bias −ρ² ε_det² / 2, where ε_det = sqrt((δh|δh) / (h_c|h_c)) is the network detector-strain error
of the bank waveform, computed by the script in each evaluation.

Before the fix, at ρ = 20, templates with ε_det above about 0.05 have |Δ| above 1 nat in a
fraction of cases that grows with ε_det; the control does not. After the fix, ε_det is below
0.005 (ρ ε_det ≤ 0.1 nat) in about 98 % of templates and their |Δ| is as small as the
control's. The rest, about 2 %, are templates whose XODE waveform jumps between tolerance 1e-6
and 1e-7 under any solver setting (7 of 400 exploration templates, `../progress.md`
2026-12-06 01:27): their ε_det is of order 0.3–1 and their |Δ| above 1 nat. This limitation
alone is expected to put about 2 % of templates above 1 nat, close to the 2-percentage-point
disproof threshold; the solution report attributes each template above 1 nat, using figure 4
and its ε_det. The 0.005 clause is new in the 2026-12-06 revision: it comes from explorations
165464–165501 (templates outside this set, written before this run; see "Notes"). The 0.05
threshold and the disproof clauses are unchanged from the approved version. This prediction
is written after the first problem run was looked at (`../progress.md`, 2026-12-06 01:06).

Disproof: before the fix, no template has |Δ| above the largest |Δ| of the control; or after the
fix, the fraction of templates with |Δ| > 1 nat exceeds the control's fraction by more than 2
percentage points. Each run is compared with its own control (the control's bank waveform
changes with the fix).

## Control

Each precessing template in the same noise realization, with the signal equal to its own bank
waveform: XODE with dot-PE's settings (tolerance and solver) on the full grid from the first
bin frequency (15 Hz),
kept at f ≥ 20 Hz (XODE's output depends only on the first frequency, job 163688). Then δh = 0,
and Δ of the control is the relative-binning error of that precessing template against the
aligned-spin reference, with its noise contribution, without any waveform error (δh = 0). It is not
fixed by construction: the relative-binning error of precessing templates against aligned-spin
references is not known. Shown first.

## Swept variable and fixed settings

Swept: the template, over 400 templates: the first 50 (in index order) of the 100 per bank of
`../xode-tolerance/` (same eight banks, same seed).

Between the problem and the solution run, only the dot-PE code changes: the script's
`--dotpe` argument points to a checkout without the fix (problem) or with it (solution), and
its commit is recorded. The script, templates, noise and settings stay the same. The script's
SHA-256 hash is recorded and must be the same in both runs.

The two checkouts:
- problem: worktree `~/dot-pe-future-rbheavy-base` at 382f384 (XODE as released through
  cogwheel: tolerance 1e-3, splines through the solver's steps);
- solution: branch `fix/rb-heavy-templates` at the commit that adds `dot_pe/xode_settings.py`
  (18deb5c) or a later one whose `git diff --stat 382f384.. -- dot_pe` lists only the fix's
  files: the solver's dense output resampled at 800 points per integration interval, tolerance
  1e-6, a solve that fails or exceeds 20000 right-hand-side evaluations repeated at a 10 times
  looser tolerance up to 1e-3. These settings were chosen from explorations 165464–165656 only
  (templates at positions 50–99, outside this set; `../progress.md`), before this experiment's
  runs, and checked by 165681–165688 (the committed fix on the same templates; six banks done
  before the runs, the two low-mass-ratio banks still running at submission).

Fixed:
- data: detectors H and L, cogwheel's `asd_H_O3` and `asd_L_O3`, duration 120 s,
  20–1600 Hz (the O4a data start at 20 Hz), Gaussian noise with seed 1000 + 100 b + k for the
  k-th template of the b-th bank in the table of `../xode-tolerance/design.md` (b = 0 to 7),
  the same seed for the template and its control, plus the signal;
- signal: generated with cogwheel's `WaveformGenerator` (not dot-PE's helpers), at ra = 1.0,
  dec = 0.3, psi = 0.5, phi_ref = 0, t_geocenter = 0 (relative to tgps), distance set so that
  the network signal-to-noise ratio ρ = sqrt((h|h)) = 20;
- relative-binning reference (`par_dic_0`): the template's parameters with in-plane spins set
  to zero, with the signal's extrinsic parameters (production references are aligned-spin);
- bins: the bank's 378 `fbin`; waveform settings of the bank (`bank_config.json`);
- ASD drift 1 (the noise is drawn from the same ASD).

## Measure

### Log-likelihood error Δ

    Δ = lnL_dotPE − lnL_exact

- lnL_dotPE: dot-PE's coherent-stage log-likelihood at fixed parameters: the template's
  intrinsic parameters, the signal's sky position and time, orbital phase φ = 0 (index 0 of
  `LikelihoodCalculator.phi_grid`) and the injected distance; not marginalized or maximized.
  Summary weights from `IntrinsicSampleProcessor.get_summary`, the template at the bins from
  `waveform_banks.get_waveform` (the bank path, with dot-PE's XODE settings: tolerance and solver), aligned by
  `get_relative_linfree_dt_from_waveform`, response and time shift from
  `ExtrinsicSampleProcessor.get_components`, then `LikelihoodCalculator.get_dh_hh_ieo`;
- lnL_exact: (d|h) / D − (h|h) / (2 D²) summed over the full frequency grid, with h the signal's
  own waveform (converged for the templates, the bank waveform for the control) at the same
  parameters;
- ε_det: computed in each "converged" evaluation from the bank waveform on the full grid (as
  the control signal) and the converged signal; the axis of figures 1 and 2 is ε_det of the
  problem run (the same template's value in both reports);
- in nats.

An evaluation that raises, exceeds the time limit, or gives a non-finite Δ is recorded as
failed and counted by number in figure 3. Templates without ε_det in the problem run are left
out of figures 1 and 2 and counted by number.

## Glossary

- IMRPhenomXODE, integration tolerance, start frequency, bank, template, in-plane spins:
  as in `../xode-tolerance/design.md`.
- solver step cap K: XODE's ODE solver (`scipy.integrate.solve_ivp`) limited to steps of at most
  1/K of each integration interval, so at least K steps; XODE fits the precession angles with
  splines through these steps.
- resampled output: the fix's alternative to a step cap (`dot_pe/xode_settings.py`): the solver
  takes its own steps, and its dense output is evaluated at evenly spaced points before XODE
  fits its splines.
- converged waveform: XODE at tolerance 1e-7 with K = K_c = 1600, set by the script for the
  signal call only; if an ODE solve fails at 1e-7 (seen for near-maximal spins), at 1e-6 with
  the same cap, recorded as `conv_tol`. Its error against 1e-7 with K = 3200 is not measured at
  K = 1600 (at K = 800: at most 1.5e-3, above the rule ε_conv ≤ 1e-3); templates with
  `conv_tol` = 1e-6 are marked in figures 2 and 4 and counted in both reports.
- bank waveform: the template at the bins as dot-PE generates it for a bank
  (`dot_pe/waveform_banks.py`, `get_waveform`), with dot-PE's XODE settings: before the fix,
  tolerance 1e-3 and no step cap; after it, the fix's settings (under "Swept variable and fixed
  settings").
- `fbin`: the 378 frequencies of a bank's relative binning (`bank_config.json`), from 15 Hz.
- lnL: log-likelihood ln p(d | parameters) up to a constant, (d|h) − (h|h)/2 for a waveform h at
  its distance; nat: its unit (natural logarithm).
- n, noise realization: the Gaussian noise drawn by `EventData.gaussian_noise` for a seed.
- ρ: network signal-to-noise ratio sqrt((h|h)) of the signal.
- (a|b): the noise-weighted inner product 4 Δf Σ_f Re(a b*) / S_d(f), summed over detectors d,
  with S_d the power spectral density of detector d (here from `asd_H_O3`, `asd_L_O3`;
  `cogwheel.data.EventData`, `blued_strain`, `wht_filter`).
- D: luminosity distance of the signal.
- ε_det: network detector-strain error, defined under "Prediction".
- linear-free time shift dt_rel: the time shift that `get_relative_linfree_dt_from_waveform`
  applies to a template so that its phase relative to the reference has no linear trend
  (cogwheel `BaseLinearFree`).
- ASD drift: cogwheel's per-detector correction of the noise level (`asd_drift`), set to 1.
- coherent stage: dot-PE's stage that evaluates intrinsic and extrinsic samples together
  (`coherent_processing.py`).
- relative binning, summary weights, `par_dic_0`: as in `../../rb-reference-time/`.
- Δ: defined above.

## Figure chain

Problem report and solution report, the same figures on the same axes:
1. Control: how large is Δ when the signal is the bank waveform itself? (Δ against
   ε_det of the problem run, one point per template, colour by bank, lines at ±1 nat)
2. How large is Δ when the signal is the converged waveform? (same axes)
3. What fraction of templates has |Δ| > 1 nat, per bank, signal converged and control?
   (summary of figures 1 and 2)
4. Solution report only: how large is the bank waveform's error after the fix? (ε_det of the
   solution run against ε_det of the problem run, one point per template, colour by bank, line
   at 0.005)

## Confounders

- Relative-binning error: present in Δ; the control measures it. It can change with the fix
  (the template and the reference waveform change), so each run is compared with its own
  control.
- XODE settings of the signal and the template: the fix changes the solver and tolerance
  dot-PE gives XODE. The script records every XODE call made through cogwheel's waveform
  generator with its tolerance, first frequency, solver (label), per solve the length of the
  output (`n_steps`: solver steps, or the 800 resampled points of dot-PE's solver), success
  and requested tolerance, and dot-PE's looser-tolerance repeats. The template is computed
  first; the control signal is computed with the template's recorded tolerance and dot-PE's
  solver. An evaluation fails if any call is unrecorded, if the converged signal is not at its
  settings or one of its solves failed, if the control signal differs from the template in
  tolerance, first frequency, solver or number of repeats, or if the solver cannot be
  identified.
- Error of the converged signal itself: measured by `../explore/xode_max_step.py` (jobs
  165494–165501) on templates outside this set; stated in the reports.
- Waveform caching: the generators' caches are off (`n_cached_waveforms = 0`).
- Start frequency: the converged signal, the template and the control all start at the first
  bin frequency (15 Hz) and are kept in the data band (20–1600 Hz).
- XODE's own retries: XODE lowers its tolerance by itself when its output is not finite or
  has too few points; such calls are flagged (`retried`), as are calls whose solver took fewer
  steps than the cap (`cap_short`), and both are counted in the reports.
- Isolation of the dot-PE change: both runs use the same script file (same SHA-256, also of
  `xode-tolerance/run_tolerance.py`, which it imports); the reports state
  `git diff --stat <problem>..<solution> -- dot_pe`, which must list only the fix's files; both
  checkouts must be clean (`dirty` false).
- Noise: one realization per template; the spread over templates stands for the spread over
  noise. The same seeds are used before and after the fix.
- XODE stalls: an evaluation (signal, reference and template XODE calls) is cut at 1200 s and
  recorded as failed ("timeout"); a killed job is resumed with `--first`.

## Limitations stated in advance

- The solution run tests freshly generated bank waveforms; production needs regenerated banks.
- O3 analytic ASDs, one sky position, ρ = 20.
- The converged signal has no evaluation limit: templates whose converged signal stalls time
  out (1200 s) and have no Δ in either run, so the fix's looser-tolerance repeat is not tested
  on them here (it is in `../explore/fix_check.py`); they are counted.
- Templates whose XODE waveform jumps between 1e-6 and 1e-7 (under "Prediction") are not
  fixed by the fix.

## Compute

1-core LSF jobs, one per bank (50 templates, each with its control), `physics-medium`, 8 GB,
walltime 720 min; pilots 165505 and 165506 took 27–34 s for two templates with their controls;
the first problem run took up to 7790 s for a bank (very_low_q_bank_57, with 1200 s timeouts).
At most 8
jobs at once. Outputs under `artifacts/research/rb-heavy-templates/likelihood/<problem|solution>/`.

## Notes

- 2026-12-05 22:42, before review: pilot job 164222 (bank_57 templates 60 and 61, outside the
  result set, `--pilot`) ran the first version of the script; its output is not used.
- 2026-12-05 22:50, before approval: after the review, pilot jobs 164388 (control route failed on
  a mask bug, fixed) and 164401 (same two templates) ran the revised script: about 6 s per
  template and control; the call record shows the converged signal at 1e-6 from 20 Hz, the
  control signal and both templates at 1e-3 from 15 Hz. Output not used.
- 2026-12-06 01:20, revision after the first problem run (jobs 164420–164427, commit 541cf6d):
  explorations 165461 and 165464–165471 (`../explore/xode_max_step.py`, templates outside this
  set) show that released XODE at tolerance 1e-6, the converged signal of the first version, is
  off by up to 7 % from waveforms computed with a solver step cap, and that the error is set by
  the number of solver steps more than by the tolerance. The first problem run therefore
  compared two unconverged waveforms; its output is kept as `likelihood/problem-v1/` and not
  reported as a result. Changes: converged signal at tolerance 1e-7 with K_c steps (the
  script's own cap, signal only); ε_det measured in the script; step cap and solver steps
  recorded per call; `--dotpe` selects the checkout. The problem run is repeated with the
  revised script on a checkout without the fix.
- 2026-12-06 01:45, K_c and the fix's settings, from explorations on templates outside this set
  (`../progress.md`): 1e-7 with K = 1600 against K = 3200 differs by at most 2e-4 (jobs
  165494–165501), meeting the rule ε_conv ≤ 1e-3 (ρ ε_conv ≤ 0.02 nat), so K_c = 1600. At 1e-7
  XODE's solver fails for some near-maximal spins and returns a finite wrong waveform
  (job 165581); the script records each solve's success and falls back to 1e-6 (1e-6 with
  K = 800 against 1e-7 with K = 3200: at most 1.5e-3). The fix's settings are given under
  "Swept variable and fixed settings"; resampling at 800 points with 1e-6 gave at most 6e-4
  (f_ref below f_ISCO) and 1.9e-3 (above) at 0.021 s per bins call (jobs 165555–165562),
  and the retry at a looser tolerance removes the stalls of jobs 165650 and 165656. Seven of
  400 exploration templates change by 0.3–0.9 between 1e-6 and 1e-7 under any cap; the fix
  does not remove this, and such templates are expected among the solution run's |Δ| > 1.
- 2026-12-06 04:40, after the runs, correction to the 01:45 note: "1e-7 with K = 1600 against
  K = 3200 differs by at most 2e-4" was read from 204 templates while jobs 165494–165501 were
  running. On all 353 templates with both (job 165501 stopped at 15 of 50), the difference is
  at most 1e-3 for 351, and 0.0015 and 0.026 for two (low_q_bank_57 569987, bank_58 855420; for
  the second, tolerance 1e-8 with K = 3200 also differs by 0.024). K_c was not changed; the
  reports state this.
