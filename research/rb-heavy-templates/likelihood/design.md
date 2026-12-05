# Design: dot-PE log-likelihood with bank waveforms against converged waveforms

Class: bug fix (`research/protocol.md`): a problem experiment and a solution experiment, in
this folder. Branch `fix/rb-heavy-templates`.

## Question

At a precessing template's own parameters, does dot-PE's log-likelihood, computed with the
template's bank waveform, differ from the log-likelihood of the template's converged waveform
by more than 1 nat?

The request (2026-12-05): "please take the hands-off approach to fix this", "this" being the
likelihood errors of GW231102_052214 traced in `../progress.md` to IMRPhenomXODE's integration
tolerance. `../xode-tolerance/` measures the waveform error; this experiment measures what it
does to the log-likelihood, before and after the fix.

## Prediction

From the explorations (`../progress.md`, jobs 163077–163157). A bank waveform differs from the
converged one by δh. With data d = n + h_c (noise n, converged signal h_c) and the log-likelihood
at fixed parameters and distance D, the change is

    Δ = Re(n | δh) / D − (δh | δh) / (2 D²),

exact apart from the relative-binning error: a noise term with standard deviation ρ ε_det and a
bias −ρ² ε_det² / 2, where ε_det = sqrt((δh|δh) / (h_c|h_c)) is the network detector-strain error,
approximated here by ε(1e-3, 15 Hz) of `../xode-tolerance/`.

Before the fix, at ρ = 20, precessing templates with ε(1e-3, 15 Hz) above about 0.05 have
|Δ| above 1 nat in a fraction of cases that grows with ε; the control does not. After the fix,
the precessing templates' |Δ| is as small as the control's.

Disproof: before the fix, no template has |Δ| above the largest |Δ| of the control; or after the
fix, the fraction of templates with |Δ| > 1 nat exceeds the control's fraction by more than 2
percentage points.

## Control

Each precessing template in the same noise realization, with the signal equal to its own bank
waveform: XODE at dot-PE's tolerance on the full grid from the first bin frequency (15 Hz),
kept at f ≥ 20 Hz (XODE's output depends only on the first frequency, job 163688). Then δh = 0,
and Δ of the control is the relative-binning error of that precessing template against the
aligned-spin reference, with its noise contribution, without any tolerance error. It is not
fixed by construction: the relative-binning error of precessing templates against aligned-spin
references is not known. Shown first.

## Swept variable and fixed settings

Swept: the template, over 400 templates: the first 50 (in index order) of the 100 per bank of
`../xode-tolerance/` (same eight banks, same seed), so that ε(1e-3, 15 Hz) of each is known.

Between the problem and the solution run, only the dot-PE code changes (the commit is
recorded); the script, templates, noise and settings stay the same. The script's SHA-256 hash is
recorded and must be the same in both runs.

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
  `waveform_banks.get_waveform` (the bank path, with dot-PE's XODE tolerance), aligned by
  `get_relative_linfree_dt_from_waveform`, response and time shift from
  `ExtrinsicSampleProcessor.get_components`, then `LikelihoodCalculator.get_dh_hh_ieo`;
- lnL_exact: (d|h) / D − (h|h) / (2 D²) summed over the full frequency grid, with h the signal's
  own waveform (converged for the templates, the bank waveform for the control) at the same
  parameters;
- in nats.

An evaluation that raises, exceeds the time limit, or gives a non-finite Δ is recorded as
failed and counted by number in figure 3. Templates without ε(1e-3, 15 Hz) in
`../xode-tolerance/` (failed or timed out there) are left out of figure 2 and counted by number.

## Glossary

- IMRPhenomXODE, integration tolerance, start frequency, bank, template, in-plane spins, chip,
  ε(tol, f_s), converged waveform: as in `../xode-tolerance/design.md`.
- bank waveform: the template at the bins as dot-PE generates it for a bank
  (`dot_pe/waveform_banks.py`, `get_waveform`), with dot-PE's XODE tolerance; before the fix
  cogwheel's 1e-3.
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
   ε(1e-3, 15 Hz), one point per template, colour by bank, lines at ±1 nat)
2. How large is Δ when the signal is the converged waveform? (same axes)
3. What fraction of templates has |Δ| > 1 nat, per bank, signal converged and control?
   (summary of figures 1 and 2)

## Confounders

- Relative-binning error: present in Δ; the control measures it, and the problem and solution
  runs share it.
- Tolerances of the signal and the template: the fix changes only the tolerance dot-PE passes
  to XODE. The script records every XODE call made through cogwheel's waveform generator with
  its tolerance and first frequency. The template is computed first; the control signal is
  computed at the tolerance recorded for the template's own XODE call. An evaluation fails if
  any call is unrecorded, if the converged signal is not at 1e-6, or if the control signal
  differs from the template in tolerance or first frequency.
- Waveform caching: the generators' caches are off (`n_cached_waveforms = 0`).
- Start frequency of the signal: the converged signal starts at 20 Hz, the converged waveform
  of `../xode-tolerance/` at 15 Hz; ε(1e-6, 20 Hz) ≈ 5e-5 (exploration 163835), so ρ ε ≈ 1e-3
  nat, below resolution.
- Noise: one realization per template; the spread over templates stands for the spread over
  noise. The same seeds are used before and after the fix.
- XODE stalls: an evaluation (signal, reference and template XODE calls) is cut at 1200 s and
  recorded as failed ("timeout"); a killed job is resumed with `--first`.

## Limitations stated in advance

- The solution run tests freshly generated bank waveforms; production needs regenerated banks.
- O3 analytic ASDs, one sky position, ρ = 20.

## Compute

1-core LSF jobs, one per bank (50 templates, each with its control), `physics-medium`, 8 GB,
walltime 600 min; the pilot (job 164222) took about 5 s per template and control. At most 8
jobs at once. Outputs under `artifacts/research/rb-heavy-templates/likelihood/<problem|solution>/`.

## Notes

- 2026-12-05 22:42, before review: pilot job 164222 (bank_57 templates 60 and 61, outside the
  result set, `--pilot`) ran the first version of the script; its output is not used.
- 2026-12-05 22:50, before approval: after the review, pilot jobs 164388 (control route failed on
  a mask bug, fixed) and 164401 (same two templates) ran the revised script: about 6 s per
  template and control; the call record shows the converged signal at 1e-6 from 20 Hz, the
  control signal and both templates at 1e-3 from 15 Hz. Output not used.
