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

From the explorations (`../progress.md`, jobs 163077–163157): a bank waveform differs from the
converged one by δh with relative size ε, and the log-likelihood at the true parameters
changes by

    Δ ≈ Re(n | δh) / D − (δh | δh) / (2 D²),

a noise term with standard deviation ρ ε and a bias −ρ² ε² / 2 (n the noise, D the distance,
ρ the network signal-to-noise ratio). Before the fix, at ρ = 20, precessing templates with
ε(1e-3, 15 Hz) above about 0.05 have |Δ| above 1 nat in a fraction of cases that grows with ε;
the aligned-spin control does not. After the fix, the precessing templates' |Δ| is as small as
the control's.

Disproof: before the fix, no precessing template has |Δ| above the largest |Δ| of the control;
or after the fix, the fraction of precessing templates with |Δ| > 1 nat exceeds the control's
fraction by more than 2 percentage points.

## Control

Each template with its in-plane spins set to zero (aligned spins), in its own noise realization.
XODE computes aligned-spin waveforms without the precession integration (`waveLib.py`,
lines 224–260), so their Δ shows the relative-binning error and the noise term without any
tolerance error. It is not fixed by construction: the relative-binning error is measured, not
assumed. Shown first.

## Swept variable and fixed settings

Swept: the template, over 400 templates: the first 50 (in index order) of the 100 per bank of
`../xode-tolerance/` (same eight banks, same seed), so that ε(1e-3, 15 Hz) of each is known.

Between the problem and the solution run, only the dot-PE code changes (the commit is
recorded); the script, templates, noise and settings stay the same.

Fixed:
- data: detectors H and L, cogwheel's `asd_H_O3` and `asd_L_O3`, duration 120 s,
  20–1600 Hz (the O4a data start at 20 Hz), Gaussian noise with seed 1000 + 100 b + k for the k-th
  template of the b-th bank in the table of `../xode-tolerance/design.md` (b = 0 to 7; the
  control uses 5000 + 100 b + k), plus the signal;
- signal: the template's converged waveform (XODE tolerance 1e-6), at ra = 1.0, dec = 0.3,
  psi = 0.5, phi_ref = 0, t_geocenter = 0 (relative to tgps), distance set so that the network
  signal-to-noise ratio ρ = sqrt((h|h)) = 20;
- relative-binning reference (`par_dic_0`): the template's parameters with in-plane spins set
  to zero, with the signal's extrinsic parameters (production references are aligned-spin);
- bins: the bank's 378 `fbin`; waveform settings of the bank (`bank_config.json`);
- ASD drift 1 (the noise is drawn from the same ASD).

## Measure

### Log-likelihood error Δ

    Δ = lnL_dotPE − lnL_conv

- lnL_dotPE: dot-PE's coherent-stage log-likelihood at the template's parameters and the
  injected distance: summary weights from `IntrinsicSampleProcessor.get_summary`, the template
  at the bins from `waveform_banks.get_waveform` (the bank path, with dot-PE's XODE tolerance),
  aligned by `get_relative_linfree_dt_from_waveform`, response and time shift from
  `ExtrinsicSampleProcessor.get_components`, then `LikelihoodCalculator.get_dh_hh_ieo`;
- lnL_conv: (d|h) / D − (h|h) / (2 D²) summed over the full frequency grid, with h the
  converged waveform at the same parameters;
- in nats.

## Glossary

- IMRPhenomXODE, integration tolerance, start frequency, bank, template, in-plane spins, chip,
  ε(tol, f_s), converged waveform: as in `../xode-tolerance/design.md`.
- bank waveform: the template at the bins as dot-PE generates it for a bank
  (`dot_pe/waveform_banks.py`, `get_waveform`), with dot-PE's XODE tolerance; before the fix
  cogwheel's 1e-3.
- ρ: network signal-to-noise ratio sqrt((h|h)) of the signal.
- (a|b): the noise-weighted inner product 4 Δf Σ_f Re(a b*) / S(f), summed over detectors
  (`cogwheel.data.EventData`, `blued_strain`, `wht_filter`).
- D: luminosity distance of the signal.
- relative binning, summary weights, `par_dic_0`: as in `../../rb-reference-time/`.
- Δ: defined above.

## Figure chain

Problem report and solution report, the same figures on the same axes:
1. Control: how large is Δ for aligned-spin templates? (Δ per template against bank, points)
2. How large is Δ for the precessing templates, against their waveform error? (Δ against
   ε(1e-3, 15 Hz) from `../xode-tolerance/`, one point per template, colour by bank, lines at
   ±1 nat)
3. What fraction of templates has |Δ| > 1 nat, per bank, precessing and control? (summary)

## Confounders

- Relative-binning error: present in both routes' comparison; the control measures it, and the
  problem and solution runs share it.
- Waveform caching: the waveform generator's cache is turned off (`n_cached_waveforms = 0`), so
  the signal (tolerance 1e-6) and the template (dot-PE's tolerance) are separate XODE calls; the
  script sets the tolerance only around the signal call and restores dot-PE's value after it.
- Noise: one realization per template; the spread over templates stands for the spread over
  noise. The same seeds are used before and after the fix.
- XODE stalls: a call is cut at 300 s and the template recorded as failed (as in
  `../xode-tolerance/`).

## Compute

1-core LSF jobs, one per bank (50 templates, each with its control), `physics-medium`, 8 GB,
walltime 600 min (the per-template cost is a few seconds per XODE call, from
`../xode-tolerance/`). At most 8 jobs at once. Outputs under
`artifacts/research/rb-heavy-templates/likelihood/<problem|solution>/`.
