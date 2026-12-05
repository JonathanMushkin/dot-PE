# Design: IMRPhenomXODE waveform error against its integration tolerance

Class: measurement (`research/protocol.md`). Branch `fix/rb-heavy-templates`.

## Question

How far is an IMRPhenomXODE bank template, computed at a given integration tolerance and start
frequency, from the same template computed at a tight tolerance, across the templates of the
dot-PE banks?

The request (2026-12-05, after the explorations listed in `../progress.md`): continue the
research on the likelihood errors of GW231102_052214, with controlled experiments rather than
events, without weight on a few examples. The explorations found that cogwheel's tolerance
(1e-3) and the start frequency (15 Hz for banks, 20 Hz for the O4a event data) change some
precessing templates by tens of percent. This experiment measures how widespread that is.

No prediction: the request carries no hypothesis about the size or spread of the error.

## Swept variable and fixed settings

Swept: the integration tolerance, tol ∈ {1e-3, 1e-4, 1e-5}. The value 1e-3 is cogwheel's setting
(`cogwheel/waveform_models/xode.py`, `CONFIG`); XODE's own default is 2e-4
(`IMRPhenomXODE/precLib.py`, line 1908).

Each tolerance is evaluated at the two start frequencies in use, as two separate cases shown in
separate panels: 15 Hz (the first bin of every dot-PE bank) and 20 Hz (the first frequency of
the O4a event data, which cogwheel's own likelihood uses).

Fixed:
- waveform settings of the banks: IMRPhenomXODE, harmonic modes (2,2), (2,1), (3,3), (3,2),
  (4,4), `f_ref` 50 Hz, `phi_ref` 0, distance 1 Mpc, `l1` = `l2` = 0 (`dot_pe.config.DEFAULT_PARAMS_DICT`);
- the other XODE settings in cogwheel's `CONFIG` (`use_N4LO_prec`, `SEOB_22_cal`,
  `SEOB_HM_cal`) at their cogwheel values;
- frequency grid: 120 s spacing (1/120 Hz), up to 1600 Hz, as `dot_pe.config.EVENT_DATA_KWARGS`;
- the converged waveform: tol 1e-6, start 15 Hz.

## Templates

100 templates drawn at random (numpy `default_rng(0)`, without replacement) from each of eight
o4a-pe-paper banks, read only: `bank_47` (chirp mass 5.7–6.0), `bank_52` (8.4–9.5),
`bank_55` (13.7–18.8), `bank_56` (18.8–37.5), `bank_57` (37.5–175), `bank_58` (175–240),
`low_q_bank_57` and `very_low_q_bank_57` (37.5–175, mass ratio 0.14–0.37 and 0.05–0.14).
800 templates. Each template is used as drawn (precessing) and, as the control, with its
in-plane spins set to zero.

## Control

The same templates with in-plane spins set to zero (aligned spins). XODE integrates the
precession equations; if aligned-spin templates also show an error, the error is not specific
to precession, and the result is read differently. The control is shown first.

## Measure

### Waveform error ε

For a template computed at tolerance `tol` and start frequency `f_s`, against the converged
waveform of the same template:

    ε(tol, f_s) = sqrt( Σ_p Σ_f |h_p(f) − h_p^conv(f)|² / S(f) / Σ_p Σ_f |h_p^conv(f)|² / S(f) )

- h_p(f): plus (p = +) or cross (p = ×) polarization, summed over the harmonic modes, at
  frequency f, from XODE at (tol, f_s);
- h_p^conv(f): the same at tol 1e-6, f_s = 15 Hz;
- S(f): the power spectral density of cogwheel's `asd_H_O3`;
- the sums run over the 120 s grid from 20 Hz to 1600 Hz, the band the O4a data cover.

ε is dimensionless. ε = 0.01 means the waveform differs from the converged one by 1 % in
noise-weighted norm.

Resolution: ε of the waveform at tol 1e-6 and f_s = 20 Hz against the converged one is
recorded for every template. Differences below that value are not distinguished.

A template whose XODE call returns NaN at some setting is counted as a failure for that
setting and reported by number; it is not dropped silently.

## Glossary

- IMRPhenomXODE (XODE): the precessing waveform model used by the banks; cogwheel's interface
  `cogwheel/waveform_models/xode.py`, calling `get_hp_hc_each_prec_mode_f_sequence`.
- integration tolerance (tol): `atol` = `rtol` passed to `scipy.integrate.solve_ivp`, which XODE
  uses to integrate the precession equations (`precLib.py`, lines 2277–2307).
- start frequency f_s: the first frequency of the array passed to XODE; cogwheel sets
  `f_lower = f[0]` (`xode.py`).
- template: one row of a bank's `intrinsic_sample_bank.feather` (m1, m2, s1z, s2z, s1x_n,
  s1y_n, s2x_n, s2y_n, iota).
- in-plane spins: s1x_n, s1y_n, s2x_n, s2y_n (cogwheel's convention).
- converged waveform: tol 1e-6, f_s = 15 Hz (XODE returns NaN at 1e-7 in the explorations).
- ε: defined above.

## Figure chain

1. Control: for aligned-spin templates, how far from the converged waveform is each template at
   tol 1e-3, at f_s = 15 Hz and at f_s = 20 Hz? (scatter of ε(1e-3, 15) against ε(1e-3, 20),
   one point per template, colour by bank)
2. The same for the templates as drawn (precessing), same axes.
3. How does ε change with the tolerance? (ε of each template at tol 1e-3, 1e-4, 1e-5, one
   panel per start frequency, points per template, colour by bank)
4. What fraction of templates exceed ε = 1 % and ε = 10 %, per bank, at each tolerance and
   start frequency? (summary of figure 3)

## Confounders

- Waveform caching: cogwheel's `WaveformGenerator` caches waveforms by parameters. The script
  calls `compute_hplus_hcross_by_mode_xode` directly, so each setting is a fresh XODE call.
- `CONFIG` is a module-level dict; it is set before each call and the setting is recorded with
  the result.
- Grid: XODE's output at a frequency does not depend on the other requested frequencies
  (exploration job 163688), so the full grid gives the same values as the bins.
- Noise weighting: the O3 H1 ASD stands for a realistic sensitivity; ε with another ASD differs
  in its weights, not in which templates are affected. Stated as a limitation.

## Compute

One 1-core LSF job per bank (100 templates; 16 full-grid XODE calls each), `physics-short`,
8 GB, walltime 240 min. Outputs under `artifacts/research/rb-heavy-templates/xode-tolerance/`.
The same jobs record the timings of `../xode-cost/`.
