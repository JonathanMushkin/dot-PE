# Design: IMRPhenomXODE waveform error against its integration tolerance

Class: measurement (`research/protocol.md`). Branch `fix/rb-heavy-templates`.

## Question

How far is an IMRPhenomXODE template, computed at a given integration tolerance, from the same
template computed at a tight tolerance, across eight o4a-pe-paper banks spanning detector-frame
chirp mass 5.7 to 240 solar masses?

The request (2026-12-05, after the explorations in `../progress.md`): continue the research on
the likelihood errors of GW231102_052214, with controlled experiments rather than events,
without weight on a few examples. The explorations found that cogwheel's tolerance (1e-3)
and the start frequency (15 Hz for banks, 20 Hz for the O4a event data) change some
precessing templates by tens of percent. This experiment measures how widespread that is.

No prediction: the request carries no hypothesis about the size or spread of the error.

## Swept variable and fixed settings

Swept: the integration tolerance, tol ∈ {1e-3, 1e-4, 1e-5}. The value 1e-3 is cogwheel's
setting (`cogwheel/waveform_models/xode.py`, `CONFIG`); XODE's own default is 2e-4
(`IMRPhenomXODE/precLib.py`, line 1908).

The start frequency f_s takes the two values in production use, 15 Hz (the first bin of every
dot-PE bank) and 20 Hz (the first frequency of the O4a event data, which cogwheel's own
likelihood uses), as two fixed cases in separate panels. It is not swept, and no conclusion
about f_s beyond these two values is drawn.

Fixed:
- waveform settings of the banks: IMRPhenomXODE, harmonic modes (2,2), (2,1), (3,3), (3,2),
  (4,4), f_ref = 50 Hz, phi_ref = 0, distance 1 Mpc, l1 = l2 = 0
  (`dot_pe.config.DEFAULT_PARAMS_DICT`);
- the other XODE settings in cogwheel's `CONFIG` (`use_N4LO_prec`, `SEOB_22_cal`,
  `SEOB_HM_cal`) at their cogwheel values;
- frequency grid: spacing 1/120 Hz, up to 1600 Hz, as `dot_pe.config.EVENT_DATA_KWARGS`;
- the converged waveform: tol 1e-6, f_s = 15 Hz.

## Templates

100 templates drawn at random (numpy `default_rng(0)`, without replacement) from each of eight
o4a-pe-paper banks, read only:

| bank | detector-frame chirp mass | mass ratio |
|---|---|---|
| `bank_47` | 5.7–6.0 | 0.37–1 |
| `bank_52` | 8.4–9.5 | 0.37–1 |
| `bank_55` | 13.7–18.8 | 0.37–1 |
| `bank_56` | 18.8–37.5 | 0.37–1 |
| `bank_57` | 37.5–175 | 0.37–1 |
| `bank_58` | 175–240 | 0.37–1 |
| `low_q_bank_57` | 37.5–175 | 0.14–0.37 |
| `very_low_q_bank_57` | 37.5–175 | 0.05–0.14 |

800 templates. The six chirp-mass banks run from bank_47 to the heaviest bank, bank_58; the
two low mass-ratio banks are those of GW231102_052214's templates. Banks lighter than bank_47
(chirp mass 2.0–4.5: bank_1, 21–27, 40, 41) are left out to keep the run to eight 1-core jobs;
their signals are longer and the pilot timed only bank_47 and bank_57. bank_1 also lasts longer
than the 120 s grid from 15 Hz. The low mass-ratio variants of the other chirp-mass banks are
not sampled.

## Control

No control. Aligned-spin templates bypass the precession integration in XODE
(`waveLib.py`, lines 224–260: when the in-plane spin parameter chip ≤ 1e-6, XODE calls
IMRPhenomXHM, which takes neither the tolerance nor `f_lower`), so neither the tolerance nor
the start frequency can change them.

## Measure

### Waveform error ε

For a template computed at tolerance tol and start frequency f_s, against the converged
waveform of the same template:

    ε(tol, f_s) = sqrt( Σ_p Σ_f |h_p(f) − h_p^conv(f)|² / S(f) / Σ_p Σ_f |h_p^conv(f)|² / S(f) )

- h_p(f): plus (p = +) or cross (p = ×) polarization, summed over the harmonic modes, at
  frequency f, from XODE at (tol, f_s);
- h_p^conv(f): the same at tol 1e-6, f_s = 15 Hz;
- S(f): the power spectral density of cogwheel's `asd_H_O3`;
- the sums run over the grid from 20 Hz to 1600 Hz, the band the O4a data cover.

ε is dimensionless. ε = 0.01 means the waveform differs from the converged one by 1 % in
noise-weighted norm.

Thresholds, fixed before results. For data close to the signal, a waveform error ε changes the
log-likelihood by up to about ρ²ε, with ρ the network signal-to-noise ratio. The figures mark
ε = 1/ρ² for ρ = 10 and ρ = 20, that is ε = 0.01 and ε = 0.0025: the errors that can shift the
log-likelihood by 1 nat at those signal-to-noise ratios.

Resolution: ε(1e-6, 20 Hz) against the converged waveform is recorded for every template.
Differences below that value are not distinguished.

A template whose XODE call raises an error or returns non-finite values at some setting is
counted as a failure for that setting and reported by number; it is not dropped silently. A
template whose converged waveform fails is excluded from every fraction, and the number of such
templates per bank is reported with figure 3. A template that fails at one setting is excluded
from that setting's fraction and reported by number.

## Glossary

- IMRPhenomXODE (XODE): the precessing waveform model of the banks; cogwheel's interface
  `cogwheel/waveform_models/xode.py`, calling `get_hp_hc_each_prec_mode_f_sequence`.
- integration tolerance (tol): `atol` = `rtol` in cogwheel's `CONFIG`; XODE passes them to
  `scipy.integrate.solve_ivp` for the forward integration of the precession equations from
  f_ref, and 2× and 4× them for the two backward integrations down to 0.99·min(f_lower, f_ref)
  (`precLib.py`, lines 1899–1910, 2277–2307).
- start frequency f_s: the first frequency of the array passed to XODE; cogwheel sets
  `f_lower = f[0]` (`xode.py`).
- bank: a dot-PE template bank folder (`intrinsic_sample_bank.feather`, `bank_config.json`,
  waveforms), generated by `dot_pe/waveform_banks.py`.
- template: one row of a bank's `intrinsic_sample_bank.feather` (m1, m2, s1z, s2z, s1x_n,
  s1y_n, s2x_n, s2y_n, iota).
- detector-frame chirp mass: (m1 m2)^(3/5) / (m1 + m2)^(1/5), in solar masses; mass ratio
  q = m2/m1 ≤ 1 (bank limits `mchirp_min`, `mchirp_max`, `q_min`, `q_max` in `bank_config.json`).
- in-plane spins: s1x_n, s1y_n, s2x_n, s2y_n, the spin components orthogonal to the orbital
  angular momentum in cogwheel's convention (`cogwheel.waveform.inplane_spins_xy_n_to_xy`).
- chip: XODE's in-plane spin parameter (`waveLib.py`, line 221).
- harmonic mode (l, m): a spherical-harmonic component of the waveform; the banks use
  (2,2), (2,1), (3,3), (3,2), (4,4).
- f_ref, phi_ref: the frequency (50 Hz) at which the spins and the orbital phase (0) are
  defined.
- S(f), `asd_H_O3`: the amplitude spectral density of LIGO Hanford in O3 shipped with cogwheel
  (`cogwheel.data`), squared.
- ρ: network signal-to-noise ratio, sqrt((h|h)).
- converged waveform: tol 1e-6, f_s = 15 Hz (XODE returns NaN at 1e-7 in the explorations).
- ε: defined above.

## Figure chain

1. How far from the converged waveform is each template at tol 1e-3 (cogwheel's setting), at
   f_s = 15 Hz and at f_s = 20 Hz? (scatter of ε(1e-3, 15) against ε(1e-3, 20), one point per
   template, colour by bank, lines at ε = 0.01 and 0.0025)
2. How does ε change with the tolerance? (ε of each template at tol 1e-3, 1e-4, 1e-5, one
   panel per start frequency, points per template, colour by bank, same lines)
3. What fraction of templates exceed ε = 0.01 and ε = 0.0025, per bank, at each tolerance and
   start frequency? (summary of figure 2)

## Confounders

- Waveform caching: cogwheel's `WaveformGenerator` caches waveforms by parameters. The script
  calls `compute_hplus_hcross_by_mode_xode` directly, so each setting is a fresh XODE call.
- `CONFIG` is a module-level dict; it is set before each call.
- Grid: XODE's output at a frequency does not depend on the other requested frequencies
  (exploration job 163688), so the full grid gives the same values as the bins.
- Time and phase: ε is not optimised over time or phase shifts; it is an upper bound on the part
  of the error that survives marginalisation. Both waveforms share phi_ref at f_ref = 50 Hz.
- Noise weighting: the O3 H1 ASD stands for a realistic sensitivity; ε with another ASD differs
  in its weights. Stated as a limitation.

## Compute

1-core LSF jobs, `physics-short`, 8 GB, at most 20 at once. Each bank's 100 templates are
split into chunks (`--first`, `--last`) sized from a pilot (seed 99, 2 templates each of
bank_47 and bank_57, not part of the results); chunk size and walltime are fixed in a dated note
below before submission. Results are appended per template, so a killed job keeps the finished
templates. Outputs under `artifacts/research/rb-heavy-templates/xode-tolerance/`. The same jobs
record the timings of `../xode-cost/`.

## Notes

- 2026-12-05 (before any result of this experiment): pilot jobs 163829 and 163830 (seed 99,
  2 templates each of bank_57 and bank_47, not part of the results) took 4 to 8 s per
  template for the error part and 0.005 to 0.25 s per call on the bins. Chunk size: one job per
  bank (100 templates), walltime 120 min. The pilot also showed ε(1e-6, 20 Hz) exactly 0,
  where a direct check (job 163835) gives a relative difference of about 5e-5: XODE returns
  single-precision values, and the squared differences underflowed. The script now casts to
  double precision before any arithmetic.
- 2026-12-05 22:39 (results exist for five banks; the measure, templates and settings are
  unchanged): jobs for bank_58, low_q_bank_57 and very_low_q_bank_57 stalled for about 55 min
  on single templates, after seconds per template before. XODE repeats its integration with
  tolerance × 0.3 while its output is not finite (`waveLib.py`, `while not all_finite`), which
  can run without end. Each XODE call is now cut at 300 s and recorded as a failure
  ("timeout") for that setting. The three jobs were stopped and resumed from the stalled
  template (`--first`); results already written are kept.
- 2026-12-06 01:55, after all results: the reference of this measurement, XODE as released at
  tolerance 1e-6, is not converged. Explorations 165461–165562 (`../explore/xode_max_step.py`,
  `../progress.md`) show it differs from step-capped waveforms by up to 7 %, and that XODE's
  error is set by the few solver steps through which it fits the precession angles, more than
  by the tolerance. ε here is therefore the distance to another unconverged waveform, and the
  question "which tolerance?" no longer decides the fix. The data are kept; no report is
  written from them. The fix's waveform error and cost are measured instead by
  `../explore/fix_check.py` (jobs 165681–165688) and stated in the likelihood reports.
