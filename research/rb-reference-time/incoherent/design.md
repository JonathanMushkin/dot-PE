# E2 design: incoherent-stage maximum log-likelihood against the exact one

Class: bug fix. Problem experiment on the base commit (2032732), solution experiment on the fix
commit; same script. Request: the handoff, point 2 of "The fix to build" ("check whether its
summary weights have the same issue").

## Question

Is the incoherent stage's per-detector maximum log-likelihood of a template below the exact
maximum over the same time and orbital-phase grid, by more than 0.5 nat?

## Prediction (from the request)

The incoherent stage builds its summary weights with the same `get_summary` and the same
reference at `tcoarse`. Its time grid is centred on τ_ref,d (`inference.run_for_single_detector`).

1. Base commit: Δ_inc (defined below) is negative on the handoff and sweep sets, and its magnitude
   grows with |τ_ref,d|. On the control set, |Δ_inc| ≤ 0.5 nat.
2. Fix commit: |Δ_inc| ≤ 0.5 nat for every (template, detector).

Disproved if the fix commit has any |Δ_inc| > 0.5 nat, or if a control value moves by more than
0.2 nat between the commits.

## Control

The control set of `events.md`, as in E1. It comes first in every figure.

## Templates, detectors, and what is held fixed

- Runs: `events.json`, as in E1.
- Templates: the distinct (bank, i) of the E1 rows of the run.
- Detectors: every detector of the run.

Swept variable: the dot-PE code, through `--dotpe`. Held fixed: everything else, including n_t and
n_phi_incoherent (or n_phi) from `run_kwargs.json`.

## Measure

Δ_inc, per (template, detector), in nats: the dot-PE maximum minus the exact maximum.

### dot-PE maximum

`inference.run_for_single_detector`, as the incoherent stage calls it, with:
- the event data and `par_dic_0` of `Posterior.json`;
- the bank folder and its `fbin` and `m_arr`;
- the run's n_t and n_phi.

It returns lnL_i, the maximum over the time grid t, the orbital-phase grid o, and the
response-over-distance vector r of

    lnL(t, o, r) = Σ_p r_p (d|h_p)(t, o) − ½ Σ_pp' r_p r_p' (h_p|h_p')(o)

(`SingleDetectorProcessor.get_response_over_distance_and_lnlike`).

### Exact maximum

The same maximization on the same t and o grids, with exact inner products in place of the binned
ones.

1. The template on the FFT grid: `IntrinsicSampleProcessor.get_hplus_hcross_0` at the bank row's
   parameters (with `par_dic_0` filling any parameter the bank does not store), with
   `force_fslice=True`. The `tcoarse` factor is removed, and the template's linear-free time shift
   dt_i is applied as `exp(2πi f dt_i)`, as the bank convention requires (`load_amp_and_phase`).
   The largest relative difference between this waveform at `fbin` and the bank's is written to
   the output.
2. Per mode m and polarization p:
   - (d|h_mp)(t) = 4 df Σ_f blued_strain(f) conj(h_mp(f) e^{−2πi f t}) / asd_drift², complex, where
     t is the grid time including `tcoarse`. The real part is taken after the orbital-phase
     phasor, as in dot-PE;
   - (h_mp|h_m'p') = 4 df Σ_f h_mp conj(h_m'p') |wht_filter|² / asd_drift², with the off-diagonal
     mode pairs counted twice.
3. These go through the remaining steps of `get_response_over_distance_and_lnlike`: the phasors
   from `single_detector._get_phasors`, the 2×2 solve, and the maximum. These steps are copied into
   the script. The copy is checked to reproduce the dot-PE maximum exactly when given the binned
   inner products (logged, not reported).

## Glossary

The same as E1, and in addition:

- incoherent stage: Stage 2 of dot-PE, the per-detector maximization that selects templates for the
  coherent stage (`inference.collect_int_samples_from_single_detectors`).
- Δ_inc: the dot-PE maximum minus the exact maximum, for one template in one detector, in nats.
- |τ_ref,d|: the distance in ms of detector d's reference arrival time from `tcoarse`; the centre of
  the incoherent time grid.

## Figure chain

1. Control set: is Δ_inc within 0.5 nat? Scatter of Δ_inc against |τ_ref,d|, one point per
   (template, detector).
2. Handoff and sweep sets: is Δ_inc negative, and does it grow with |τ_ref,d|? The same axes.

The solution report has the same two figures on the fix commit.

## Confounders and how each is fixed

1. Template mismatch between the bank and the fresh waveform: the per-template difference is
   recorded. A template whose difference exceeds 1e-3 relative is reported as such, and kept.
2. The exact maximum and the dot-PE maximum may be reached at different grid points. That is
   intended, since the measure compares maxima on the same grid.

## Test code

`run_incoherent.py --dotpe PATH --event EVENT --rows DIR --out DIR`. The templates are read
from E1's `rows_<event>.json` in `--rows`; only (bank, i) are used. One 1-core LSF job per event.
