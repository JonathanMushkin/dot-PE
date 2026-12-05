# E2 design: incoherent-stage maximum log-likelihood against the exact one

Class: bug fix. Problem experiment on the base commit (2032732), solution experiment on the fix
commit; same script. Request: `HANDOFF_dotpe_reference_time.md`, point 2 of "The fix to build" ("check whether its
summary weights have the same issue").

## Question

Is the incoherent stage's per-detector maximum log-likelihood of a template below the exact
maximum over the same time and orbital-phase grid, by more than 0.5 nat?

## Prediction (from the request)

The incoherent stage builds its summary weights with the same `get_summary` and the same
reference at `tcoarse`. Its time grid is centred on τ_ref,d (`inference.run_for_single_detector`).

1. Base commit: Δ_inc (defined below) is negative in the six `bestfit_offset` runs and the six
   runs spanning 12 to 87 ms. The relative shortfall s_inc grows with |τ_ref,d|. In the
   three control runs, |Δ_inc| ≤ 0.5 nat.
2. Fix commit: |Δ_inc| ≤ 0.5 nat for every (template, detector).

Disproved if:
- on the base commit, Spearman's rank correlation between s_inc and |τ_ref,d|, over all
  (template, detector) pairs of the six `bestfit_offset` runs and the six runs spanning 12 to 87 ms, is below 0.5;
- on the base commit, any control pair has |Δ_inc| > 0.5 nat;
- on the fix commit, any pair has |Δ_inc| > 0.5 nat;
- a control value moves by more than 0.2 nat between the commits.

## Control

The three control runs of `events.md`, as in E1. It comes first in every figure.

## Templates, detectors, and what is held fixed

- Runs: `events.json`, as in E1.
- Templates: the distinct (bank, i) of the E1 rows of the run.
- Detectors: every detector of the run.

Swept variable: the dot-PE code, through `--dotpe`. Held fixed: everything else, including n_t and
n_phi_incoherent (or n_phi) from `run_kwargs.json`. None of the 15 runs sets `n_phi_incoherent`,
so n_phi = 100 is used, and n_t = 128.

## Measure

Δ_inc, per (template, detector), in nats: the dot-PE maximum minus the exact maximum. It answers
the question.

s_inc, dimensionless: the relative shortfall −Δ_inc / (exact maximum). It is the quantity whose
dependence on |τ_ref,d| is tested, because Δ_inc scales with the SNR squared at a fixed fractional
loss.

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

1. The template on the FFT grid (`fslice`): the bank's own waveform call,
   `WaveformGenerator.get_hplus_hcross(f, par, by_m=True)` (`waveform_banks.get_waveform`), at
   the bank row's parameters completed as the bank completes them (`config.DEFAULT_PARAMS_DICT`,
   with `f_ref` from `bank_config.json`). It carries no `tcoarse` factor.
   - The template's linear-free time shift dt_i is applied as `exp(2πi f dt_i)`, as the bank
     convention requires (`load_amp_and_phase`). dt_i comes from the same single-detector
     processor's `cached_dt_linfree_relative`.
   - The output records the largest relative difference at `fbin` between this dt-shifted fresh
     waveform and the dt-shifted bank waveform that `run_for_single_detector` loaded.
2. Per mode m and polarization p:
   - (d|h_mp)(t) = 4 df Σ_f blued_strain(f) conj(h_mp(f) e^{−2πi f t}) / asd_drift², complex, where
     t is the grid time including `tcoarse`. The real part is taken after the orbital-phase
     phasor, as in dot-PE;
   - (h_mp|h_m'p') = 4 df Σ_f h_mp conj(h_m'p') |wht_filter|² / asd_drift², with the off-diagonal
     mode pairs counted twice.
   The binned replica uses the likelihood's `fbin` (`LinearFree.fbin`), which cogwheel snaps to
   the FFT grid, not the bank config's list.
3. These go through the remaining steps of `get_response_over_distance_and_lnlike`: the phasors
   from `single_detector._get_phasors`, the 2×2 solve, and the maximum. These steps are copied into
   the script. The copy is checked to reproduce the dot-PE maximum exactly when given the binned
   inner products (logged, not reported).

## Glossary

The same as E1, and in addition:

- incoherent stage: Stage 2 of dot-PE, the per-detector maximization that selects templates for the
  coherent stage (`inference.collect_int_samples_from_single_detectors`).
- Δ_inc: the dot-PE maximum minus the exact maximum, for one template in one detector, in nats.
- s_inc: the relative shortfall −Δ_inc / exact maximum.
- t grid: n_t = 128 times spaced by `event_data.times[1]`, centred on τ_ref,d + `tcoarse`
  (`inference.run_for_single_detector`).
- r: the detector response divided by the distance, the 2-vector over polarizations p that the
  incoherent stage maximizes over.
- phasors: exp(−i m φ_o) for (d|h) and exp(i (m − m') φ_o) for (h|h), with φ_o on the grid of
  n_phi orbital phases (`single_detector._get_phasors`).
- `blued_strain`, `wht_filter`, df: cogwheel `EventData`'s data divided by the PSD, its whitening
  filter, and its frequency resolution.
- dt_i: the linear-free time shift of template i.
- |τ_ref,d|: the distance in ms of detector d's reference arrival time from `tcoarse`; the centre of
  the incoherent time grid.

## Figure chain

1. Three control runs: is Δ_inc within 0.5 nat? Scatter of Δ_inc against |τ_ref,d|, one point per
   (template, detector).
2. Handoff and six runs spanning 12 to 87 mss: is Δ_inc below −0.5 nat? The same axes.
3. All runs: does s_inc grow with |τ_ref,d|? Scatter of s_inc against |τ_ref,d|, with Spearman's
   rank correlation over the pairs of the six `bestfit_offset` runs and the six runs spanning 12 to 87 ms in the caption.

The solution report has the same three figures on the fix commit.

## Confounders and how each is fixed

1. Template mismatch between the bank and the fresh waveform: the per-template difference is
   recorded. A template whose difference exceeds 1e-3 relative is reported as such, and kept.
2. The exact maximum and the dot-PE maximum may be reached at different grid points. That is
   intended, since the measure compares maxima on the same grid.
3. SNR: as in E1, the dependence on |τ_ref,d| is tested on s_inc.

## Test code

`run_incoherent.py --dotpe PATH --event EVENT --rows DIR --out DIR`. The templates are read
from E1's `rows_<event>.json` in `--rows`; only (bank, i) are used. One 1-core LSF job per event.

## Note, 2026-12-05 (after results)

Names only, no change to the experiment. Groups of runs are named by what defines them ("the six
`bestfit_offset` runs", "the six runs spanning 12 to 87 ms", "the three control runs") in
place of the coined "handoff set", "sweep set" and "control set"; "fractional deficit δ" is now
"relative shortfall s"; a row's "offset" is now its "largest arrival time after `tcoarse`". The
user flagged the coined names as meaningless.

## Note, 2026-12-05 (after results), figure 4

Added after the user read the before and after figures as different sets of samples: the
solution report gets a fourth figure, each sample's (or combination's) error after the fix
against its error before, with the no-change diagonal. Every figure's title now names the code
it shows (before the fix, dot-PE 2032732; after the fix, dot-PE 3950b09). No measure, sample or
threshold changes.


## Note, 2026-12-05 (after results), ten control runs

At the user's request ("you must test at least 10"), the control group grows from three to ten
runs: the seven pool runs with the next-smallest largest reference arrival time (2.5 to 3.2 ms),
appended by `choose_events.py --extra-controls 7`. The other twelve runs are unchanged. The
seven new runs go through the same test on both commits; the prediction and disproof clauses
for control runs apply to all ten.
