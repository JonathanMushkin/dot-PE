# E1 design: coherent-stage log-likelihood against the exact one

Class: bug fix (protocol "Classification"). The problem experiment runs on the base commit (the
branch point of `fix/rb-reference-time`, `origin/size-limit` 2032732). The solution experiment runs
the same script, unchanged, on the fix commit. Request: the handoff
`o4b-pe-paper/dev/bestfit_offset/HANDOFF_dotpe_reference_time.md` (2026-12-05).

## Question

Is dot-PE's coherent-stage log-likelihood at a posterior row's drawn distance below the exact
log-likelihood at the same parameters, by more than 0.5 nat?

## Prediction (from the request)

1. Base commit: on the handoff and sweep sets, Δ (defined below) is negative, from about −0.25 to
   −9 nats. The fractional deficit δ (defined below; the request's "1 to 6 %") grows with the
   row's arrival-time offset from `tcoarse`. On the control set, |Δ| ≤ 0.5 nat.
2. Fix commit: |Δ| ≤ 0.5 nat on every row of every set ("within a few tenths of exact on every
   row, largest 0.4" in the request); (h|h) changes by less than 1e-6 relative.

Disproved if:
- on the base commit, Spearman's rank correlation between δ and the offset, over all rows of the
  handoff and sweep sets, is below 0.5;
- on the base commit, any control row has |Δ| > 0.5 nat;
- on the fix commit, any row has |Δ| > 0.5 nat;
- on the fix commit, any control row's Δ moves by more than 0.2 nat from its base value.

## Control

The control set: three production runs whose reference arrival time is within 2.4 ms of `tcoarse`
in every detector (`events.md`). There the suspected loss should be absent before the fix, and the
fix must not change the result. It comes first in every figure.

## Sets, rows and what is held fixed

Events: `events.json` (rules in `../choose_events.py`, fixed before any likelihood was computed):
1. handoff set: the six runs of the request;
2. control set: the three runs with the smallest m;
3. sweep set: six runs at the quantiles 1/6, ..., 6/6 of m.

Rows per run, from its production `samples.feather`:
1. the row with the largest `ln_posterior`;
2. the row with the largest `bestfit_lnlike`;
3. 20 rows drawn without replacement, `numpy.random.default_rng(0)`, with probability
   proportional to `weights`. In these runs `samples.feather` holds resampled posterior samples
   with `weights` all 1, so the draw is uniform over posterior samples;
4. for the handoff set only, the five rows of `three_routes.json` (its "top_weight" is row 0,
   the tie-break of equal weights).

Rows that coincide are kept once.

Swept variable: the dot-PE code (base or fix), through `--dotpe`. Held fixed: the runs, the rows,
the bank waveforms, the extrinsic samples, the event data and `par_dic_0` from each run's
`Posterior.json`, the exact route.

## Measure

Δ, per row, in nats: the log-likelihood at the row's drawn distance D from dot-PE's coherent-stage
route minus that from the exact route. It answers the question.

δ, per row, dimensionless: the fractional deficit of (d|h),

    δ = 1 − (d|h)_dotpe / (d|h)_exact.

Δ in nats scales with the signal-to-noise ratio squared, so its size across runs mixes the offset
with the SNR. δ does not, and it is the quantity whose dependence on the offset is tested.

### Log-likelihood at distance D

    lnL = (d|h)_1Mpc / D − (h|h)_1Mpc / (2 D²)

- (d|h)_1Mpc: the real part of the inner product of data and template at 1 Mpc.
- (h|h)_1Mpc: the template's norm at 1 Mpc.
- D: the row's `d_luminosity` in Mpc.

### dot-PE route

1. `LinearFree` and `CoherentLikelihoodProcessor` are built as the production code builds them,
   using the run's `Posterior.json` event data and `par_dic_0`, and the bank's `fbin` and `m_arr`.
   The summary weights come from `CoherentLikelihoodProcessor.__init__` → `get_summary`.
2. `response_dpe` and `timeshift_dbe` for the row's extrinsic sample e are recomputed with
   `ExtrinsicSampleProcessor.get_components`, from the run's `extrinsic_samples.feather`. The
   stored arrays are not used.
3. `LikelihoodCalculator.get_dh_hh_ieo` gives (d|h) and (h|h) for the bank template i at orbital
   phase index o.

### Exact route

cogwheel's `_compute_d_h` and `_compute_h_h` on the FFT grid with the `Posterior.json`
likelihood. They are evaluated at the row's standardized parameters in `samples.feather` (`WF_PARAMS`
of `three_routes.py`), at 1 Mpc. This is the route of `three_routes.py`.

## Glossary

- (d|h), (h|h): the noise-weighted inner products of the paper (arXiv:2507.16022, sec. II), at 1
  Mpc; columns `d_h_1Mpc`, `h_h_1Mpc`.
- relative binning: the approximation of (d|h) and (h|h) by sums over `fbin` of summary weights
  times the ratio of template to reference waveform (cogwheel `BaseRelativeBinning`).
- summary weights: `dh_weights_dmpb`, `hh_weights_dmppb` (`sample_processing.get_summary`).
- reference waveform h0: the waveform at `par_dic_0` from which the summary weights are built.
- `tcoarse`: `event_data.tcoarse`, the time of `tgps` within the data segment (cogwheel `EventData`).
- τ_de: the arrival time of extrinsic sample e in detector d, after `tcoarse`:
  t_geocenter_e + the geocentric delay of d at (lat_e, lon_e) (`compute_extrinsic_timeshift`).
- τ_ref,d: the reference arrival time in detector d after `tcoarse`:
  `par_dic_0["t_geocenter"]` + `time_delay_from_geocenter(d, ra, dec, tgps)`.
- m: the largest |τ_ref,d| over detectors of a run, in ms (`events.md`).
- offset of a row: max_d |τ_de| in ms, the largest arrival-time distance from `tcoarse` over
  detectors.
- standardized parameters: the physical parameters of a row after `inference.standardize_samples`.
- D, drawn distance: the row's `d_luminosity` [Mpc], drawn by dot-PE's postprocessing from the
  distance posterior of the row.
- i, e, o: the indices of the bank template, the extrinsic sample and the orbital phase on the grid
  of `n_phi` phases (`samples.feather` columns).
- `fbin`: the relative-binning frequencies of the bank (`bank_config.json`, 378 bins).
- `m_arr`: the azimuthal mode numbers of the bank, [2, 1, 3, 4].
- `n_phi`: the number of orbital phases of the run (`run_kwargs.json`, 100).
- `asd_drift`: the per-detector correction of the noise level (cogwheel `CBCLikelihood`).
- SNR: the optimal signal-to-noise ratio, sqrt((h|h)) at the row's distance.
- δ: the fractional deficit of (d|h), defined under "Measure".
- Spearman's rank correlation: the Pearson correlation of the ranks (`scipy.stats.spearmanr`).
- linear-free time shift: the time shift that aligns a bank template's (2,2) mode with the
  reference's (`get_relative_linfree_dt_from_waveform`).

## Figure chain

1. Control set: is Δ within 0.5 nat on each row? Scatter of Δ against the row's offset.
2. Handoff and sweep sets: is Δ below −0.5 nat? The same axes, colored by set.
3. All sets: does δ grow with the offset? Scatter of δ against the row's offset, with Spearman's
   rank correlation over the handoff and sweep rows in the caption.

The solution report has the same three figures on the fix commit.

## Confounders and how each is fixed

1. The production runs were made by different dot-PE commits. The measure recomputes both routes
   and does not use stored values, so it does not depend on them. The stored values are only used
   as a check: on the base commit, the handoff rows must reproduce `three_routes.json`
   "coherent_stage" to 0.01 nat. `report_figures.py` makes this check and the result is a row
   in `progress.md`.
2. The ASD drift of `LinearFree` and that of the `Posterior.json` likelihood could differ.
   `run_rows.py` requires them to be equal (relative 1e-6) and stops otherwise.
3. A template mismatch between the bank waveform and the row's standardized parameters would show
   up as Δ ≠ 0 in the controls as well. The script records, per row, the largest relative
   difference between the bank's parameters of template i and the row's, per bank column.
4. SNR: Δ in nats grows with the SNR at a fixed fractional loss. The offset dependence is tested
   on δ, which does not depend on the SNR.
5. The spline interpolation error of relative binning that is unrelated to time (bin resolution)
   is present in both commits and in the controls. The control figure measures it.

## Test code

`run_rows.py --dotpe PATH --event EVENT --out DIR`, one 1-core LSF job per event. The solution
runs use a committed fix (`dirty` false in the output). It writes
`rows_<event>.json`, with the dot-PE commit of PATH. `report_figures.py` makes the figures from a
directory of those files.
