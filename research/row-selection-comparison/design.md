# Design: is phase marginalization alone enough to undo the row limit's truncation?

Class: feature (`research/protocol.md`, "Classification"). Two selection rules that dot-PE does
not have, (b) and (c) below, are added on this branch only (not to be merged) and compared with
the two it has, (a) and (d), against cogwheel's posterior.

## Request

The user (2026-12-08): "given that we have completed [...] samples in many events where the
priority sampling was deemed important, could we reuse them to produce a plot where: (a) we have
just the old procedure, of keeping 10^7 top samples and drawing from them (b) apply phase
marginalization, then keep the top 10^7 samples and draw (c) perform priority sampling without
phase marginalization (d) do both phase marginalization and priority-sampling. then plot the
"cornerplots" of some 2 parameters, say distance, log-likelihood for each? this will justify not
taking just the phase marignalziation." Then: cogwheel's samples as the reference; full banks;
all rules on the GPU, linked in one job.

## Question

On events where the old rule (a) places the posterior of luminosity distance and best-fit
log-likelihood away from cogwheel's and rule (d) does not, does rule (b), phase marginalization
alone, also place it away from cogwheel's?

## Prediction

The request carries the hypothesis "this will justify not taking just the phase
marginalization", i.e. that (b) is not enough. Prediction: on every judged event (defined below),
(b) is **above** B' (defined below).

Reason, per event, from the production runs (`summary_results.json`, `n_distance_marginalizations`
/ 10^7; `select_events.py`, `events.json`): 2.1 × 10^3 (GW230911_195324), 3.0 × 10^3
(GW230707_124047), 4.1 × 10^3 (GW230712_090405) and 4.1 × 10^3 (GW230814_061920) rows pass the
cut for every row kept. Phase marginalization makes the 10^7 limit cover roughly ten times as many
rows, which still leaves a few hundred rows passing for each one kept. In best-fit log-likelihood, cogwheel's 5 %
quantile lies 11.8 to 20.4 below the largest value on these events, and the lowest b among
production's posterior samples 6.9 to 13.6 below it (`events.json`, from the production and
cogwheel samples); a tenfold larger budget lowers that floor by a few units only. So (b) is
expected above B' through its 5 % best-fit log-likelihood quantile; the distance quantiles are the
less certain part.

Reading: the prediction holds if (b) is above B' on every judged event; it is disproved if (b)
is within B' on any judged event; otherwise (some judged event undetermined, none within) it is not
decided. With fewer than two judged events the question is reported as unanswered (a null
result); no events are added without a dated note in this design.

Rule (c) carries no prediction; it is reported.

## References in place of a control

(a) is the negative reference (the truncation the question is about) and (d) the positive one
(the rule that undoes it, o4b-pe-paper P3). They define the judged events; no separate control is
needed.

## Glossary

- **Row**: one template (intrinsic sample of a bank), one extrinsic sample (sky position,
  polarization, time) and one phase of the grid of `n_phi` = 100 phases.
- **Pair**: one template and one extrinsic sample, with all their phases.
- **Best-fit log-likelihood** b (`bestfit_lnlike`): the log-likelihood of a row at the distance
  that maximizes it, (d|h)^2 / (2 (h|h)) for (d|h) > 0, else 0 (`thin_coherent.run_thin_iblock`).
  For a cogwheel sample, from its `lnl` and `h_h` (h_h at the sample's distance):
  (d|h) = lnl + h_h / 2, b = (d|h)^2 / (2 h_h) for (d|h) > 0, else 0 (`common.b_of`, the
  function of P2/P3, dot-PE branch `research`, `research/row-limit/test_mass_below_floor.py`).
- **Weight of a row**: distance-marginalized likelihood × intrinsic prior weight × extrinsic prior
  weight (each prior weight = prior / proposal), divided by the bank's number of rows (phases ×
  extrinsic samples × all templates of the bank) (`ln_posterior`, `mp_inference._run_coherent_mp`).
- **Cut**: within one block of templates (i-block), the extrinsic samples are processed in blocks
  of `blocksize`; a row is discarded if its b is not above the largest, over earlier extrinsic
  blocks, of (that block's largest b − 20) (`max_bestfit_lnlike_diff` = 20, the default; production
  `run_kwargs.json` does not set it) (`thin_coherent.run_thin_iblock`; GPU
  `coherent.running_thresholds`).
- **Size limit**: 10^7 samples (`size_limit`), applied per i-block (at most
  max(50 000, 2 × size limit / number of i-blocks), `thin_coherent.MIN_OUTPUT_PER_BLOCK`), per bank
  and across banks.
- **The four rules** (`row_selection`, `dot_pe/priority_sampling.py`):
  - (a) `bestfit`: a sample is a row; at each trim the samples of highest b are kept; weights
    unchanged.
  - (b) `phase_marginalized_bestfit` (new): a sample is a pair; its weight is the sum of the
    weights of its rows that passed the cut, and one of these phases is drawn with probability
    proportional to its weight; at each trim the pairs of highest pair b (the largest b over the
    pair's rows that passed the cut) are kept; weights unchanged. The pair b keeps (a)'s ranking
    statistic and changes only the unit from row to pair, so that (b) differs from (a) by the
    phase marginalization alone. Alternatives not used: ranking by the pair's weight (which mixes
    in the prior weights) or by its phase- and distance-marginalized likelihood.
  - (c) `priority` (new): a sample is a row; each row gets u uniform in (0, 1] and the priority
    weight / u; at each trim the samples of largest priority are kept; a sample's threshold is the
    largest priority dropped from any group containing it (its i-block, its bank, all banks),
    whatever the order of arrival, and its final weight is max(weight, threshold) (priority
    sampling, Duffield, Lund & Thorup 2007, J. ACM 54, 32).
  - (d) `phase_marginalized_priority`: samples as in (b), selection and weights as in (c).
- **ln Z**: the log evidence, `ln_evidence` in `summary_results.json`.
- **n_effective, n_effective_i, n_effective_e**: (Σw)^2 / Σw^2 over the final samples, over the
  weights summed per template, and over the weights summed per extrinsic sample
  (`get_n_effective_total_i_e`).
- **Posterior samples**: min(n_effective / 2, 10^4) draws from the final kept samples, with
  replacement, with probability equal to the normalized final weight; distance drawn from each
  sample's distance posterior (`inference.postprocess`). This draw is not seeded
  (`prob_samples.sample` without `random_state`), so a rerun gives other draws.
- **IAS prior**: the prior of the production runs (dot-PE's banks and extrinsic proposal; cogwheel
  `CartesianIntrinsicIASPrior`). No reweighting to another prior here.
- **Quantile shift s** of one parameter at level q ∈ {5, 50, 95 %}: (dot-PE's weighted q-quantile
  − cogwheel's) / (cogwheel's 95 % quantile − its 5 % quantile), dimensionless; weighted quantile
  `common.wquantile` (P2 `analyze.py::wquantile`).
- **S**: the largest |s| over luminosity distance d_L and b and the three levels
  (`common.shift_table`).
- **Bootstrap range of S**: the 16 to 84 % range of S over 200 resamples, dot-PE samples resampled
  by template (bank_id, i), cogwheel's by sample (`common.S_with_range`, P2 `S_with_range`).
- **B'**: the largest S, with this definition (d_L and b, IAS prior), between production dot-PE
  and cogwheel on the 28 baseline events of o4b-pe-paper P2
  (`p2_cross_code/baseline_events.txt`), where the row limit removes little
  (`calibrate_band.py`, `band.json`). It replaces P2's B, which is over four other parameters and
  two priors and never included b. Value: see "Band" below.
- **Above / within / undetermined**: a rule is above B' on an event if both its S and the 16 % end
  of its S range exceed B', within if both its S and the 84 % end are at or below B', undetermined
  otherwise. (S is a maximum, so its bootstrap range lies slightly above it; requiring both keeps
  that offset from favouring either verdict.)
- **Judged event**: one of the four where (a) is above B' and (d) within B', in this experiment's
  own runs. Other events are reported and not judged.

## Swept variable and what is held fixed

Swept: the rule, (a) to (d).

Fixed for the four runs of an event:
- dot-PE commit (this branch), the GPU runner `dot_pe_gpu.run.run`, one GPU job;
- the event data, banks, `n_ext`, `n_phi`, `n_t`, `blocksize`, `single_detector_blocksize`, seed,
  `size_limit`, `max_incoherent_lnlike_drop` and `mchirp_guess` of the production run
  (`run_kwargs.json`; the other production settings are at their defaults);
- the incoherent selection and the extrinsic samples, recycled from the production run for all four
  rules (`load_inds`, `inds_path`, `extrinsic_samples`; protocol "Data and compute"), so that only
  the coherent stage is rerun, and (a)'s S can be set beside production's and (d)'s beside P3's;
- prior: IAS.

## Events

Rule (`select_events.py`, LSF job 313836, `events.json`), applied to o4b-pe-paper
`dev/priority_sampling/p3_compromised/results.json` and `events.csv` (existing runs, not of this
experiment): of P3's judged events (`summary.judged`) without the bank-edge cause
(`summary.bank_envelope_cause` false), 67, those where the production run is above B' and P3's
priority-sampling rerun (rule (d)) within B', with S over (d_L, b), IAS prior, and its bootstrap
range as defined above. This keeps 62. Chosen: the four with the shortest production wall time
(`production_wall_h`):

| event | production run | production wall time [h] | banks | n_ext | production S | P3 rule (d) S |
|---|---|---|---|---|---|---|
| GW230911_195324 | o4a-pe-paper run_0 | 0.9 | 2 | 2048 | 0.642 (0.638–0.645) | 0.030 (0.022–0.040) |
| GW230707_124047 | o4a-pe-paper run_0 | 1.6 | 2 | 3072 | 0.754 (0.751–0.758) | 0.039 (0.033–0.047) |
| GW230712_090405 | o4a-pe-paper run_2 | 2.1 | 1 | 3072 | 0.473 (0.467–0.485) | 0.097 (0.092–0.110) |
| GW230814_061920 | o4a-pe-paper run_0 | 2.2 | 2 | 2048 | 0.471 (0.467–0.476) | 0.028 (0.029–0.043) |

cogwheel runs: the `cogwheel_run` of each event in P3's results file. The selection uses
production and P3 runs made before the relative-binning reference-time fix (PR #26); this
experiment's runs have the fix, which is why the judged events are defined from its own runs.

Pilot (outside the result set): the eligible event with the shortest wall time among those not
chosen whose n_ext equals the largest of the chosen (3072): GW230609_010824 (o4a-pe-paper run_0,
6 banks, n_ext 3072, 4.5 h), all four rules in one GPU job, to measure wall time and device and
host memory. It is larger than the chosen events, so its wall time bounds theirs. Its posteriors
are not reported.

## Band

B' = 0.175 (`calibrate_band.py`, LSF job 312540, `band.json`), set by GW230628_231200 (bootstrap
range 0.161 to 0.185); the next largest are 0.169 (GW240428_225440) and 0.161 (GW231020_142947).
It is computed before any run of this experiment, from production and cogwheel samples only.

## Measure

Per event and rule: S against cogwheel with its bootstrap range (dimensionless), and the verdict
above / within / undetermined against B'. n_effective, ln Z and n_effective_e appear in the
figure legends.

## Figure chain

1. For GW230911_195324: what do the four rules' posteriors of d_L and b look like against
   cogwheel's? Four panels, one per rule, each with the 50 % and 90 % regions and the 1-D marginals
   of the rule and of cogwheel overlaid, the 5/50/95 % quantiles marked on the marginals, and the
   rule's n_effective and ln Z in the legend.
2. The same for GW230707_124047, GW230712_090405 and GW230814_061920 (one figure each).
3. Across events: S per rule and event with its bootstrap range, and B' as a line.

## Known confounders and how each is fixed

- Random draws in (b), (c), (d) and in the final draw: one run per rule, as a production run is;
  the bootstrap range covers the finite number of posterior samples, not the spread between
  selection seeds. Stated as a limitation.
- GPU and CPU: (a) and (d) on the GPU agree with the CPU code (`tests/gpu`); (b) and (c) get the
  same kind of tests (`tests/gpu/test_row_selection_modes_gpu.py`) before any run.
- Code version: all four rules use one commit, with the reference-time fix; the recycled
  incoherent selection was made without it and is the same for the four.
- The events are the four with the shortest production runs: o4a events with 1 or 2 banks and
  the lowest ratios of rows passing the cut to rows kept among those eligible (2.1 × 10^3 to
  4.1 × 10^3). They are the case most favourable to rule (b); the answer applies to these events.
  Stated as a limitation.
- B' is from production runs without the reference-time fix; the fix shifts b on events with
  large arrival-time offsets (rb-reference-time reports). Stated as a limitation.

## Code and tests (before any run)

- `dot_pe/priority_sampling.py`: the modes (b) and (c), with helpers for the ranking column, the
  trim and the final weight; `thin_coherent.py`, `mp_inference.py`, `inference.py` use them.
- `dot_pe_gpu/coherent.py`, `coherent_stage.py`: (b) from the existing phase-marginalization kernel,
  ranked by the pair maximum of b from pass 1 (equal to the maximum over the pair's accepted rows);
  (c) as two kernel modes: a pass computing each pair's largest row priority, then emission of the
  rows whose priority is at least the (k+1)-th largest of these, so that the k kept rows and the
  largest dropped priority are all emitted.
- CPU tests (`tests/test_row_selection_modes.py`): the helpers; the unbiasedness of row priority
  sampling through nested trims (mean of the estimated sum over 1000 seeds against the true sum);
  on a tiny event, with a non-binding limit, the same ln Z for all four rules, the same weights for
  (a) and (c), the same pair weights for (b) and (d); with a binding limit, (b) keeps the pairs of
  highest pair b.
- GPU tests (`tests/gpu/test_row_selection_modes_gpu.py`): (b) and (c) against the CPU code on the
  tiny problem of `tests/gpu/test_gpu.py`, with per-block trims made to bind.
- `pytest tests/` on the CPU and `tests/gpu` on a GPU pass.

## Compute

- One GPU job at a time: pilot, then the four events in sequence. Each job runs the four rules of
  one event (`run_event.py`).
- Before each GPU job, the same entry point on the CPU with `--dry-run` (inputs checked, keyword
  arguments printed). The GPU runner needs CUDA and cannot run on a CPU; the dry run, the CPU tests
  (`tests/test_row_selection_modes.py`, which run the CPU code of the same four rules on a tiny
  input) and `tests/gpu` on a GPU stand in for the protocol's CPU run of the same entry point
  (decision row in `research/progress.md`).
- Job settings: queue `short-gpu`, shared GPU, `--end-to-end` (at most 60 min, 8 cores, 96 GB host
  memory; protocol "GPU usage"); pilot `gmem` 32 GB, events the pilot's device peak + 20 % (at most
  40 GB). These runs are untimed end-to-end runs; a dated decision row records that.
- Expected: about 10 min per rule (P4: GW240525_201644, production 5.8 h, in 722 s fresh on an
  L40S), device peak about 11 GB (P4 fresh runs: 8.4 to 10.7 GB) plus rule (c)'s row buffers, host
  peak below 96 GB. If the pilot's four rules exceed 60 min, each event is split into two jobs of
  two rules, with a dated note here.
- GPU budget: 3.1 GPU-hours used so far (research/progress.md, all rows with GPU-minutes, tallied
  2026-12-08); this excludes jobs 890308 to 934332, which that log marks as not yet logged. This experiment: about 6 GPU-hours (tests 1, pilot 1, events 4), under the 30 h
  reporting point.

## Report

`research/row-selection-comparison/<date>_feature.md`, figures as above, reviewed by two reviewer
agents.
