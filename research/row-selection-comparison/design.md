# Design: four ways of choosing the coherent-stage samples, against cogwheel

Class: feature (`research/protocol.md`, "Classification"). Two selection rules that dot-PE does
not have, (b) and (c) below, are added on this branch only, and compared with the two it has, (a)
and (d), against cogwheel as the reference.

## Request

The user (2026-12-08): on events where priority sampling was found important, make dot-PE runs
with (a) the old procedure, keeping the top 10^7 samples and drawing from them; (b) phase
marginalization, then the top 10^7, then drawing; (c) priority sampling without phase
marginalization; (d) both. Reference: cogwheel's samples. Plot the distance and log-likelihood
of each against cogwheel. Purpose: to show whether phase marginalization alone would have been
enough. All four on the GPU, linked in one job per event.

## Question

For each of the four rules, does the dot-PE posterior of distance and best-fit log-likelihood
lie on cogwheel's, on events where the old rule's posterior does not?

## Prediction

The request carries the hypothesis that phase marginalization alone is not enough. Prediction:
- (a) and (b) have a largest quantile shift S (defined below) above the reference band B on
  every event;
- (c) and (d) have S at or below B on every event.

Reason: phase marginalization reduces the number of samples by the number of phases per pair that
pass the cut, roughly ×10 (see "Glossary"). In these events about 10^3 to 10^4 samples pass the
cut for each one the old rule keeps (o4b-pe-paper `dev/priority_sampling/progress.md`,
2026-11-24: ratio 3740 on GW240525_201644). A ×10 larger effective budget still truncates.

Disproved if (b) has S at or below B on any event, or (c) or (d) above B on any event.

## Glossary

- **Row**: one template, one extrinsic sample and one phase of the grid of `n_phi` phases.
- **Pair**: one template and one extrinsic sample, with all their phases.
- **Best-fit log-likelihood** b (`bestfit_lnlike`): the log-likelihood of a row at the distance
  that maximizes it, (d|h)^2 / (2 (h|h)) for (d|h) > 0, else 0 (`thin_coherent.py`). For a
  cogwheel sample, from its `lnl` and `h_h` columns (h_h at the sample's distance):
  (d|h) = lnl + h_h / 2, b = (d|h)^2 / (2 h_h) for (d|h) > 0, else 0 (the same function as
  o4b-pe-paper P2/P3, `research/row-limit/test_mass_below_floor.py::b_of` on dot-PE branch
  `research`).
- **Weight of a row**: distance-marginalized likelihood × intrinsic prior weight × extrinsic prior
  weight, divided by the bank's number of rows (phases × extrinsic samples × templates of the
  bank) (`ln_posterior`, `mp_inference.py`).
- **Cut**: rows whose b is more than 20 below the running maximum of their block of templates are
  discarded before anything else (`max_bestfit_lnlike_diff`).
- **Size limit**: 10^7 samples, applied per block of templates (smaller limit), per bank and across
  banks (`size_limit`).
- **The four rules** (`row_selection`):
  - (a) `bestfit`: a sample is a row; at each trim the samples of highest b are kept; weights
    unchanged.
  - (b) `phase_marginalized_bestfit` (new): a sample is a pair; its weight is the sum of the
    weights of its rows that passed the cut, and one of these phases is drawn with probability
    proportional to its weight; at each trim the pairs of highest pair b (the largest b over the
    pair's rows that passed the cut) are kept; weights unchanged.
  - (c) `priority` (new): a sample is a row; each row gets u uniform in (0, 1] and the priority
    weight / u; at each trim the samples of largest priority are kept; the threshold is the
    largest priority dropped at any trim the sample went through, and the final weight is
    max(weight, threshold) (priority sampling, Duffield, Lund & Thorup 2007, J. ACM 54, 32).
  - (d) `phase_marginalized_priority`: samples as in (b), selection and weights as in (c)
    (`dot_pe/priority_sampling.py`).
- **Posterior samples**: min(n_effective / 2, 10^4) draws from the final kept samples, with
  replacement, with probability equal to the normalized final weight; distance drawn from each
  sample's distance posterior (`inference.postprocess`). n_effective = (Σw)^2 / Σw^2.
- **Quantile shift s** of one parameter and one quantile q ∈ {5, 50, 95 %}: (dot-PE's q-quantile −
  cogwheel's q-quantile) / (cogwheel's 95 % quantile − cogwheel's 5 % quantile). Dimensionless.
- **Largest quantile shift S**: the largest |s| over the two parameters (luminosity distance d_L and
  b) and the three quantiles.
- **Reference band B** = 0.249: the largest S between production dot-PE and cogwheel on the 28
  events of o4b-pe-paper P2 where the row limit removes little (`p3_compromised/results.json`,
  field `B`). B there is over four parameters (chirp mass, mass ratio, effective spin, d_L); it is
  used here unchanged as the scale of code-to-code agreement.

## Swept variable and what is held fixed

Swept: the rule, (a) to (d).

Fixed for the four runs of an event:
- dot-PE commit (this branch), the GPU runner `dot_pe_gpu.run.run`, one GPU job;
- the event data, banks, `n_ext`, `n_phi`, `n_t`, `blocksize`, `size_limit` 10^7,
  `max_bestfit_lnlike_diff` and seed of the event's production run (`run_kwargs.json`);
- the incoherent-stage selection and the extrinsic samples: run (a) is fresh; runs (b), (c), (d)
  reuse run (a)'s (`load_inds`, `inds_path`, `extrinsic_samples`), so only the rule differs;
- prior: the IAS prior of the production run; cogwheel's run under the IAS prior.

## Events

Rule, applied to o4b-pe-paper `dev/priority_sampling/p3_compromised/results.json` and
`events.csv` (existing results, not of this experiment): judged events with production S above
2B under the IAS prior, priority-sampling S at or below B, and no bank-edge cause; of these 11,
the four with the shortest production wall time:

| event | production run | production wall time [h] | banks | n_ext |
|---|---|---|---|---|
| GW230609_010824 | o4a-pe-paper run_0 | 4.5 | 6 | 3072 |
| GW240411_074140 | o4b-pe-paper run_0 | 4.6 | 6 | 2048 |
| GW240613_011503 | o4b-pe-paper run_0 | 4.8 | 6 | 2048 |
| GW240925_000956 | o4b-pe-paper run_0 | 7.4 | 6 | 2048 |

cogwheel runs: the `cogwheel_run` of each event in that results file.

Pilot (outside the result set): GW231129_081745 (o4a-pe-paper run_1, the fifth by wall time), all
four rules in one GPU job, to measure wall time and device memory. The pilot's posteriors are not
reported.

## Measure

Per event and rule: S against cogwheel (dimensionless), compared with B. Also reported per run:
n_effective, n_effective_i, n_effective_e and ln Z (`summary_results.json`).

## Figure chain

1. For one event, what do the four rules' posteriors of d_L and b look like against cogwheel's?
   Four panels (one per rule), each a 2-D corner of d_L and b with the rule's posterior and
   cogwheel's overlaid, and the 1-D marginals.
2. The same for the other three events (one figure per event, same layout).
3. Across events: S per rule and event, with B as a line.

## Known confounders and how each is fixed

- Random draws in (b), (c), (d) and in the final draw: one run per rule, as a production run is;
  the scatter between seeds is not measured. Stated as a limitation.
- GPU and CPU: (a) and (d) on the GPU agree with the CPU code (`tests/gpu`); (b) and (c) get the
  same tests before any run (below).
- Code version against cogwheel: all four runs use the same commit, which has the relative-binning
  reference-time fix (PR #26). The production runs and the P3 reruns predate it and are not used.
- B is defined over four parameters, here applied to two: a stricter comparison would use the same
  parameters; stated as a limitation.

## Code and tests (before any run)

- `dot_pe/priority_sampling.py`: the modes (b) and (c), with helpers for the selection column, the
  trim and the final weight; `thin_coherent.py`, `mp_inference.py`, `inference.py` use them.
- `dot_pe_gpu/coherent.py`, `coherent_stage.py`: (b) from the existing phase-marginalization
  kernel, ranked by the pair maximum of b; (c) as a new kernel mode (per-row priority, emitted above
  a cut set from a first pass, as the existing best-fit emission).
- Unit tests (CPU): the helpers; with a size limit that does not bind, (a) and (c) give identical
  weights and ln Z, and (b) and (d) identical weights and ln Z; with a binding limit, the ln Z of (c)
  over seeds is unbiased against the non-binding value.
- GPU tests: (b) and (c) against the CPU code on the tiny problem of `tests/gpu/test_gpu.py`
  (non-binding limit: same ln Z; binding limit: the same checks as the existing ones for (d)).
- `pytest tests/` on the CPU and `tests/gpu` on a GPU pass.

## Compute

One GPU job per event (shared GPU, `--end-to-end`, at most 60 min, 8 cores, 96 GB host memory,
`research/protocol.md` "GPU usage"), running the four rules in sequence. The pilot's wall time sets
whether four rules fit in 60 min; if not, the job is split in two (two rules each) and this is a
dated note here. Expected: the GPU runner did GW240525_201644 (production 5.8 h) in 722 s fresh, so
about 10 min per rule.

## Report

`research/row-selection-comparison/<date>_feature.md`, figures as above, reviewed by two reviewer
agents.
