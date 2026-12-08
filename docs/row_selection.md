# Selection, weighting and sampling of the coherent-stage samples: old and new procedure

This note describes what dot-PE does with the samples of its coherent stage, from the moment
their likelihood is computed until the posterior samples are drawn. Two procedures exist:

- the **old procedure** (`row_selection="bestfit"`, the default) keeps the samples with the
  highest best-fit log-likelihood;
- the **new procedure** (`row_selection="phase_marginalized_priority"`, since dot-PE dcf9ed9,
  2026-11-23) marginalizes over phase and keeps samples by priority sampling (Duffield, Lund &
  Thorup 2007, J. ACM 54, 32).

Both go through the same ten steps, in the same order. The section "The ten steps" describes each
step for both procedures side by side; the table after it is a summary. The code links point to
dot-PE commit cf980d7 (branch `size-limit`). The inner products and how they are computed are the
same in both procedures and are not described.

## Terms

- **Template**: one intrinsic sample of a bank (masses, spins, inclination).
- **Extrinsic sample**: one draw of sky position, polarization and arrival time. The same
  extrinsic samples are used for all banks of a run.
- **Phase**: one value of the orbital phase on a fixed grid of `n_phi` values (100 in production).
- **Row**: one combination of a template, an extrinsic sample and a phase.
- **Pair**: one combination of a template and an extrinsic sample, with all its phases.
- **Best-fit log-likelihood** (`bestfit_lnlike`): the log-likelihood of a row at the distance
  that maximizes it.
- **Distance-marginalized log-likelihood** (`lnl_marginalized`): the log-likelihood of a row with
  the distance marginalized over its prior.
- **Posterior weight of a row**: its distance-marginalized likelihood times the intrinsic prior
  weight of its template and the extrinsic prior weight of its extrinsic sample. Each prior weight
  is the ratio of the prior to the distribution the sample was drawn from (`log_prior_weights` in
  the bank and in the extrinsic samples). Its logarithm is `ln_posterior` in the code.
- **Number of rows of a bank**: the number of phases times the number of extrinsic samples times
  the number of templates in the bank. All templates of the bank are counted, including those
  that the incoherent stage removed.
- **Normalized weight of a row**: its posterior weight divided by the number of rows of its bank.
  The evidence of a bank is the sum of the normalized weights over all of its rows, so a
  normalized weight is a row's contribution to its bank's evidence, and the normalized weights of
  different banks are on one common scale. Adding the evidences of the banks assumes that the
  banks cover disjoint parts of parameter space and that their prior weights are normalized
  against the same prior
  ([`inference.py` L1500](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1500)).
- **Size limit** (`size_limit`): the largest number of samples kept; 10^7 in production.
- **Effective sample size** (`n_effective`): (sum of the weights)^2 / (sum of the squared
  weights).

## The ten steps

### Step 1. Cut on the best-fit log-likelihood (same in both)

A row is discarded if its best-fit log-likelihood is more than `max_bestfit_lnlike_diff` (20)
below the highest value found so far. The highest value is tracked separately for each block of
templates (the unit of work of one process) and only rises during the block
([`thin_coherent.py` L256, L286-L293](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L256)).
The cut is not applied again over the whole bank, so a kept row can be more than 20 below the
bank's overall maximum.

### Step 2. Distance marginalization (same in both)

Every row that passed the cut gets its distance-marginalized log-likelihood and its normalized
weight ([`thin_coherent.py` L302](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L302)).

### Step 3. Forming the samples

- **Old.** Each row that passed the cut is one sample, with its normalized weight. The phases of a
  pair are separate samples.
- **New.** The rows of one pair that passed the cut are merged into one sample
  ([`priority_sampling.marginalize_phase`](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/priority_sampling.py)):
  1. the pair's weight is the sum of the normalized weights of these rows;
  2. one phase is drawn for the pair, with probability proportional to that phase's weight. The
     draw does not change the pair's weight;
  3. the pair receives one random number u, uniform in (0, 1], drawn once and never redrawn, and
     its **priority** is its weight divided by u;
  4. the pair's **threshold** starts at zero.

  The number of samples falls by the average number of phases per pair that pass the cut. Phases
  with a negative inner product of data and template, and phases with a low positive one, do not
  pass, so this is of order 10 by estimate (not measured), not `n_phi`.

### Step 4. Trim per block of templates

Each block keeps at most max(50 000, 2 × size limit / number of blocks) samples
([`thin_coherent.py` L113, L336-L350](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L113)).

- **Old.** The rows of highest best-fit log-likelihood are kept. The rest are discarded and
  leave no trace in the kept rows' weights.
- **New.** The pairs of largest priority are kept. This is a random draw without replacement:
  a pair of large weight is almost always kept, a pair of small weight sometimes. The largest
  dropped priority is recorded, and each kept pair's threshold becomes the larger of its threshold
  and that value.

### Step 5. Trim per bank

The kept samples of all blocks of the bank are merged and trimmed to the size limit
([`mp_inference.py` L476-L490](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/mp_inference.py#L476)),
by the same rule as in step 4: highest best-fit log-likelihood (old), or largest priority with
the threshold updated (new).

### Step 6. Bank evidence

([`mp_inference.py` L497-L514](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/mp_inference.py#L497))

- **Old.** The sum of the normalized weights of the bank's kept rows. The rows dropped in steps 4
  and 5 are missing from it.
- **New.** The sum, over the bank's kept pairs, of the **corrected weight**: the larger of the
  pair's weight and its threshold. Pairs above the threshold keep their weight; pairs below it are
  raised to it, which compensates for the dropped pairs. The sum is an unbiased estimate of the sum
  of the normalized weights over all pairs that passed the cut.

### Step 7. Pooling the banks

The kept samples of all banks are put into one table
([`inference.py` L1512-L1533](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1512)).
Their weights are already on one scale, because each was divided by its own bank's number of rows.
In the new procedure each pair keeps its weight, its priority (with the same u) and its threshold
(columns `ln_phase_marginalized_weight`, `priority_key`, `priority_tau`).

### Step 8. Trim across banks

If the pool holds more than the size limit, it is trimmed to the size limit
([`inference.py` L1535-L1558](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1535)).

- **Old.** The rows of highest best-fit log-likelihood are kept, over all banks together.
- **New.** The pairs of largest priority are kept. The largest dropped priority is the global
  threshold, and each kept pair's threshold becomes the larger of its own and the global one.
  The result is the same as one priority sample over all banks' pairs together: a pair among the
  pool's top 10^7 has fewer than 10^7 pairs above it in its own bank, so its bank kept it in
  step 5. The trim per block (step 4) keeps fewer than 10^7 and can drop a pair earlier; the
  threshold accounts for this, being the largest priority dropped at any trim the pair went
  through.

### Step 9. Final weights and total evidence

- **Old.** Each remaining row's weight is its normalized weight.
- **New.** Each remaining pair's weight is its corrected weight, the larger of its weight and its
  threshold, with the threshold of step 8.

In both, the weights are then scaled to sum to 1
([`inference.py` L1560](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1560)).
The total evidence is the sum of the bank evidences of step 6
([L1504](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1504)),
so it does not depend on the trim of step 8.

### Step 10. Drawing the posterior samples (same mechanism in both)

([`inference.py` L676-L694](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L676))

1. The effective sample size is computed from the weights of step 9.
2. The number of posterior samples is min(effective sample size / 2, 10^4).
3. That many samples are drawn from the table of step 9, with replacement, each with probability
   equal to its weight. A sample can be drawn more than once.
4. Every drawn sample gets weight 1.
5. Each drawn sample is converted to physical parameters: its template's intrinsic parameters, its
   extrinsic sample's sky position, polarization and time, the phase of its row (old) or the phase
   drawn in step 3 (new), and a distance drawn from the distance posterior of that sample
   (`lookup_table.sample_distance`).

With `draw_subset` off, items 2-4 are skipped and the full weighted table is converted; all
production runs have it on.

## Summary

| step | old procedure | new procedure |
|---|---|---|
| 1. cut | best-fit log-likelihood within 20 of the running maximum per block | same |
| 2. distance marginalization | every row that passed the cut | same |
| 3. sample | row; weight = normalized weight | pair; weight = sum over its phases that passed; one phase drawn; priority = weight / u |
| 4. trim per block | keep highest best-fit log-likelihood | keep largest priority; threshold recorded |
| 5. trim per bank | same rule, to 10^7 | same rule, to 10^7 |
| 6. bank evidence | sum of kept weights; dropped samples missing | sum of corrected weights; unbiased |
| 7. pool | all banks' kept samples, on one scale | same, with priorities and thresholds |
| 8. trim across banks | keep highest best-fit log-likelihood, to 10^7 | keep largest priority, to 10^7; global threshold |
| 9. final weights | normalized weights | corrected weights |
| 10. posterior samples | min(effective sample size / 2, 10^4) drawn by weight, with replacement; then weight 1 | same |

Where the procedures introduce randomness: in the old one only in step 10; in the new one in
step 3 (phase and u), in the trims of steps 4, 5 and 8 through u, and in step 10.

Consequence for the old procedure: when more samples than the size limit carry non-negligible
posterior weight, the posterior and the bank evidence are truncated at the lowest kept best-fit
log-likelihood. The ranking is by best-fit log-likelihood while the weights use the
distance-marginalized likelihood and the priors, so the dropped samples are not necessarily those
of lowest weight. In the new procedure, the corrected weights make the bank evidence and every
weighted sum over the kept pairs unbiased estimates of the same sums over all pairs that passed
the cut. A posterior average is a ratio of two such sums, so it is consistent but not exactly
unbiased.

## Use in production

`run_kwargs.json` of the dot-PE production runs in `o4a-pe-paper` and `o4b-pe-paper`
(`artifacts/pe/dotpe/*/run_*`, 555 runs, read 2026-12-08): 46 runs set
`row_selection="phase_marginalized_priority"`, 31 set `"bestfit"`, and the rest predate the option
and use the old procedure. The `summary_results.json` of 509 of these runs give the number of
rows that passed the cut (`n_distance_marginalizations`): median 2.2 × 10^10, and above 10^7, the
size limit, in 497 of them. That more rows passed than were kept does not by itself mean that the
posterior of the old procedure is noticeably truncated; that depends on the weight of the dropped
rows.
