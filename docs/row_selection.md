# Selection and weighting of the coherent-stage samples: old and new procedure

This note describes what dot-PE does with the samples of its coherent stage, from the moment
their likelihood is computed until the posterior samples are drawn. It covers two procedures:

- the **old procedure** (`row_selection="bestfit"`, the default) keeps the samples with the
  highest best-fit log-likelihood;
- the **new procedure** (`row_selection="phase_marginalized_priority"`, since dot-PE dcf9ed9,
  2026-11-23) marginalizes over phase and keeps samples by priority sampling (Duffield, Lund &
  Thorup 2007, J. ACM 54, 32).

The code links point to dot-PE commit cf980d7 (branch `size-limit`). The inner products and the
way they are computed are the same in both procedures and are not described here.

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
  the bank and in the extrinsic samples). In the code, the logarithm of the posterior weight is
  `ln_posterior`.
- **Number of rows of a bank**: the number of phases times the number of extrinsic samples times
  the number of templates in the bank. All templates of the bank are counted, including those
  that the incoherent stage removed.
- **Normalized weight of a row**: its posterior weight divided by the number of rows of its bank.
  The evidence of a bank is the sum of the normalized weights over all of its rows, so each
  normalized weight is a row's contribution to its bank's evidence. Because the division is by the
  bank's own number of rows, the normalized weights of different banks are on one common scale.
  Adding the evidences of the banks assumes that the banks cover disjoint parts of parameter
  space and that their prior weights are normalized against the same prior (`inference.py`,
  [line 1500](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1500)).
- **Size limit** (`size_limit`): the largest number of samples kept, 10^7 in production.
- **Effective sample size** (`n_effective`): (sum of the weights)^2 / (sum of the squared
  weights) over the kept samples.

## Steps shared by both procedures

1. **Cut on the best-fit log-likelihood.** A row is discarded if its best-fit log-likelihood is
   more than `max_bestfit_lnlike_diff` (20) below the highest value found so far. The highest
   value is tracked separately for each block of templates (the unit of work of one process), and
   it only rises during the block
   ([`thin_coherent.py` L256, L286-L293](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L256)).
   Nothing applies the cut again over the whole bank, so a kept row can be more than 20 below the
   bank's overall maximum.
2. **Distance marginalization** of every row that passes the cut
   ([L302](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L302)).
3. **The size limit is applied three times**, each time keeping the samples that rank highest:
   - per block of templates, to max(50 000, 2 × size limit / number of blocks)
     ([L113](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/thin_coherent.py#L113));
   - per bank, to the size limit
     ([`mp_inference.py` L476-L490](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/mp_inference.py#L476));
   - across banks, after the kept samples of all banks are pooled, to the size limit
     ([`inference.py` L1535-L1558](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1535)).

   The two procedures differ in what a sample is and in how samples are ranked.
4. **Evidence.** The evidence of a bank is computed from the samples it keeps, after its own trim
   ([`mp_inference.py` L514](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/mp_inference.py#L514)).
   The total evidence is the sum of the evidences of the banks
   ([`inference.py` L1504](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1504)),
   so it does not depend on the trim across banks.
5. **Posterior samples.** The weights of the samples left after the trim across banks are
   normalized to sum to 1. The effective sample size is computed from them, and
   min(effective sample size / 2, 10^4) samples are drawn by weight, with replacement. After the
   draw every sample has weight 1
   ([`inference.py` L676-L694](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L676)).
   Only the drawn samples are converted to physical parameters (a distance is drawn for each).
   With `draw_subset` off, nothing is drawn and the full weighted table is returned; all
   production runs have it on.

## Old procedure: keep the highest best-fit log-likelihood

- **A sample is a row.** Each phase of a pair is a separate sample.
- **Ranking.** At each of the three trims the rows with the highest best-fit log-likelihood are
  kept. The ranking is deterministic.
- **Weights.** A kept row has its normalized weight; nothing corrects for the rows that were
  dropped.
- **Consequence.** When more rows than the size limit carry non-negligible posterior weight, the
  posterior is truncated at the lowest kept best-fit log-likelihood: the rows below it are missing
  from the posterior samples, and within a bank from its evidence as well. The ranking is by the
  best-fit log-likelihood, while the weights use the distance-marginalized likelihood and the
  priors, so the dropped rows are not necessarily those of lowest weight.

## New procedure: phase marginalization and priority sampling

The cut on the best-fit log-likelihood and the distance marginalization are unchanged. Three
things change.

### 1. Phase marginalization: a sample is a pair

The rows of the same pair that passed the cut are merged into one sample
([`priority_sampling.marginalize_phase`](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/priority_sampling.py)):

- the pair's normalized weight is the sum of the normalized weights of its rows;
- one phase is drawn for the pair, with probability proportional to that phase's own weight.

Drawing the phase does not change the pair's weight. The sum runs only over the phases that
passed the cut. Phases with a negative inner product of data and template, and phases with a low
positive one, do not pass. So the number of samples falls by the average number of phases per
pair that pass the cut: of order 10 by estimate (not measured), not `n_phi`. The size limit now counts pairs.

### 2. Priority sampling: a randomized ranking

Each pair receives one random number u, uniform in (0, 1], drawn once and never redrawn. Its
**priority** is its normalized weight divided by u. At each of the three trims, the pairs with the
largest priorities are kept. A pair of large weight is almost always kept, and a pair of small
weight sometimes. The trim is a draw without replacement; it is not importance sampling and has
no duplicates.

At each trim, the largest priority that was dropped is recorded. Each pair carries its
**threshold**: the largest priority dropped at any trim the pair went through.

### 3. Corrected weights

The weight of a kept pair is the larger of its normalized weight and its threshold. Pairs above
the threshold keep their weight; pairs below it are raised to it, which compensates for the
dropped pairs. Sums of the corrected weights over the kept pairs are unbiased estimates of the
sums of the normalized weights over all pairs that passed the cut: the bank evidence in
particular, and the weighted sums from which posterior averages are formed (a posterior average
is a ratio of two such sums, so it is consistent but not exactly unbiased).

### Per bank and across banks

- **Per bank.** The bank keeps the 10^7 pairs of largest priority, records its threshold, and
  computes its evidence as the sum of the corrected weights of the pairs it kept.
- **Across banks.** All banks' kept pairs are pooled. Each keeps its normalized weight, its
  priority and its threshold (columns `ln_phase_marginalized_weight`, `priority_key`,
  `priority_tau`). If the pool has more than 10^7 pairs, the 10^7 of largest priority are kept.
  The largest dropped priority becomes a global threshold, each kept pair's threshold becomes the
  larger of its own and the global one, and the weights are corrected again
  ([`inference.py` L1535-L1549](https://github.com/JonathanMushkin/dot-PE/blob/cf980d7/dot_pe/inference.py#L1535)).
  The weights are normalized and the posterior samples are drawn as in step 5 of the shared steps.
- **Why pooling is valid.** The normalized weights of all banks are on one scale (see "Terms").
  Each bank kept its 10^7 pairs of largest priority, and the pool keeps 10^7. A pair among the
  pool's top 10^7 has fewer than 10^7 pairs above it in its own bank, so its bank kept it.
  Pooling the banks' kept pairs therefore gives the same pairs, and the same threshold, as one
  priority sample over all banks' pairs together. The trim per block of templates keeps fewer than
  10^7 and can drop a pair earlier; this is accounted for by the threshold, which is the largest
  priority dropped at any trim the pair went through.

## Differences at a glance

| | Old procedure | New procedure |
|---|---|---|
| sample | row (template, extrinsic sample, phase) | pair (template, extrinsic sample); one phase drawn |
| weight of a sample | normalized weight of the row | sum over the pair's phases that passed the cut |
| ranking at the trims | best-fit log-likelihood, deterministic | normalized weight / u, random |
| weight of a kept sample | unchanged | larger of its weight and its threshold |
| samples beyond the size limit | missing from posterior and bank evidence | represented through the corrected weights |
| evidence and weighted sums | truncated when the size limit binds | unbiased estimates |

## Use in production

`run_kwargs.json` of the dot-PE production runs in `o4a-pe-paper` and `o4b-pe-paper`
(`artifacts/pe/dotpe/*/run_*`, 555 runs, read 2026-12-08): 46 runs set
`row_selection="phase_marginalized_priority"`, 31 set `"bestfit"`, and the rest predate the option
and use the old procedure. The `summary_results.json` of 509 of these runs give the number of
rows that passed the cut (`n_distance_marginalizations`): median 2.2 × 10^10, and above 10^7, the
size limit, in 497 of them. That more rows passed than were kept does not by itself mean
that the posterior of the old procedure is noticeably truncated; that depends on the weight of the
dropped rows.
