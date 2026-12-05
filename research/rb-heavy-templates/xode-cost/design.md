# Design: IMRPhenomXODE cost per bank waveform against its integration tolerance

Class: measurement (`research/protocol.md`). Branch `fix/rb-heavy-templates`.

## Question

How long does one IMRPhenomXODE call on a bank's frequency bins take, as a function of the
integration tolerance?

This sets the cost of regenerating banks at a tighter tolerance, which `../xode-tolerance/`
may point to. No prediction: the request carries none.

## Swept variable and fixed settings

Swept: tol ∈ {1e-3, 1e-4, 1e-5, 1e-6}.

Fixed: the bank's 378 frequency bins (each bank's `fbin`, first bin 15 Hz), which is what bank
generation calls XODE with (`dot_pe/waveform_banks.py`, `get_waveform`); the waveform settings
and the 800 templates of `../xode-tolerance/design.md`; one core (`OMP_NUM_THREADS` = 1, set by
`research/lsf_submit.py`).

## Control

No control. Aligned-spin templates bypass the precession integration in XODE (`waveLib.py`,
lines 224–260), so their time cannot depend on the tolerance.

## Measure

t(tol): wall-clock time of one call of `compute_hplus_hcross_by_mode_xode` on the 378 bins,
in seconds, measured with `time.perf_counter`.

For each template, after one untimed call at tol 1e-3 for the same template (to load code and
caches), the four tolerances are timed back to back in one process, in an order drawn at random
per template (`default_rng(1)`). The cost ratio t(tol) / t(1e-3) of the same template removes
the speed of the node.

## Glossary

As in `../xode-tolerance/design.md` (IMRPhenomXODE, integration tolerance, bank, template,
in-plane spins, chip), plus:
- t(tol): defined above, seconds per call.
- cost ratio: t(tol) / t(1e-3) of the same template in the same process.

## Figure chain

1. How does the time per call change with the tolerance? (t against tol, one point per
   template, colour by bank)
2. How much slower is each template at a tighter tolerance than at 1e-3? (cost ratio against
   tol, one point per template, colour by bank)
3. What are the median and 90th percentile of the cost ratio per bank at each tolerance?
   (summary of figure 2)

## Confounders

- Node speed and load: different jobs run on different nodes. Ratios within one process are
  the primary quantity; absolute times are reported with the node name.
- Warm-up: the first call of a process imports and compiles; the untimed call per template
  absorbs this.
- Order: the tolerances are timed in a random order per template, so a drift in node load
  during a template does not favour one tolerance.
- Failures: a call that raises or returns non-finite values is timed and flagged; its time is
  reported separately.

## Compute

Recorded by the jobs of `../xode-tolerance/` (same script, same templates).
- 2026-12-06 01:55, after all results: the reference of this measurement, XODE as released at
  tolerance 1e-6, is not converged. Explorations 165461–165562 (`../explore/xode_max_step.py`,
  `../progress.md`) show it differs from step-capped waveforms by up to 7 %, and that XODE's
  error is set by the few solver steps through which it fits the precession angles, more than
  by the tolerance. ε here is therefore the distance to another unconverged waveform, and the
  question "which tolerance?" no longer decides the fix. The data are kept; no report is
  written from them. The fix's waveform error and cost are measured instead by
  `../explore/fix_check.py` (jobs 165681–165688) and stated in the likelihood reports.
