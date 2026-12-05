# Design: IMRPhenomXODE cost per bank waveform against its integration tolerance

Class: measurement (`research/protocol.md`). Branch `fix/rb-heavy-templates`.

## Question

How long does one IMRPhenomXODE call on a bank's frequency bins take, as a function of the
integration tolerance?

This sets the cost of regenerating banks at a tighter tolerance, which `../xode-tolerance/`
may recommend. No prediction: the request carries none.

## Swept variable and fixed settings

Swept: tol ∈ {1e-3, 1e-4, 1e-5, 1e-6}.

Fixed: the bank's 378 frequency bins (bank_57's `fbin`, first bin 15 Hz), which is what bank
generation calls XODE with (`dot_pe/waveform_banks.py`, `get_waveform`); the waveform settings
and the 800 templates of `../xode-tolerance/design.md`, as drawn (precessing) and with in-plane
spins set to zero; one core (`OMP_NUM_THREADS` = 1, as set by `research/lsf_submit.py`).

## Control

The aligned-spin versions of the same templates. If their time also grows with the tolerance,
the cost is not specific to the precession integration. Shown first.

## Measure

t(tol): wall-clock time of one call of `compute_hplus_hcross_by_mode_xode` on the 378 bins,
in seconds, measured with `time.perf_counter`.

For each template, the four tolerances are timed back to back in one process, after one
untimed call at tol 1e-3 for the same template (to load code and caches). The reported
quantity per template is also the ratio t(tol) / t(1e-3), which removes the speed of the node.

## Glossary

As in `../xode-tolerance/design.md` (IMRPhenomXODE, integration tolerance, template, in-plane
spins), plus:
- t(tol): defined above, seconds per call.
- cost ratio: t(tol) / t(1e-3) of the same template in the same process.

## Figure chain

1. Control: for aligned-spin templates, how does the time per call change with the tolerance?
   (t against tol, one point per template, colour by bank)
2. The same for the templates as drawn (precessing), same axes.
3. What is the median and 90th percentile of the cost ratio per bank at each tolerance?
   (summary of figure 2)

## Confounders

- Node speed and load: different jobs run on different nodes. Ratios within one process are
  the primary quantity; absolute times are reported with the node name.
- Warm-up: the first call of a process imports and compiles; the untimed call per template
  absorbs this.
- Failures: a call returning NaN is timed and flagged; its time is reported separately.

## Compute

Recorded by the jobs of `../xode-tolerance/` (same script, same templates).
