# Precessing bank waveforms (IMRPhenomXODE) and dot-PE's likelihood

> **Status (2026-12-06).** Fixed on this branch, pending review and bank regeneration.
> IMRPhenomXODE fits its precession angles with splines through the ODE solver's accepted
> steps only; at cogwheel's tolerance (1e-3) there are as few as 9, and precessing waveforms
> change by up to order 1 with the tolerance and the first frequency. The fix
> (`dot_pe/xode_settings.py`) resamples the solver's output, sets the tolerance to 1e-6, and
> repeats a stalled solve at a looser tolerance.
> - Problem report: `likelihood/2026-12-06_problem.md`
> - Solution report: `likelihood/2026-12-06_solution.md`
> - Steps and explorations: `progress.md`
> - Open: templates with f_ref = 50 Hz far above f_ISCO have no converged XODE waveform (the
>   GW231102_052214 max-posterior template is one); `progress.md`, 2026-12-06 05:03–05:05.
> - `xode-tolerance/` and `xode-cost/` are superseded (their reference was not converged; dated
>   notes in their designs).
>
> **Decision (2026-12-05).** Exploration traced the GW231102_052214 production errors to
> the precessing-waveform model, not to relative binning: IMRPhenomXODE, called by cogwheel
> with integration tolerance 1e-3, gives waveforms that depend on the first frequency of the
> grid (banks: 15 Hz; event data: 20 Hz). The user chose to continue; the next experiments
> measure the waveform error and cost against the tolerance (`xode-tolerance/`, `xode-cost/`).

Opened on 2026-12-05 from the relative-binning reference-time experiments
(`../rb-reference-time/`). It is not part of that fix, and no design has been approved yet.

## What was seen

GW231102_052214 (o4a-pe-paper production `run_0`) is one of the ten control runs of the
reference-time experiments: its reference arrival time is within 2.6 ms of `tcoarse` in both
detectors. Its coherent-stage log-likelihood nevertheless differs from the exact one by more than
0.5 nat on 5 of 21 posterior samples, up to +6.8 nat with dot-PE above the exact value. The
incoherent stage has 8 of 42 template–detector combinations beyond 0.5 nat, up to +3.2 nat. The
reference-time fix changes these by at most 0.019 nat.

The samples with the largest errors use templates of `bank_57` and `low_q_bank_57`, at total
masses 177 to 264 solar masses and mass ratios 0.18 to 0.67, against reference parameters with
masses 127 and 20.6 and aligned spins 0.81. Unlike the other runs, where (h|h) agrees with the
exact value to about 1e-3, here it is off by 0.3 to 1.1 %, and (d|h) by up to 12 %. The stored
production log-likelihoods carry the same error.

## Events to investigate for likelihood errors

The controlled experiments of this folder use synthetic data; these events are checked against
their outcome afterwards.

1. GW231102_052214, o4a-pe-paper production `run_0`: described above.
2. GW230608_205047, o4a-pe-paper production `run_3` (added on 2026-12-05 at the user's
   request). In the IAS-prior corner plot of o4b-pe-paper
   [`dev/priority_sampling/p5_seed_pool/review/corners/corner_GW230608_205047_IAS.png`](https://github.com/JonathanMushkin/o4b-pe-paper/blob/master/dev/priority_sampling/p5_seed_pool/review/corners/corner_GW230608_205047_IAS.png),
   the dot-PE production log-likelihoods lie about 3 nat above cogwheel's, at similar
   parameters, and the priority-sampling run lies between them. That page records a
   production best fit of 60.6. Detector-frame chirp mass is about 55 solar masses.
   Its reference arrival time is −49 ms (H) and −43 ms (L) from `tcoarse`. Before the
   reference-time fix, that offset lowered dot-PE's log-likelihood, so it does not explain
   values above cogwheel's.

## Related earlier findings

o4b-pe-paper `.claude/progress.md`, 2026-09-27 to 2026-09-30: in the heavy, very-low mass-ratio
corner of `very_low_q_bank_57` (detector-frame total mass 650 to 900), (h|h) nearly cancels and
the relative-binned inner products are unreliable. These templates poisoned the incoherent cut
of GW240615_160735 and GW240630_212937. The decision then was to rerun those events without
that bank, not to add a validity rule to dot-PE. o4a-pe-paper `.claude/progress.md` records
GW230712_090405 failing on corrupted templates in `low_q_bank_57` and `very_low_q_bank_57`.

## Question to design

Does dot-PE's relative-binned log-likelihood depart from the exact value as the template moves
away from the reference waveform in intrinsic parameters, for heavy, short signals? The
measure is the same as in `../rb-reference-time/coherent/`: dot-PE minus exact log-likelihood,
here against the template's distance from the reference. That distance could be the mismatch
of the template with the reference, or the difference in chirp mass and mass ratio. A design
would also check whether the reference's ringdown handling (`_stall_ringdown`) or the bin
placement of the bank's `fbin` causes it.
