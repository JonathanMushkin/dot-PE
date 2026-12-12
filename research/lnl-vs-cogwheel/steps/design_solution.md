# E1 solution design: bank waveforms and summary weights at the same frequencies

Class: bug fix, solution experiment (protocol "Classification"). It runs the problem experiment's
test (`evaluate.py`, `figures.py`; [`design.md`](design.md)) unchanged on new runs made by the fix
commit. Problem report: [`2026-12-12_problem.md`](2026-12-12_problem.md). The user asked for this
experiment on 2026-12-12 ("please do the experiment").

## The fix

Branch `fix/rb-fbin-grid`, from cf980d7 (865f729). A mixin, `BankFbinMixin`
(`dot_pe/likelihood_calculating.py`), overrides cogwheel's `fbin` setter so that `fbin` is kept as
given (flattened, required strictly increasing and inside the event data's frequencies) instead of
rounded to the FFT grid. It is the first base of the two classes whose `fbin` meets bank waveforms:
1. `LinearFree`: the summary weights and the reference waveform at `fbin` of the incoherent and
   coherent stages, CPU and GPU, and the frequencies of the extrinsic time shifts that dot-PE
   computes from it;
2. `MarginalizationExtrinsicSamplerFreeLikelihood` (`dot_pe/marginalization.py`): its summary
   weights meet bank waveforms in the extrinsic proposal, and its `fbin` sets the extrinsic time
   shifts that the run stores (`timeshift_dbe.npy`, `CoherentExtrinsicSamplesGenerator`) and the
   coherent stage combines with `LinearFree`'s summary weights.

The `RelativeBinningLikelihood` objects that dot-PE builds for `Posterior.json` and for vetoing
are not changed: they evaluate fresh waveforms at their own (gridded) `fbin`, so they are
consistent, and route 2 of the test is the one of `Posterior.json`. No bank is regenerated. Outside the run path, `evidence_calibration.py` combines a `LinearFree`
with a rundir's stored `timeshift_dbe.npy`; with a cf980d7 rundir those time shifts are at the
gridded `fbin`, so it must not be used on cf980d7 rundirs with the fix (a limitation of the
solution report).

Unit tests (`tests/test_fbin_off_grid.py`): `LinearFree` and the extrinsic likelihood keep an
off-grid `fbin` (offset 0.37 of the FFT-grid spacing) as given; a (1, n) `fbin` is flattened and a
non-increasing one rejected; the binned log-likelihood of a chirp-mass-2 injection, with the
template at that `fbin`, equals the exact value to 0.1 nat. The fix-specific tests must fail on
cf980d7 and all of `pytest tests` (tests marked `gpu` skip themselves without CUDA) must pass on the fix before
any GPU run; the counts are compared with the 107 passed and 9 skipped of `research/progress.md`,
job 191285.

## Question

The problem experiment's question ([`design.md`](design.md), "Question"), on runs made by the fix
commit.

## Prediction (from the problem report)

1. On the reruns of GW230529_181500 run_2 and GW230518_125908 run_3, c_2..6 (the recorded value
   minus the exact value of the 15 Hz waveform) does not depart.
2. On the rerun of the control, c_2..6 does not depart.

Disproved if c_2..6 departs on any of the three reruns.

With the fix, `LinearFree`'s `fbin` is the bank's, so routes 3 and 4 use the same frequencies and
step 4 is zero by construction; it is not part of the prediction. Step 3 then compares dot-PE's
arithmetic at the bank's `fbin` with cogwheel's `RelativeBinningLikelihood` at the gridded `fbin`
(route 2, unchanged by the fix), so it carries both the arithmetic and the frequency difference
that step 4 carried in the problem report. Steps 2 and 3 may depart; the answer reports them, but
only c_2..6 decides the prediction. On the fix, route 3 is at the bank's `fbin`, not the gridded
one of `design.md`, and step 6 contains the run's stored extrinsic time shifts as well as the GPU
kernel (route 5 recomputes the time shifts); the solution report says so.

## Runs

For each of the problem experiment's three runs, a GPU run of the fix commit with
`dot_pe_gpu.run.run` and the run's own `run_kwargs.json` (bank, event data, seed, `n_ext`,
`n_phi`, `size_limit`, `row_selection`, ...), only `rundir` and `event_dir` changed to
`artifacts/research/lnl-vs-cogwheel/reruns/<event>/fix_<run>` (`../rerun.py`). The runs are fresh
end to end: the fix changes the incoherent stage, the extrinsic proposal and the stored time
shifts, so none of a cf980d7 run's files is recycled (`extrinsic_samples` is null and no
`inds_path` is set in the three `run_kwargs.json`). A cf980d7 `timeshift_dbe.npy` combined with the
fixed code would reintroduce the mismatch. This departs from protocol "Data and compute" (reruns
recycle the incoherent stage and the extrinsic samples), for that reason; a dated row in
`../progress.md`. The posterior
samples are therefore other samples than in the problem report; the test draws 200 of them by the
same rule.

Gate (protocol "Gates and budget"): the three reruns pass the solution test above. Expected cost,
from the original runs' `gpu_timing.json`: stages of about 1.5 to 5 minutes per run, host memory
up to the original residency (72.6 GB for GW230529_181500 run_2). One GPU job runs the three in
sequence: `short-gpu`, shared, `gmem` 40 GB, 8 cores, 96 GB host memory, `-W 60`
(protocol "GPU usage", untimed end-to-end runs). It is preceded by a CPU job of the same entry point
with `--stop-after-setup` on GW230627_015337. That check stops before the extrinsic and coherent
stages; the unit test of the extrinsic likelihood's `fbin` covers the stored time shifts, and the
test's step 6 (route 5, time shifts recomputed at `LinearFree`'s `fbin`, against the stored values)
measures them on every rerun.

## Test

`evaluate.py --dotpe <fix worktree> --rundir-root artifacts/research/lnl-vs-cogwheel/reruns
--event E --run fix_<run>`, one 1-core LSF job per rerun, then `figures.py`. The measure, the
routes, the threshold and the figures are those of [`design.md`](design.md).

## Note, 2026-12-12 (before any value of this experiment)

`evaluate.py` gains one option, `--rundir-root` (default: the o4a-pe-paper production folder, so
the problem runs are unchanged), because the reruns cannot be written into the read-only analysis
repo. Nothing in the routes or the measure changes. The reruns are named `fix_<run>`,
so the cross_eval check of the problem experiment, which applies to the request's samples only,
does not apply to them. The check that `LinearFree`'s `fbin` equals `Posterior.json`'s gridded
`fbin` now accepts either that or the bank's `fbin` (the fix), and records which; on cf980d7 it
is the gridded one, as before. The recorded largest difference between the bank's and the gridded
`fbin` is now taken against `Posterior.json`'s `fbin` instead of `LinearFree`'s; on cf980d7 the two
are equal (checked), so the value is unchanged.

## Note, 2026-12-12 (after the reruns, before the figures)

`figures.py` gains three options, `--run-prefix`, `--code` and `--suffix` (defaults: the problem
report's run names, cf980d7 and no suffix), so that the solution figures read the reruns'
`fix_<run>` outputs, name the fix commit and do not overwrite the problem report's figures. What the
figures show and the caption numbers are unchanged.
