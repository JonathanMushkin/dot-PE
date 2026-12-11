# E1 solution design: bank waveforms and summary weights at the same frequencies

Class: bug fix, solution experiment (protocol "Classification"). It runs the problem experiment's
test (`evaluate.py`, `figures.py`; [`design.md`](design.md)) unchanged on new runs made by the fix
commit. Problem report: [`2026-12-12_problem.md`](2026-12-12_problem.md). The user asked for this
experiment on 2026-12-12 ("please do the experiment").

## The fix

Branch `fix/rb-fbin-grid`, from cf980d7. dot-PE's `LinearFree` (`dot_pe/likelihood_calculating.py`)
overrides cogwheel's `fbin` setter so that `fbin` is kept as given instead of rounded to the FFT
grid. The summary weights, the reference waveform at `fbin` and the extrinsic time shifts are then
at the bank's `fbin`, where the bank waveforms are computed. Every dot-PE stage (incoherent and
coherent, CPU and GPU) builds them from a `LinearFree` object, so the one change covers all of
them; no bank is regenerated. Unit test: `tests/test_fbin_off_grid.py` (a chirp-mass-2 injection
with `fbin` offset from the FFT grid by 0.37 of its spacing; the binned log-likelihood must equal
the exact value to 0.1 nat). It must pass on the fix commit and fail on cf980d7 before any run.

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
only c_2..6 decides the prediction.

## Runs

For each of the problem experiment's three runs, a GPU run of the fix commit with
`dot_pe_gpu.run.run` and the run's own `run_kwargs.json` (bank, event data, seed, `n_ext`,
`n_phi`, `size_limit`, `row_selection`, ...), only `rundir` and `event_dir` changed to
`artifacts/research/lnl-vs-cogwheel/reruns/<event>/fix_<run>` (`../rerun.py`). The runs are fresh
end to end: the fix changes the incoherent stage too, so its output is not recycled. The posterior
samples are therefore other samples than in the problem report; the test draws 200 of them by the
same rule.

Gate (protocol "Gates and budget"): the three reruns pass the solution test above. Expected cost,
from the original runs' `gpu_timing.json`: stages of about 1.5 to 5 minutes per run, host memory
up to the original residency (72.6 GB for GW230529_181500 run_2). One GPU job runs the three in
sequence: `short-gpu`, shared, `gmem` 40 GB, 8 cores, 96 GB host memory, `-W 60`
(protocol "GPU usage", untimed end-to-end runs). It is preceded by a CPU job of the same entry point
with `--stop-after-setup` on GW230627_015337.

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
is the gridded one, as before.
