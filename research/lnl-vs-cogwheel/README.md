# dot-PE's recorded log-likelihood against the exact value of its likelihood object

Request: [`REQUEST.md`](REQUEST.md) (2026-12-12, from the o4a/o4b analysis session, by the user's
instruction). Branch `lnl-vs-cogwheel`, from dot-PE cf980d7 (the commit of the runs under test).
Not to be merged. Rules: [`../protocol.md`](../protocol.md). Log: [`progress.md`](progress.md).

| # | Folder | Class | Question | Status |
|---|---|---|---|---|
| E1 | [steps](steps/) | bug fix (problem) | Which of six steps between the exact log-likelihood of dot-PE's likelihood object and the recorded `lnl` changes it by more than 0.5 nat on more than 10 % of a run's posterior samples? | done: [problem](steps/2026-12-12_problem.md): step 4 (bank waveforms at the bank's `fbin`, summary weights at `fbin` rounded to the FFT grid); [solution](steps/2026-12-12_solution.md): fix `fix/rb-fbin-grid` (865f729) removes it (c_2..6 within 0.5 nat on all 600 samples) |
| E2 | [weights](weights/) | measurement | Standard deviation over the posterior samples of the exact log-likelihood of a pair, marginalized over distance and phase, minus the run's value that set the pair's weight | done: [report](weights/2026-12-12_measurement.md); 1.06 nat (GW230529_181500), 0.29 (GW230518_125908), 0.065 (control) |

`evaluate.py` computes the values of both experiments, one 1-core LSF job per run. Outputs go to
`artifacts/research/lnl-vs-cogwheel/` (git-ignored). The analysis repos and `~/dot-PE` are read
only.

## Open decisions for the user

None.
