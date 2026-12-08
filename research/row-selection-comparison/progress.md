# Progress: four selection rules against cogwheel

Dates in IST. Jobs, decisions and approvals of `design.md`.

| date | item | detail |
|---|---|---|
| 2026-12-08 | Request | The user asked for dot-PE runs with four selection rules ((a) old, (b) phase marginalization only, (c) priority sampling only, (d) both) on events where priority sampling mattered, against cogwheel, all on the GPU, linked in one job. |
| 2026-12-08 | Branch | `row-selection-comparison` from `size-limit` cf980d7, worktree `~/dot-pe-future-rowsel`. Not to be merged. |
| 2026-12-08 | Design | `design.md` written; events chosen by the rule stated there from existing P3 results. |
| 2026-12-08 03:11 | Job 312532 | CPU tests of the new modes (`tests/test_row_selection_modes.py`, `tests/test_priority_sampling.py`). |
| 2026-12-08 | Review 1 | Reviewer agent: REVISE. Blocking: P3's B not calibrated for best-fit log-likelihood; disproof not well defined. Also: hypothesis provenance and one question; control; recycle production's first stage; noise of S; glossary; GPU job settings, budget tally, CPU dry run; pilot choice. All addressed in the revised `design.md`. |
| 2026-12-08 03:15 | Job 312540 | `calibrate_band.py`: B' = 0.175 over (d_L, b), IAS, on P2's 28 baseline events, set by GW230628_231200. Computed from production and cogwheel samples, before any run of this experiment. |
| 2026-12-08 | Decision | The four-rule GPU jobs are classed as untimed end-to-end runs (protocol "GPU usage": shared, `--end-to-end`, at most 60 min); they are research runs of the coherent stage with recycled first stage, analogous to P4/P5. |
