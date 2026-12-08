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
| 2026-12-08 | Review 2 | Reviewer agent: REVISE. Earlier findings resolved. New blocking N1: events chosen with P3's B but judged with B'. Also N2 (too few judged events), N3 (undetermined reading), N4 (budget caveat), N5 (CPU precheck decision), N6 (rows in research/progress.md). |
| 2026-12-08 05:14 | Job 313836 | `select_events.py`: with B', 62 of 67 P3 judged events eligible; chosen GW230911_195324, GW230707_124047, GW230712_090405, GW230814_061920; pilot GW230609_010824. Design, `analyze.py` updated; N2-N6 applied. |
| 2026-12-08 05:12 | Jobs 313611, 313613, 313615, 313617 | `pytest tests` (CPU); `tests/gpu/test_row_selection_modes_gpu.py`; `tests/gpu` without and with the mode-set tests (GPU). |
| 2026-12-08 | Review 3 | Reviewer agent: APPROVE. Applied before approval: M1 (verdict requires both S and its bootstrap end beyond B'), M2 (limitation: the chosen events are the most favourable to rule (b)). M3: GPU tests must pass before the pilot. |
| 2026-12-08 | Design approved | `design.md` at the commit of this row; approval row also in research/progress.md. No result of the experiment exists. |
| 2026-12-08 | GPU tests | All pass (jobs 313611-313617, rows in research/progress.md): new rules on the GPU 7 passed; existing tests/gpu 44 passed; CPU 114 passed. Pilot next. |
| 2026-12-08 19:27 | Job 378748 | Pilot GW230609_010824 on short-gpu (A40), four rules. Preempted on each of 21 dispatches; rules (a), (b), (c) finished (593, 492, 538 s; ln Z 4.68, 5.02, 5.42); (d) never finished. |
| 2026-12-09 | Decision (user) | One event is enough for the demonstration: GW230609_010824. Rule (d) is taken from its existing P3 run (`o4b-pe-paper/artifacts/dev/priority_sampling/p3_compromised/GW230609_010824`: same incoherent selection, extrinsic samples and seed as production; made before the reference-time fix). Job 378748 killed. The four other events are not run. The final weighted draw with replacement stays as is. |
| 2026-12-09 | Analysis | `analyze.py --events GW230609_010824 --d-from-p3`: S against cogwheel (B' = 0.175): (a) 0.761, above; (b) 0.609, above; (c) 0.083, within; (d) 0.078, within. Figure `figs/fig1_GW230609_010824.png`. |
