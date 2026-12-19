# zoom-generality: progress

| Date | Item | Decision or result |
|---|---|---|
| 2026-12-19 | Request (user): generality review of `zoom-extra-dims` with cold readers and reports | started |
| 2026-12-19 | Cold readers A (weights) and B (API, compatibility) on 1bd5328 | findings merged into review.md with dispositions |
| 2026-12-19 | Constraint: o4b-pe-paper ad-hoc rebuild relies on the default random streams | seeds kept and documented (review.md items 14, 15) |
| 2026-12-19 | Design review 1 (separate agent): 7 must-fix, 6 suggestions | all addressed in 9c2d350 (broad hand-set Gaussian for correctness, own references for aligned-spin and q_max, compatibility in the question with tolerances, p_target, failure rules, timing) |
| 2026-12-19 | Design review 2: two must-fix (symbol w used twice; compatibility fit weights unstated) | fixed (period T; equal weights, seed s, `n_sig` None) |
| 2026-12-19 | **Design approved** (protocol "Hands-off approval"): reviewed twice, findings resolved, committed and pushed | no result exists before this row |
| 2026-12-19 | Style pass after user question (namespace, 88 columns, docstrings, shadowing); experiment job 139873 held (bstop) during the edits and released at b22d0da | zoom tests 32 passed locally; AST comparison: only the intended renames |
| 2026-12-19 | Report [2026-12-19_feature.md](2026-12-19_feature.md): design reviewer (3 rounds) and numbers-and-terms reviewer (4 rounds) | no flags at 665022a; report final |

## Jobs

| Job | Submitted | Queue, cores | Purpose | Wall time | Peak memory | Exit | Outcome |
|---|---|---|---|---|---|---|---|
| 139862 | 2026-12-19 10:09:09 | physics-medium, 2 | full CPU suite (dd563d9) | — | — | killed | relative `tests` path under `cd /tmp`; resubmitted |
| 139863 | 2026-12-19 10:09:18 | physics-medium, 2 | full CPU suite (dd563d9) | 1690 s | 16.8 GB | 0 | 132 passed, 11 skipped (GPU tests) |
| 139873 | 2026-12-19 10:11:02 | physics-short, 1 | experiment (correctness, backward_compat, efficiency), after 139863; held 10:2x–10:37 during the style pass, ran at b22d0da | 1495 s (10:37:35–11:02:29) | 0.74 GB | 0 | correctness 14/14 pass; compatibility 9/9 pass; ε P1: C3 0.0099, C7 0.234, C9 0.915; P0: 1.000, 0.452, 0.310 |
