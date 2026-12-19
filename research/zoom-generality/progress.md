# zoom-generality: progress

| Date | Item | Decision or result |
|---|---|---|
| 2026-12-19 | Request (user): generality review of `zoom-extra-dims` with cold readers and reports | started |
| 2026-12-19 | Cold readers A (weights) and B (API, compatibility) on 1bd5328 | findings merged into review.md with dispositions |
| 2026-12-19 | Constraint: o4b-pe-paper ad-hoc rebuild relies on the default random streams | seeds kept and documented (review.md items 14, 15) |
| 2026-12-19 | Design review 1 (separate agent): 7 must-fix, 6 suggestions | all addressed in 9c2d350 (broad hand-set Gaussian for correctness, own references for aligned-spin and q_max, compatibility in the question with tolerances, p_target, failure rules, timing) |
| 2026-12-19 | Design review 2: two must-fix (symbol w used twice; compatibility fit weights unstated) | fixed (period T; equal weights, seed s, `n_sig` None) |
| 2026-12-19 | **Design approved** (protocol "Hands-off approval"): reviewed twice, findings resolved, committed and pushed | no result exists before this row |
