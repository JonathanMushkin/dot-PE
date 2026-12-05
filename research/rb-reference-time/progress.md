# rb-reference-time: progress log

Branch `fix/rb-reference-time`, from `origin/size-limit` 2032732. Worktrees:
- `~/dot-pe-future-rbfix`, this branch;
- `~/dot-pe-future-rbbase`, the base commit 2032732, detached.

Request: `o4b-pe-paper/dev/bestfit_offset/HANDOFF_dotpe_reference_time.md`, from the user on
2026-12-05.

| Date | Item | Detail |
|---|---|---|
| 2026-12-05 | branch | Production commit 4516a13 is an ancestor of 2032732. `get_summary`, `get_components` and `get_dh_hh_ieo` are the same in both. Since 4516a13, `likelihood_calculating.py` and `coherent_processing.py` have only gained the incoherent-bound mask, which is not used in the per-row recomputation. |
| 2026-12-05 | handoff construction | The handoff also multiplies `timeshift_dbe` by exp(+2πi f τ_ref,d). Together with the shifted weights, that applies the reference shift twice. `split_loss.py` changes only the weights. The fix follows `split_loss.py`: weights only. |
| 2026-12-05 | event selection | `select_events.py` (o4a: 134 runs, 1 without Posterior.json; o4b: 161 runs) and `choose_events.py` give `events.json` and `events.md`. These are inputs chosen by a rule written before the scan: production runs only, no likelihood computed. |
