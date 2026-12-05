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
| 2026-12-05 | exploration (unit-test sizing, not reported) | Injection of `tests/test_reference_time.py` (30+25 Msun, HLV O3 ASDs, default fbin of 378 bins), reference at `tcoarse`. The binned lnL minus the exact lnL is −0.06 at τ ≈ −9 to −16 ms, −0.19 at 24–31 ms, and −36.1 (of 220.7) at 64–71 ms. With the reference at the arrival time, every value is within 0.01. The loss is strongly nonlinear in the offset, so the unit test uses an 80 ms geocentre offset. |
| 2026-12-05 | fix written | `get_summary(reference_arrival_times_d=None)` and `get_reference_arrival_times()`. Weights only, as the 2026-12-05 "handoff construction" row says. `tests/test_reference_time.py`: 4 passed locally (12 s, 1 core). |
| 2026-12-05 | E1, E2 designs approved | The reviewer agent read the designs against the protocol and the handoff. First pass (on b568999): approve after fixes, with 3 blocking findings (the SNR confounder; a disproof with no statistic; the E2 formula in b568999 taking Re before the phasor and adding tcoarse twice) and 7 minor. All were fixed in 3950b09 and ce0e699. Second pass: all 10 resolved, approve. Note for the reports: the Spearman threshold was set after the exploration row on the unit-test injection above, which was not part of any experiment's data. |
| 2026-12-05 03:18 | E1 problem jobs | 143425–143439, 1 core and 16 GB each, physics-short, base commit 2032732. All done, at most 2 GB peak and about 2.5 min. 15 outputs, 348 rows. |
| 2026-12-05 | E1 check fix | The `three_routes` check in `report_figures.py` first compared lnL at our matched row's distance. In GW240930 random_0, (i, e, o) repeats in `samples.feather` with another drawn distance, which gave a 0.69 nat difference with (d\|h) and (h\|h) identical. The check now evaluates at `three_routes.json`'s own distance: largest difference 1.4e-13 nat. Only the check changed, not the test. |
| 2026-12-05 03:21 | E2 problem jobs | 143452–143466, 1 core and 24 GB each, base commit. |
