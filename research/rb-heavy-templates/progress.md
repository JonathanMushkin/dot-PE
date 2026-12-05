# Progress: relative-binning error for heavy templates

Branch `fix/rb-heavy-templates`, from `fix/rb-reference-time` df563d2 (the reference-time fix
3950b09 is included, so arrival-time errors are absent from these tests). Worktree
`~/dot-pe-future-rbheavy`. Protocol: `research/protocol.md`, bug-fix class.

| Date | Item | Detail |
|---|---|---|
| 2026-12-05 | Request | User: "start the research protocol to solve this, in a dedicated branch, with controlled experiments (not events) ... avoid putting too much weight into small number of examples." The user's hypothesis (same day): "it could be a ringdown thing. maybe we should re-evaluate the reference waveform without the fade-ringdown?" |
| 2026-12-05 | Harness | `harness.py`: noise-free synthetic data (HLV, O3 analytic ASDs, 120 s, 15–1600 Hz), bank_57 waveform settings and bins; dot-PE route as in the coherent stage, exact route on the full grid. Exploration check (`explore/check_harness.py`, login node, under 1 min): template equal to the reference gives Δ = −0.001 nat (30+25 solar masses) and −0.048 nat (GW231102 reference) at network SNR 20. |
| 2026-12-05 19:50 | Job 162944 | Exploration (`explore/gw231102_templates.py`), 1 core, 8 GB: the 21 GW231102_052214 templates of the reference-time study against its reference, with and without Gaussian noise, with and without the ringdown fade, at network SNR 8. Purpose: choose which factor the controlled design must vary. |
| 2026-12-05 19:51 | Job 162949 | Exploration done (206 s, 1.3 GB). Synthetic, SNR 8: noise-free errors ≤ 0.35 nat; with one Gaussian-noise draw up to 1.26 nat; without `_stall_ringdown` every value is NaN (the reference is exactly zero at some bins). The production errors (up to +6.8 nat) are not reproduced. |
| 2026-12-05 19:56 | Job 163007 | Exploration: stored bank waveforms of 5 GW231102 templates equal freshly generated ones bit for bit. A corrupted bank is excluded. |
| 2026-12-05 19:59 | Job 163026 | Exploration: the reconstructed template ĥ (reference × spline of the ratio) gives dot-PE's (d|h) to 1e-16 relative. GW231102 reference: reconstruction error 1.2 % for the template equal to the reference, 0.19 % for 1.4× the mass. |
| 2026-12-05 20:01 | Job 163027 | Exploration: reconstruction error against frequency, with the fade band of each mode. |
| 2026-12-05 | Events list | GW230608_205047 added to the README list at the user's request (dot-PE production log-likelihoods about 3 nat above cogwheel's). |
