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
| 2026-12-05 20:01 | Job 163027 done | Exploration: with the GW231102 reference, synthetic data. The reference itself: reconstruction error 1.1 %, mostly in the fade bands of m = 3, 4 (around 220 and 300 Hz). drawn_5, drawn_14: the error enters in steps at 42, 63, 88 Hz, below every fade band. |
| 2026-12-05 20:02 | Job 163058 | Exploration: the steps belong to modes m = 2, 3, 4 at about m × 21 Hz; the reference amplitude is smooth there. |
| 2026-12-05 20:04 | Job 163069 | Exploration: the precessing template drawn_5 itself oscillates rapidly in amplitude and phase in bands at m × 21 Hz; with in-plane spins set to zero the bands are absent. |
| 2026-12-05 20:06 | Job 163077 | Exploration on the real GW231102 data (read only): Re(d \| ĥ − h)/D accounts for the production error (drawn_13 +6.73 of +6.82 nat, drawn_14 +4.79 of +5.04, drawn_5 +3.21 of +2.79, drawn_6 −0.016 of −0.022). Relative reconstruction error on the real data 30–45 % for the first three, 0.3 % for drawn_6. Real data start at 20 Hz (both events); bank `fbin` start at 15 Hz. |
| 2026-12-05 20:07 | Job 163090 | Exploration: IMRPhenomXODE evaluated on a grid starting at 15 Hz vs at 20 Hz (cogwheel passes `f_lower = f[0]`): relative difference on f ≥ 20 Hz 29 %, 26 %, 40 % (drawn_13, 14, 5), 0.25 % (drawn_6); exactly 0 with in-plane spins set to zero. |
| 2026-12-05 20:17 | Job 163157 | Exploration: same comparison with XODE's integration tolerance (cogwheel `xode.CONFIG` atol = rtol = 1e-3). Against the 1e-6 waveform: at 1e-3, start 15 Hz is off by 29–35 %, start 20 Hz by 3–20 %; at 1e-4 both 0.1–1.6 %; at 1e-5 both 0.04–0.13 %. XODE returns NaN at 1e-7. |
| 2026-12-05 | Open decision | The production errors of GW231102 trace to IMRPhenomXODE's integration tolerance in precessing templates, not to relative binning or the ringdown fade. The research question changes; written at the top of README.md and put to the user before any design. |
