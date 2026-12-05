## What

`IntrinsicSampleProcessor.get_summary` built the relative-binning (d|h) summary weights from a reference waveform at `event_data.tcoarse`, with no arrival time. Relative binning interpolates the ratio r(f) = h(f)/h0(f) between bin frequencies. A template that arrives t_d after `tcoarse` carries exp(−2πi f t_d) in that ratio. With t_d of tens of ms and bins up to 12 Hz wide, its phase turns by 2.5 to 4 rad across a bin, the spline cannot follow it, and (d|h) comes out low.

The fix places the reference of detector d at the arrival time of `par_dic_0` in that detector:

    h0_d(f) = h0(f) · exp(−2πi f t_ref,d),    t_ref,d = t_geocenter,0 + delay_d(ra_0, dec_0)

so the ratio carries only t_d − t_ref,d, a few ms near the posterior. This is the convention of cogwheel's `RelativeBinningLikelihood`.

- Only the (d|h) weights change. The (h|h) weights are bit-identical, because the factor cancels in h0 h0*. The template time shifts (`timeshift_dbe`) are unchanged, so stored `timeshift_dbe.npy` files stay valid.
- New `get_reference_arrival_times()`. `get_summary(reference_arrival_times_d=None)` accepts explicit times; zeros reproduce the old reference.
- Every consumer gets the fix through `get_summary`: the coherent stage, the thin/mp setup, the incoherent stage, evidence calibration, vetoing, and `dot_pe_gpu`.

## Tests

- `tests/test_reference_time.py` (4 tests) uses an injection 80 ms after `tcoarse`. It checks that the binned lnL is within 0.1 nat of exact with the fix and more than 0.5 nat off without it, that the (h|h) weights are unchanged, and that zero arrival times reproduce the old weights.
- `pytest tests/`: 72 passed on this branch and 68 on the base 2032732. The 4 extra are the new file.

## Evidence

Under `research/rb-reference-time/`, following `research/protocol.md`; the request came from o4b-pe-paper `dev/bestfit_offset/HANDOFF_dotpe_reference_time.md`.

- **Coherent stage, 500 posterior samples of 22 production runs:**
  - in the six runs of the `bestfit_offset` study, the error against the exact log-likelihood went from −10.1…+0.7 nat to −0.17…+0.46 nat;
  - the ten control runs (reference within 3.3 ms of `tcoarse`) changed by at most 0.019 nat.
- **Incoherent stage, same runs:** −9.5 nat → within ±0.46 nat.
- **Full reruns:**
  - GW240531_040326's best fit went 40.1 → 47.7 nat (cogwheel 47.5), and ln Z −0.42 → 2.86 (cogwheel 3.25); its marginals moved by less than the sampling noise of its 305 effective samples;
  - GW240507_041632, the request's control run (smallest loss), keeps its posterior within sampling noise.
- **Known limits:**
  - the error grows again for templates far from the reference arrival time (time-prior measurement: within ±20 ms of the reference arrival time the error is at most 0.46 nat);
  - GW231127_061546, whose posterior lies 40–64 ms from `par_dic_0`, is not fully fixed;
  - GW231102_052214 has an unrelated relative-binning error for heavy templates, opened as `research/rb-heavy-templates/`.

## Downstream

All production dot-PE runs carry this loss, by up to ~10 nat per sample in the affected runs. Rerunning or reweighting them is for the analysis repos.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_015Ha8CowgXaDTZuUXirm2SN
