## IMRPhenomXODE precessing waveforms: resample the ODE solution, tolerance 1e-6

### Problem

dot-PE generates its bank waveforms with IMRPhenomXODE, which cogwheel calls with integration tolerance 1e-3. XODE integrates the spin-precession equations with `scipy.integrate.solve_ivp`. It then fits the precession angles with cubic splines through the solver's accepted steps only (`IMRPhenomXODE/precLib.py`, `wrap_ODE_fast_Euler_only`). The solver often takes only 9–26 steps, and the splines then misrepresent the angles. As a result, a precessing waveform changes by up to order 1 with:
- the tolerance;
- the first requested frequency (bank `fbin` start at 15 Hz, event data at 20 Hz).

Tightening the tolerance alone does not fix this. Released XODE at 1e-6 is still off by up to 7 %, and it stalls on some heavy templates. This produced the GW231102_052214 likelihood differences between dot-PE and cogwheel (up to about 7 nat).

### Change

- `dot_pe/xode_settings.py` (new). Installed on `import dot_pe`, by replacing `precLib.integ` in the process; cogwheel's files are unchanged.
  - The solver's dense output (`dense_output=True`) is resampled at 800 evenly spaced points per integration interval before XODE fits its splines.
  - The tolerance is 1e-6.
  - A solve that fails, or exceeds 20000 right-hand-side evaluations, is repeated at a 10 times looser tolerance, up to 1e-3. This happens on heavy templates whose f_ref is far above the ISCO frequency, where the backward solve otherwise never ends.
- `waveform_banks`: `bank_config.json` records `xode_settings`.
- `utils.validate_bank_configs`: warns for XODE banks made without these settings. **Existing banks need regenerating.**
- `tests/test_xode_settings.py`: 10 tests. The waveform is checked against a converged reference and for start-frequency independence, and the comparison against released XODE confirms the tests detect the problem.

### Evidence

Problem and solution reports in `research/rb-heavy-templates/likelihood/`. Test setup:
- 400 random templates from 8 production banks;
- Gaussian noise at network SNR 20;
- the signal is the converged waveform (XODE with a fine step limit);
- measured: Δ, dot-PE's log-likelihood minus the exact one, at the injected parameters.

| | \|Δ\| > 1 nat | median bank-waveform error | control (signal = bank waveform) \|Δ\| > 1 nat |
|---|---|---|---|
| before | 78 / 389 (up to 425 nat) | 1.9e-2 | 2 / 389 |
| after | 6 / 389 | 2e-5 | 2 / 389 |

Five of the six remaining are heavy templates (365–571 M☉), with f_ref = 50 Hz above the ISCO frequency. For those, even the converged waveform had to fall back to tolerance 1e-6 (XODE's solver fails at 1e-7). The sixth is a relative-binning error (Δ equal to its control's).

On 400 other templates, the bank waveform's error is:
- with the fix: median 1.9e-5, and below 5e-3 for 96 %;
- released: median 1.6e-2, and below 5e-3 for 9.5 %.

Cost per bank waveform (378 frequencies):

| | median | 99th percentile | max |
|---|---|---|---|
| with the fix | 0.018 s | 1.2 s | 1.6 s |
| released | 0.007 s | 0.14 s | 0.18 s |

Dependence on the first frequency (15 Hz, as the banks; 20 Hz, as the event data), `explore/start_check.py` (exploration):

- 800 bank templates (100 per bank, a draw not used elsewhere): the relative difference between the two waveforms has median 3.2e-4 with released XODE (27 templates above 5e-3, largest 0.11) and 1.1e-7 with the fix (largest 3.0e-3).
- GW231102_052214 run_0, 271 posterior draws, lnL computed fresh (production banks not regenerated): with the fix, |lnL from 15 Hz − lnL from 20 Hz| has median 0.002 nat, 0 above 1 nat, largest 0.90; no call failed. With released XODE, 9 of the 225 draws that completed differ by more than 1 nat, and 46 draws have a failed call.

### Not fixed

- **Templates whose f_ref = 50 Hz is far above f_ISCO have no converged XODE waveform.** The precession ODE is integrated backward from f_ref through the merger region, and the waveform changes at order 1 with the tolerance under any solver setting. GW231102's max-posterior template (223 + 41 M☉, f_ISCO ≈ 17 Hz) is one: lnL 30.2 stored, −38.0 with the fix, and neither waveform is determined. Possible remedies (a lower f_ref for heavy banks, excluding such templates, another model) need a separate decision.

- In roughly 2 % of templates (heavy, or mass ratio near 0.1, with f_ref above f_ISCO), XODE's waveform changes between tolerance 1e-6 and 1e-7 under any solver setting.
- Relative-binning errors of up to about 50 nat in very_low_q_bank_57 (q < 0.14), against references without in-plane spins. These are independent of this fix, and the control shows them before and after.
- **Existing banks need regenerating** to benefit. Until then, `validate_bank_configs` warns.

### Tests

`pytest tests/`: 82 passed (72 existing + 10 new), job 165803.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_015Ha8CowgXaDTZuUXirm2SN
