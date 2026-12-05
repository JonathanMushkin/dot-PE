# E3 measurement: remaining log-likelihood error across the arrival-time prior, after the fix

This report measures how well the fixed coherent stage reproduces the exact log-likelihood when a
template's arrival time is moved across the whole time prior, away from the reference arrival
time. The fix moves the relative-binning reference waveform to each detector's arrival time of the
reference parameters, so samples near that time are accurate (E1). Extrinsic samples far from it
still carry a time offset that relative binning must interpolate, and the request asks how large
the error is there.

Results made with dot-PE commit 3950b09 (branch `fix/rb-reference-time`), test code of the same
branch. Data: three production rundirs of the request (`../events.md`), read in place. No earlier
report is superseded.

## Question and answer

Question: how large is Δ, the dot-PE log-likelihood minus the exact one, as a function of the
arrival time of a template in the reference detector across the run's whole time prior?

Answer: within ±20 ms of the reference arrival time, |Δ| ≤ 0.46 nat in all three runs. Further
out, Δ swings between −6.7 and +4.6 nat, at times where the exact log-likelihood is at most −16
nat.

## Setup

### Runs and rows

- Runs: GW240531_040326 `run_2`, GW240625_073331 `run_1` and GW240615_160735 `run_1`, from the
  handoff set (the six runs of the request).
- Row: for each run, the posterior row with the largest `bestfit_lnlike` (log-likelihood
  maximized over distance): its bank template, extrinsic sample (sky position, polarization,
  arrival time), orbital phase and drawn distance.

### The sweep

The row's geocentre arrival time `t_geocenter` is moved by t_shift in both routes below. Sky
position, polarization, orbital phase, template and distance stay fixed. There are 41 equally
spaced values of t_shift. They move the arrival time in the prior's reference detector (H for
GW240531 and GW240625, L for GW240615) across the run's time prior:

    t_refdet ∈ [t0_refdet − dt0, t0_refdet + dt0],    dt0 = 70 ms

- t_refdet: the arrival time in the reference detector, after `tcoarse` (the event's reference
  time in the data segment).
- t0_refdet, dt0: the centre and half-width of the uniform prior on t_refdet in the run's
  `Posterior.json`.

The x axis of the figures is t_refdet − τ_ref,refdet:

    τ_ref,d = t_geocenter,ref + g_d(ra_ref, dec_ref; tgps)

- τ_ref,d: the arrival time of the reference parameters `par_dic_0` in detector d, after
  `tcoarse`, where the fix puts the reference waveform (`get_reference_arrival_times`).
- t_geocenter,ref, ra_ref, dec_ref: `par_dic_0`'s geocentre time and sky position.
- g_d: the delay from the geocentre to detector d.

For these three runs t0_refdet equals τ_ref,refdet to within 0.1 ms, so the prior's edges sit at
about ±70 ms on this axis.

### Δ, the log-likelihood difference

    Δ = lnL_dotpe − lnL_exact,    lnL = (d|h) / D − (h|h) / (2 D²)

- (d|h): the real part of the noise-weighted inner product of the data with the template, at 1
  Mpc.
- (h|h): the template's noise-weighted norm at 1 Mpc.
- D: the row's drawn distance in Mpc.
- lnL_dotpe: dot-PE's coherent stage (`LikelihoodCalculator.get_dh_hh_ieo`), with relative
  binning: sums over 378 frequency bins of summary weights (from `get_summary`) times the ratio of
  the template to the reference waveform.
- lnL_exact: the same inner products over every frequency of the FFT grid (cogwheel's
  `_compute_d_h`, `_compute_h_h`), at the row's standardized parameters with the same t_shift.

## Figures

Figure 1. How does Δ, dot-PE minus exact log-likelihood, vary across the time prior?

![E3, figure 1](figs/e3_fig1_delta.png)

- Within ±20 ms of the reference arrival time, |Δ| stays at or below 0.46 nat in all three runs.
- The first values beyond ±0.5 nat appear at 21 ms (GW240625_073331), 35 ms (GW240531_040326)
  and 49 ms (GW240615_160735).
- Between 35 and 70 ms on either side, Δ swings with both signs, from −6.7 nat (GW240625_073331,
  +66.5 ms) to +4.6 nat (GW240625_073331, −59.5 ms).

Figure 2. How low is the exact log-likelihood where |Δ| is large?

![E3, figure 2](figs/e3_fig2_exact.png)

The exact log-likelihood falls steeply away from the reference arrival time. At every sweep point
where |Δ| > 0.5 nat, it is −16 nat or lower: at most −15.8 (GW240531_040326), −46.9
(GW240625_073331) and −24.0 nat (GW240615_160735). The largest exact values on the sweep are
16.2, 97.2 and 45.7 nat.

Δ at the two prior edges:

| run | edge | t_refdet − τ_ref,refdet [ms] | max_d \|τ_de − τ_ref,d\| [ms] | Δ [nat] | exact lnL [nat] |
|---|---|---|---|---|---|
| GW240531_040326 | lower | −70.0 | 70.5 | +1.12 | −43.5 |
| GW240531_040326 | upper | +70.0 | 70.3 | −4.08 | −31.7 |
| GW240625_073331 | lower | −70.0 | 70.0 | −2.24 | −105.4 |
| GW240625_073331 | upper | +70.0 | 70.2 | −1.28 | −113.3 |
| GW240615_160735 | lower | −70.0 | 72.5 | −2.86 | −49.7 |
| GW240615_160735 | upper | +70.0 | 70.0 | +0.49 | −57.8 |

max_d |τ_de − τ_ref,d| is the largest distance, over detectors, between the shifted sample's
arrival time τ_de and the reference arrival time τ_ref,d.

## Limitations

1. One row per run and three runs. The error at a given offset depends on the template and the
   data, as E1 shows, so the 20 ms figure is specific to these rows.
2. The sweep step is 3.5 ms. The exact log-likelihood varies faster than that near its peak, so
   the curves do not reach the row's own peak value (for example, 16.2 nat on the sweep against
   44.8 nat at the row's own time in GW240531_040326).
3. Only the coherent stage is measured. The incoherent stage's time grid spans ±20 ms around
   τ_ref,d (128 times spaced by `event_data.times[1]` = 0.3125 ms), the range where |Δ| ≤ 0.46
   nat here.

## Reproduction

From the `fix/rb-reference-time` worktree, `dot_pe` at 3950b09:

```bash
A=$PWD/artifacts/research/rb-reference-time
python3 research/lsf_submit.py --name e3 --env dot-pe --mem-mb 24000 --walltime-min 180 -- \
  $PWD/research/rb-reference-time/time-edge/run_time_edge.py --dotpe $PWD --out $A/e3
python research/rb-reference-time/time-edge/figures.py $A/e3/time_edge.json \
  research/rb-reference-time/time-edge/figs
```

Job 143687 (2026-12-05), 1 core.
