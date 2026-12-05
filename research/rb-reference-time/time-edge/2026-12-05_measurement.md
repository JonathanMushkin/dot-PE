# Log-likelihood error across the arrival-time prior, after the fix

The fix places the relative-binning reference waveform of each detector at the arrival time of
the run's reference parameters in that detector. Posterior samples arrive close to that time, and
there the coherent-stage log-likelihood now agrees with the exact one (coherent-stage solution
report). Extrinsic samples are drawn across the whole prior on arrival time, which extends well beyond
the posterior, and the request asks how large the error is there. This report measures that
error for three runs as a template is moved across the prior.

The results were made with dot-PE commit 3950b09 (branch `fix/rb-reference-time`) and the test
code of that branch. The data are three production runs, read in place: GW240531_040326 `run_2`,
GW240625_073331 `run_1` and GW240615_160735 `run_1`, three of the six runs of the
`o4b-pe-paper/dev/bestfit_offset` study (`../events.md`). No earlier report is superseded.

## Question and answer

How large is the coherent-stage log-likelihood error, dot-PE minus exact, as a template's arrival
time moves across the run's prior on arrival time?

Within 20 ms of the reference arrival time the error is at most 0.46 nat in all three runs;
further out it swings between −6.7 and +4.6 nat, but only where the exact log-likelihood is −15.8
nat or lower.

## Setup

### The time shifts

For each run the test takes the posterior sample with the largest distance-maximized
log-likelihood (`bestfit_lnlike`), which fixes a bank template, a sky position, a polarization, an
orbital phase and a distance. Its geocentre arrival time is then set to 41 equally spaced values. The
prior on arrival time is defined in one detector, `ref_det_name` of `Posterior.json` (H for
GW240531_040326 and GW240625_073331, L for GW240615_160735), here called the prior's detector;
the 41 values make the sample's arrival time in that detector cover the prior

    t0_refdet − dt0 ≤ t_refdet ≤ t0_refdet + dt0,    dt0 = 70 ms

where t_refdet is the arrival time in the prior's detector, measured from `tcoarse` (the time of
the event's GPS time in the data segment), and t0_refdet and dt0 are the centre and half-width of
the run's uniform prior on it (`Posterior.json`). Everything except the arrival time stays fixed.

The x axis of the figures is t_refdet minus the run's reference arrival time in the same
detector, which is the arrival time of the reference parameters `par_dic_0` there
(`get_reference_arrival_times`). For
these three runs the prior's centre equals the reference arrival time to within 0.1 ms, so the
prior's edges sit at ±70 ms on that axis. The spacing is 3.5 ms.

### Log-likelihood error

    Δ = lnL_dot-PE − lnL_exact,    lnL = (d|h) / D − (h|h) / (2 D²)

Here (d|h) is the real part of the noise-weighted inner product of the data with the template at
1 Mpc, (h|h) the template's noise-weighted norm at 1 Mpc, and D the sample's distance in Mpc.
lnL_dot-PE is the coherent stage's value (`LikelihoodCalculator.get_dh_hh_ieo`), which uses
relative binning: sums over 378 frequency bins of summary weights (from `get_summary`) times the
ratio of template to reference waveform. lnL_exact sums the same inner products over every
frequency of the data (cogwheel's `_compute_d_h` and `_compute_h_h`), at the sample's physical
parameters with the same arrival time.

## Figures

How does the log-likelihood error vary across the prior on arrival time?

![log-likelihood error across the time prior](figs/e3_fig1_delta.png)

Within 20 ms of the reference arrival time the error stays at or below 0.46 nat in all three runs.
The errors closest to the reference arrival time that exceed 0.5 nat are at −21 ms and +38.5 ms
in GW240625_073331, at ±35 ms in GW240531_040326, and at ±49 ms in GW240615_160735. Between 35 and 70 ms on either side the error swings with both signs,
from −6.7 nat (GW240625_073331, +66.5 ms) to +4.6 nat (GW240625_073331, −59.5 ms).

How low is the exact log-likelihood where the error is large?

![exact log-likelihood across the time prior](figs/e3_fig2_exact.png)

The exact log-likelihood falls steeply away from the reference arrival time. Wherever the error
exceeds 0.5 nat, the exact log-likelihood is at most −15.8 nat in GW240531_040326, −46.9 nat in
GW240625_073331 and −24.0 nat in GW240615_160735; its largest values over the 41 shifted
arrival times are 16.2, 97.2 and 45.7 nat. The error at the two edges of the prior:

| run | prior edge | arrival time − reference arrival time, prior's detector [ms] | largest \|arrival time − reference arrival time\| over detectors [ms] | dot-PE minus exact log-likelihood [nat] | exact log-likelihood [nat] |
|---|---|---|---|---|---|
| GW240531_040326 | lower | −70.0 | 70.5 | +1.12 | −43.5 |
| GW240531_040326 | upper | +70.0 | 70.3 | −4.08 | −31.7 |
| GW240625_073331 | lower | −70.0 | 70.0 | −2.24 | −105.4 |
| GW240625_073331 | upper | +70.0 | 70.2 | −1.28 | −113.3 |
| GW240615_160735 | lower | −70.0 | 72.5 | −2.86 | −49.7 |
| GW240615_160735 | upper | +70.0 | 70.0 | +0.49 | −57.8 |

## Limitations

One sample per run and three runs were measured. The error at a given arrival time also depends on
the template and the data, as the coherent-stage reports show, so the 20 ms found here is specific
to these samples. The 3.5 ms spacing is coarser than the width of the log-likelihood peak, so the 41
shifted arrival times miss the sample's own peak value (16.2 nat at best against 44.8 nat at the
sample's own time in GW240531_040326). Only the coherent stage is measured; the incoherent stage's
time grid spans ±20 ms around the reference arrival time, the range in which the error here stays
at or below 0.46 nat.

## Reproduction

From the `fix/rb-reference-time` worktree, `dot_pe` at 3950b09:

```bash
A=$PWD/artifacts/research/rb-reference-time
python3 research/lsf_submit.py --name e3 --env dot-pe --mem-mb 24000 --walltime-min 180 -- \
  $PWD/research/rb-reference-time/time-edge/run_time_edge.py --dotpe $PWD --out $A/e3
python research/rb-reference-time/time-edge/figures.py $A/e3/time_edge.json \
  research/rb-reference-time/time-edge/figs
```

LSF job 143687 (2026-12-05), one core.
