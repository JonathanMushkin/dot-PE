# E3 design: remaining error across the arrival-time prior, after the fix

Class: measurement (protocol "Classification"), on the fix commit. Request: `HANDOFF_dotpe_reference_time.md`, point 3
of "The fix to build". It asks how large the residual is at the edge of the time prior, because
extrinsic samples far from the reference time still carry a large residual shift.

## Question

How large is Δ, the dot-PE log-likelihood minus the exact one, as a function of the arrival time
of a template in the reference detector, across the run's whole time prior?

There is no prediction: the request asks for the number.

## Control

None. The measure is a single quantity read across a range.

## Runs, rows and the time shifts

- Runs: three runs of the six `bestfit_offset` runs (GW240531_040326, GW240625_073331, GW240615_160735), which
  have the largest |τ_ref,d| of those six apart from GW240930. GW240930 is left out to keep two
  detector networks: GW240625 is HL, the other two HLV.
- Row: for each run, the row with the largest `bestfit_lnlike` of `samples.feather`.
- Swept variable: t_shift, added to the row's t_geocenter. In both routes, both the extrinsic
  sample's `t_geocenter` and the standardized `t_geocenter` move by the same t_shift. The values
  are 41 equally spaced points, chosen so that the arrival time in the prior's reference detector
  (`ref_det_name` of `Posterior.json`: H for GW240531 and GW240625, L for GW240615) covers
  [t0_refdet − dt0, t0_refdet + dt0]. That is the run's time prior
  (`Posterior.json` prior: `t0_refdet`, `dt0` = 0.07 s).
- Held fixed: the template, the sky position, ψ, φ, the distance, the code (fix commit 3950b09 or
  a later commit with the same `dot_pe`).

## Measure

Δ(t_shift), in nats: the dot-PE log-likelihood minus the exact one at the shifted parameters and
the row's drawn distance, defined as in E1 (`../coherent/design.md`, "Measure"). The output also
holds the exact log-likelihood itself, so that the report can say how far the edges are below the
peak.

## Glossary

The terms of E1, and in addition:

- t0_refdet, dt0: the centre and half-width of the uniform prior on the arrival time in the
  reference detector (cogwheel `UniformTimePrior`-type prior of `Posterior.json`).
- arrival time relative to the reference: τ_e,refdet − τ_ref,refdet in ms, for the prior's
  reference detector; the x axis of both figures.
- distance from the reference arrival time: max_d |τ_de − τ_ref,d| in ms, the largest distance over detectors between the
  shifted sample's arrival time and the reference's (recorded, stated in the table).

## Figure chain

1. For each run, how does Δ vary across the prior? Δ against the arrival time in the reference
   detector minus τ_ref of that detector (signed, in ms), one curve per run, with the prior edges
   (t0_refdet − τ_ref,refdet) ± dt0 marked.
2. How low is the exact log-likelihood where |Δ| is large? The exact lnL against the same axis,
   same curves.

The report states |Δ| at the two prior edges for each run, in a table.

## Confounders and how each is fixed

1. The template stays fixed while the time moves, so the exact lnL drops away from the peak. That
   is intended. Figure 2 shows it, so that Δ at the edges is read against the exact value there.

## Test code

`run_time_edge.py --dotpe PATH --out DIR`, one 1-core LSF job, which writes `time_edge.json`.
`figures.py` makes the two figures.

## Note, 2026-12-05 (after results)

Names only, no change to the experiment. Groups of runs are named by what defines them ("the six
`bestfit_offset` runs", "the six runs at spread reference times", "the three control runs") in
place of the coined "handoff set", "sweep set" and "control set"; "fractional deficit δ" is now
"relative shortfall s"; a row's "offset" is now its "largest arrival time after `tcoarse`". The
user flagged the coined names as meaningless.

