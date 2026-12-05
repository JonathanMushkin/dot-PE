# Relative-binning reference time

dot-PE builds its relative-binning summary weights from a reference waveform placed at
`event_data.tcoarse`, the time of the event's GPS time in the data segment, with no arrival time.
The request `o4b-pe-paper/dev/bestfit_offset/HANDOFF_dotpe_reference_time.md` (2026-12-05) found
that the stored log-likelihoods of six production runs are 0.25 to 9 nats below the exact ones as
a result. The fix (commit 3950b09) moves the reference waveform of each detector to the arrival
time of the reference parameters in that detector. This folder holds the experiments, under
`research/protocol.md`.

Fifteen production runs are used, listed in `events.md` and chosen by `choose_events.py` from
the scan of `select_events.py`: the six runs of the `bestfit_offset` study, three control runs
whose reference arrival time is within 2.4 ms of `tcoarse`, and six runs at spread reference
arrival times (12 to 87 ms).

The coherent-stage experiment (`coherent/`) asks whether dot-PE's all-detector log-likelihood of
a posterior sample is lower than the exact one, before and after the fix. The incoherent-stage
experiment (`incoherent/`) asks the same of the per-detector maximum log-likelihood that selects
templates. These two are bug-fix experiments with a problem report and a solution report each.
The time-prior measurement (`time-edge/`) measures the remaining error, after the fix, as a
template is moved across the whole prior on arrival time. The reruns (`reruns/`) repeat two
production runs with the fix, GW240531_040326 as an affected run and GW240507_041632 as a control.

Design approvals (protocol "Hands-off approval") are rows of this folder's `progress.md`, the
dated log of decisions and jobs. Outputs go to `artifacts/research/rb-reference-time/`, which git
ignores.
