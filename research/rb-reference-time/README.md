# Relative-binning reference time

dot-PE builds its relative-binning summary weights from a reference waveform placed at
`event_data.tcoarse`, with no arrival time. The request
(`o4b-pe-paper/dev/bestfit_offset/HANDOFF_dotpe_reference_time.md`, 2026-12-05) reports that the
stored log-likelihoods are 0.25 to 9 nats below the exact ones as a result. This folder holds the
experiments of the fix, under `research/protocol.md`.

| Folder | Question | Class |
|---|---|---|
| `coherent/` | E1: is the coherent-stage log-likelihood of a posterior row below the exact one? | bug fix (problem + solution) |
| `incoherent/` | E2: is the incoherent stage's per-detector maximum below the exact one? | bug fix (problem + solution) |
| `time-edge/` | E3: how large is the remaining error across the time prior, after the fix? | measurement |
| `reruns/` | E4: full reruns of GW240531_040326 (affected) and GW240507_041632 (control) | measurement |

Design approvals (protocol "Hands-off approval") are rows of this folder's `progress.md`, not of
`research/progress.md`.

The events are in `events.md` (`select_events.py`, `choose_events.py`), and the dated log is
`progress.md`. Outputs go to `artifacts/research/rb-reference-time/` (git-ignored).
