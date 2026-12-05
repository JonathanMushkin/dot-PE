#!/usr/bin/env python
"""Choose the affected and control runs from the output of `select_events.py`.

The rules are fixed in `design.md` before any likelihood is computed. The pool is every
production run that has a `samples.feather`, an `extrinsic_samples.feather`, and bank folders
(from its `run_kwargs.json`) that still hold their waveforms. The run is chosen by its m,
the largest |tau_ref_d| over detectors, in ms.

1. The six runs of the `bestfit_offset` study (`three_routes.py`), whatever their m.
2. The three control runs: the pool runs with the smallest m.
3. The six runs at spread reference times: from the pool without the above, the run nearest
   each of the quantiles 1/6, 2/6, ..., 6/6 of m.

The `set` keys of `events.json` ("handoff", "control", "sweep") are internal identifiers;
`GROUP` gives the text used in reports and figures.

Writes `events.json` and `events.md` next to this script.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts/research/rb-reference-time"
ROOT = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe")
O4B = ROOT / "o4b-pe-paper/artifacts/pe/dotpe"
HANDOFF = {
    "GW240531_040326": O4B / "GW240531_040326/run_2",
    "GW240930_123408": O4B / "GW240930_123408/run_2",
    "GW240507_041632": O4B / "GW240507_041632/run_6",
    "GW230706_104333": ROOT / "o4a-pe-paper/artifacts/pe/dotpe/GW230706_104333/run_0",
    "GW240625_073331": O4B / "GW240625_073331/run_1",
    "GW240615_160735": O4B / "GW240615_160735/run_1",
}
QUANTILES = [k / 6 for k in range(1, 7)]
GROUP = {
    "handoff": "`bestfit_offset` study",
    "control": "control (reference within 2.4 ms)",
    "sweep": "spread reference times",
}
N_CONTROL = 3


def banks_present(rundir: Path) -> bool:
    """True if every bank folder of the run still has its waveforms and config."""
    kw = json.loads((rundir / "run_kwargs.json").read_text())
    folders = kw["bank_folder"]
    folders = folders if isinstance(folders, list) else [folders]
    return all(
        (Path(f) / "bank_config.json").exists() and (Path(f) / "waveforms").is_dir()
        for f in folders
    )


def main() -> int:
    import sys

    sys.path.insert(0, str(HERE))
    from select_events import reference_times

    pool = {}
    for repo in ("o4a-pe-paper", "o4b-pe-paper"):
        for ev, v in json.loads((ART / f"events_{repo}.json").read_text()).items():
            if "error" in v or not (v["has_samples"] and v["has_extrinsic"]):
                continue
            if not banks_present(Path(v["rundir"])):
                continue
            pool[ev] = v | {"repo": repo}

    chosen = {}
    for ev, rd in HANDOFF.items():
        chosen[ev] = reference_times(rd) | {"set": "handoff"}
    rest = {ev: v for ev, v in pool.items() if ev not in HANDOFF}
    by_m = sorted(rest, key=lambda ev: rest[ev]["max_abs_tau_ref_ms"])
    for ev in by_m[:N_CONTROL]:
        chosen[ev] = rest[ev] | {"set": "control"}
    rest = {ev: rest[ev] for ev in by_m[N_CONTROL:]}
    names = list(rest)
    m = np.array([rest[ev]["max_abs_tau_ref_ms"] for ev in names])
    for q in QUANTILES:
        target = np.quantile(m, q)
        order = np.argsort(np.abs(m - target))
        ev = next(names[j] for j in order if names[j] not in chosen)
        chosen[ev] = rest[ev] | {"set": "sweep", "quantile": q}

    (HERE / "events.json").write_text(json.dumps(chosen, indent=1))
    lines = [
        f"Pool: {len(pool)} production runs with samples, extrinsic samples and banks on "
        "disk. m is max over detectors of |tau_ref_d|, the reference arrival time in detector "
        "d after `tcoarse` (ms): the arrival time of the reference parameters `par_dic_0`.",
        "",
        "| group of runs | event | run | m [ms] | tau_ref_d [ms] |",
        "|---|---|---|---|---|",
    ]
    for ev, v in chosen.items():
        tau = ", ".join(f"{d} {t:.1f}" for d, t in v["tau_ref_ms"].items())
        run = "/".join(Path(v["rundir"]).parts[-5:])
        lines.append(
            f"| {GROUP[v['set']]} | {ev} | `{run}` | {v['max_abs_tau_ref_ms']:.1f} | {tau} |"
        )
    (HERE / "events.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
