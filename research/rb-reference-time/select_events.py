#!/usr/bin/env python
"""Reference arrival time of every production dot-PE run of o4a-pe-paper and o4b-pe-paper.

For each event, the production rundir is the analysis repo's own choice
(`o4a_pe_paper.pe_lib.dotpe.production_or_latest`). From that run's `Posterior.json` (read as
plain JSON, nothing is written there) the script takes `par_dic_0`, `tgps` and the detector
names, and computes per detector

    tau_ref_d = par_dic_0["t_geocenter"] + time_delay_from_geocenter(d, ra, dec, tgps),

the arrival time in detector d after `tcoarse` of the reference waveform's parameters
(cogwheel's convention, `WaveformGenerator._get_shifts`).

Writes `artifacts/research/rb-reference-time/events_<repo>.json`. Run once per repo with the
`o4a-pe` env (`--repo o4a-pe-paper` or `--repo o4b-pe-paper`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from cogwheel import gw_utils

ANALYSIS_ROOT = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe")
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "artifacts/research/rb-reference-time"


def _find(d: dict | list, key: str):
    """First value stored under `key` anywhere in a nested JSON structure."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        items = d.values()
    elif isinstance(d, list):
        items = d
    else:
        return None
    for v in items:
        r = _find(v, key)
        if r is not None:
            return r
    return None


def reference_times(rundir: Path) -> dict:
    """par_dic_0-based reference arrival time per detector [s after tcoarse]."""
    post = json.loads((rundir / "Posterior.json").read_text())
    lk = post["init_kwargs"]["likelihood"]["init_kwargs"]
    par0 = lk["par_dic_0"]
    wfg = lk["waveform_generator"]["init_kwargs"]
    dets = list(wfg["detector_names"])
    tgps = float(wfg["tgps"])
    delays = gw_utils.time_delay_from_geocenter(
        tuple(dets), par0["ra"], par0["dec"], tgps
    )
    tau = np.ravel(delays) + float(par0["t_geocenter"])
    return {
        "rundir": str(rundir),
        "tgps": tgps,
        "detectors": dets,
        "t_geocenter_0": float(par0["t_geocenter"]),
        "tau_ref_ms": {d: 1e3 * float(t) for d, t in zip(dets, tau)},
        "max_abs_tau_ref_ms": 1e3 * float(np.max(np.abs(tau))),
        "has_samples": (rundir / "samples.feather").exists(),
        "has_extrinsic": (rundir / "extrinsic_samples.feather").exists(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True, choices=["o4a-pe-paper", "o4b-pe-paper"])
    a = ap.parse_args()
    root = ANALYSIS_ROOT / a.repo
    sys.path.insert(0, str(root / "src"))
    from o4a_pe_paper.pe_lib import dotpe  # read-only use of the repo's run choice

    out = {}
    for evdir in sorted(p for p in dotpe.DOTPE_OUT_DIR.iterdir() if p.is_dir()):
        try:
            rd = dotpe.production_or_latest(evdir.name)
        except Exception as exc:  # noqa: BLE001 - a missing spec is reported, not fatal
            out[evdir.name] = {"error": f"spec: {exc!r}"}
            continue
        if rd is None or not (rd / "Posterior.json").exists():
            out[evdir.name] = {"error": "no production run with Posterior.json"}
            continue
        try:
            out[evdir.name] = reference_times(rd)
        except Exception as exc:  # noqa: BLE001
            out[evdir.name] = {"error": repr(exc), "rundir": str(rd)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"events_{a.repo}.json"
    path.write_text(json.dumps(out, indent=1))
    ok = [v for v in out.values() if "error" not in v]
    print(f"{a.repo}: {len(ok)} runs, {len(out) - len(ok)} errors -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
