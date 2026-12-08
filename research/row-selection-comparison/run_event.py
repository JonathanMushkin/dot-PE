#!/usr/bin/env python
"""Run the four row-selection rules of `design.md` for one event on one GPU, in sequence.

All four rules, (a) "bestfit", (b) "phase_marginalized_bestfit", (c) "priority" and (d)
"phase_marginalized_priority", reuse the production run's incoherent selection and extrinsic
samples, with its settings, so that only the rule differs. An arm whose rundir already has
`summary_results.json` is skipped (resubmission after a time limit). `--dry-run` (CPU) checks
the inputs and prints the keyword arguments of each arm without running anything.

Output: `artifacts/research/row-selection-comparison/<event>/<arm>/` and `manifest.json`
next to them (commit, GPU, wall time per arm).
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import dot_pe  # noqa: E402

assert Path(dot_pe.__file__).resolve().is_relative_to(ROOT), dot_pe.__file__

ARTIFACTS = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe")
OUT = ROOT / "artifacts/research/row-selection-comparison"
ARMS = {
    "a": "bestfit",
    "b": "phase_marginalized_bestfit",
    "c": "priority",
    "d": "phase_marginalized_priority",
}
KEYS = (
    "event",
    "bank_folder",
    "n_ext",
    "n_phi",
    "n_t",
    "blocksize",
    "single_detector_blocksize",
    "seed",
    "size_limit",
    "draw_subset",
    "max_incoherent_lnlike_drop",
    "mchirp_guess",
)


def production_kwargs(repo: str, event: str, run: str) -> dict:
    """The production run's settings that the GPU runner takes."""
    kw = json.loads(
        (ARTIFACTS / repo / "artifacts/pe/dotpe" / event / run / "run_kwargs.json").read_text()
    )
    out = {k: kw[k] for k in KEYS if kw.get(k) is not None}
    out["max_bestfit_lnlike_diff"] = float(kw.get("max_bestfit_lnlike_diff", 20.0))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event", required=True)
    ap.add_argument("--repo", required=True, choices=("o4a-pe-paper", "o4b-pe-paper"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", default="abcd")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = OUT / a.event
    out.mkdir(parents=True, exist_ok=True)
    base = production_kwargs(a.repo, a.event, a.run) | {"event_dir": str(out)}
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except FileNotFoundError:
        gpu = "none"
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    manifest.update(
        {"event": a.event, "production": f"{a.repo}/{a.run}", "settings": base,
         "commit": commit, "host": socket.gethostname(), "gpu": gpu}
    )  # fmt: skip
    manifest.setdefault("arms", {})
    prod = ARTIFACTS / a.repo / "artifacts/pe/dotpe" / a.event / a.run
    inds = {p.parent.name: str(p) for p in sorted((prod / "banks").glob("*/intrinsic_samples.npz"))}
    if len(inds) != len(base["bank_folder"]):
        raise ValueError(f"{len(inds)} incoherent selections for {len(base['bank_folder'])} banks")
    for f in ("extrinsic_samples.feather", "response_dpe.npy", "timeshift_dbe.npy"):
        if not (prod / f).exists():
            raise FileNotFoundError(prod / f)
    recycle = {"load_inds": True, "inds_path": inds,
               "extrinsic_samples": str(prod / "extrinsic_samples.feather")}  # fmt: skip
    manifest["recycled_from"] = str(prod)
    if a.dry_run:
        for arm in a.arms:
            print(arm, json.dumps(base | recycle | {"row_selection": ARMS[arm]}, indent=1))
        return 0
    from dot_pe_gpu.run import run

    for arm in a.arms:
        rd = out / arm
        if (rd / "summary_results.json").exists():
            print(f"[{arm}] done before, skipped", flush=True)
            continue
        kw = base | recycle | {"rundir": str(rd), "row_selection": ARMS[arm]}
        t0 = time.time()
        print(f"[{arm}] {ARMS[arm]} start", flush=True)
        run(**kw)
        dt = time.time() - t0
        s = json.loads((rd / "summary_results.json").read_text())
        manifest["arms"][arm] = {"row_selection": ARMS[arm], "wall_s": dt, "commit": commit,
                                 "gpu": gpu, "summary": s}  # fmt: skip
        mpath.write_text(json.dumps(manifest, indent=1))
        print(f"[{arm}] {ARMS[arm]} done in {dt:.0f} s; ln Z {s['ln_evidence']:.3f}, "
              f"n_eff {s['n_effective']:.0f}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
