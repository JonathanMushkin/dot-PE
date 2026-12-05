#!/usr/bin/env python
"""E4: rerun a production dot-PE run with the dot-PE checkout `--dotpe` (design.md).

The production `run_kwargs.json` is copied, with `rundir` set to `<out>/<event>`, `event_dir`
removed, `n_workers` 7 and `profile` True, as in `o4a_pe_paper.pe_lib.dotpe.run_dotpe`. Keys
that `mp_inference.run` does not take are dropped and listed. Writes `rerun_info.json` (wall
time, commit, kwargs) in the rundir.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coherent"))
from run_rows import git_commit  # noqa: E402

EVENTS = HERE.parent / "events.json"
RUNS = {
    "GW240531_040326": "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/"
    "o4b-pe-paper/artifacts/pe/dotpe/GW240531_040326/run_2",
    "GW240507_041632": "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/"
    "o4b-pe-paper/artifacts/pe/dotpe/GW240507_041632/run_6",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, required=True)
    ap.add_argument("--event", required=True, choices=sorted(RUNS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--extrinsic-from-production",
        action="store_true",
        help="pass production's extrinsic_samples.feather (E4 control)",
    )
    a = ap.parse_args()
    sys.path.insert(0, str(a.dotpe))
    import dot_pe
    from dot_pe import mp_inference

    assert Path(dot_pe.__file__).resolve().is_relative_to(a.dotpe.resolve())
    prod = Path(RUNS[a.event])
    kw = json.loads((prod / "run_kwargs.json").read_text())
    kw = {k: (None if v == "None" else v) for k, v in kw.items()}
    kw.pop("event_dir", None)
    rundir = a.out / a.event
    if rundir.exists():
        raise FileExistsError(rundir)
    kw |= {"rundir": str(rundir), "n_workers": 7, "profile": True}
    if a.extrinsic_from_production:
        kw["extrinsic_samples"] = str(prod / "extrinsic_samples.feather")
    accepted = set(inspect.signature(mp_inference.run).parameters)
    dropped = {k: kw.pop(k) for k in list(kw) if k not in accepted}
    info = {"event": a.event, "production": str(prod), "dotpe": str(a.dotpe),
            **git_commit(a.dotpe), "kwargs": kw, "dropped_kwargs": dropped,
            "started_at": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    print(json.dumps(info, indent=1), flush=True)
    t0 = time.perf_counter()
    out_dir = Path(mp_inference.run(**kw))
    info["wall_seconds"] = time.perf_counter() - t0
    info["finished_at"] = datetime.now().isoformat(timespec="seconds")
    info["rundir_returned"] = str(out_dir)
    (out_dir / "rerun_info.json").write_text(json.dumps(info, indent=1))
    print("wall_seconds", info["wall_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
