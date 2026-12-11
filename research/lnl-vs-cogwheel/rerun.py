#!/usr/bin/env python
"""Solution experiment: rerun dot-PE runs on the GPU with another dot-PE checkout.

For each (event, run), `dot_pe_gpu.run.run` with the keyword arguments of the run's
`run_kwargs.json` (o4a-pe-paper), with only `rundir` and `event_dir` changed to
`<root>/<event>/fix_<run>` and `<root>/<event>` (`steps/design_solution.md`). A run whose
rundir already holds `samples.feather` is skipped, so a requeued job resumes. With
`--stop-after-setup`, stage 1 only (the CPU check before a GPU job).
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

O4A = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper")
RUNS = (("GW230627_015337", "run_2"), ("GW230529_181500", "run_2"),
        ("GW230518_125908", "run_3"))  # fmt: skip


def kwargs_for(run_fn, event: str, run: str, root: Path) -> dict:
    """The run's `run_kwargs.json`, restricted to the parameters of `run_fn`, with the new
    rundir and event_dir."""
    kw = json.loads((O4A / "artifacts/pe/dotpe" / event / run / "run_kwargs.json").read_text())
    params = inspect.signature(run_fn).parameters
    out = {k: (None if v == "None" else v) for k, v in kw.items() if k in params}
    out["event_dir"] = str(root / event)
    out["rundir"] = str(root / event / f"fix_{run}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, required=True, help="dot-PE checkout to run")
    ap.add_argument("--root", type=Path, required=True, help="output root for the reruns")
    ap.add_argument("--only", nargs="*", default=None, help="events to run (default: all)")
    ap.add_argument("--stop-after-setup", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.dotpe))
    import dot_pe
    from dot_pe_gpu import run as gpu_run

    assert Path(dot_pe.__file__).resolve().is_relative_to(a.dotpe.resolve()), dot_pe.__file__
    print("dot_pe from", dot_pe.__file__, flush=True)
    for event, run in RUNS:
        if a.only and event not in a.only:
            continue
        kw = kwargs_for(gpu_run.run, event, run, a.root)
        rd = Path(kw["rundir"])
        if (rd / "samples.feather").exists() and not a.stop_after_setup:
            print("skip (done)", rd, flush=True)
            continue
        Path(kw["event_dir"]).mkdir(parents=True, exist_ok=True)
        print(event, run, "->", rd, {k: v for k, v in kw.items() if k != "bank_folder"},
              flush=True)  # fmt: skip
        t0 = time.time()
        gpu_run.run(**kw, stop_after_setup=a.stop_after_setup)
        print(event, run, f"done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
