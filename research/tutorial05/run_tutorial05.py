"""Tutorial 5's inference (notebooks/05_run_inference_mp) on the CPU or the GPU.

Same event, bank and settings as the tutorial's ``mp_inference.run`` cell (Step 3). The
event and bank are read in place from ``notebooks/05_run_inference_mp/artifacts_mp``;
outputs go to ``--out``. The GPU run receives the event as a cogwheel ``EventData``
object, as ``notebooks/run_inference.ipynb`` passes it, to cover that input type.

Usage: python research/tutorial05/run_tutorial05.py --mode mp|gpu --out DIR
       [--stop-after-setup] [--extrinsic-samples FEATHER]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# As in the tutorial: one BLAS thread per process (set before numpy is imported, in
# main)
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO / "notebooks" / "05_run_inference_mp" / "artifacts_mp"
EVENT = ARTIFACTS / "tutorial_mp_event.npz"
BANK = ARTIFACTS / "bank"

# Tutorial 5, Step 3 (the MP cell)
SETTINGS = dict(
    n_ext=1024,
    n_phi=50,
    n_t=128,
    blocksize=512,
    single_detector_blocksize=512,
    seed=42,
    mchirp_guess=20.0,
    max_incoherent_lnlike_drop=20,
    max_bestfit_lnlike_diff=20,
    draw_subset=True,
    n_ext_workers=1,
)
N_WORKERS = 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=["mp", "gpu"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stop-after-setup", action="store_true")
    ap.add_argument(
        "--extrinsic-samples",
        default=None,
        help="extrinsic_samples.feather of another run, to reuse instead of drawing",
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.extrinsic_samples is not None:
        SETTINGS["extrinsic_samples"] = a.extrinsic_samples

    t0 = time.time()
    if a.mode == "mp":
        from dot_pe import mp_inference

        rundir = mp_inference.run(
            event=EVENT,
            bank_folder=BANK,
            n_workers=N_WORKERS,
            event_dir=str(a.out),
            **SETTINGS,
        )
    else:
        from cogwheel.data import EventData
        from dot_pe_gpu.run import run

        rundir = run(
            event=EventData.from_npz(filename=EVENT),
            bank_folder=BANK,
            event_dir=str(a.out),
            stop_after_setup=a.stop_after_setup,
            **SETTINGS,
        )
    wall = time.time() - t0

    rundir = Path(rundir)
    print(f"rundir: {rundir}")
    print(f"wall time: {wall:.1f} s")
    summary = rundir / "summary_results.json"
    if summary.exists():
        s = json.load(open(summary))
        for k in ("ln_evidence", "n_effective", "n_effective_i", "n_effective_e"):
            print(f"{k}: {s.get(k)}")
    json.dump({"wall_seconds": wall}, open(rundir / "tutorial05_wall.json", "w"))


if __name__ == "__main__":
    main()
