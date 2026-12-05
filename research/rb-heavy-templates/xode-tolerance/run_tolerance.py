#!/usr/bin/env python
"""IMRPhenomXODE waveform error (`design.md`) and cost per bank call (`../xode-cost/design.md`)
against the integration tolerance, for random templates of one bank.

The 100 templates of a bank are drawn with `default_rng(0)`; `--first`/`--last` select a
chunk of them. One JSON line per template is appended to `<out>/<bank>_<first>-<last>.jsonl`
as soon as it is done. A failed XODE call is recorded with its error, not dropped.
The bank is only read.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from cogwheel.data import EventData
from cogwheel.waveform_models import xode

BANKS = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/"
             "artifacts/banks/tiled")
BANK_PATHS = {
    "bank_47": "bank_47", "bank_52": "bank_52", "bank_55": "bank_55",
    "bank_56": "bank_56", "bank_57": "bank_57", "bank_58": "bank_58",
    "low_q_bank_57": "low_q_banks/low_q_bank_57",
    "very_low_q_bank_57": "very_low_q_banks/very_low_q_bank_57",
}  # fmt: skip
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
FIXED = {"l1": 0.0, "l2": 0.0, "d_luminosity": 1.0, "phi_ref": 0.0, "f_ref": 50.0}
N_PER_BANK = 100
TOLS_ERROR = (1e-3, 1e-4, 1e-5)
TOLS_COST = (1e-3, 1e-4, 1e-5, 1e-6)
TOL_CONV = 1e-6
STARTS = (15.0, 20.0)
F_MAX = 1600.0
DURATION = 120.0
BAND = (20.0, 1600.0)
CALL_LIMIT_S = 300  # a call past this is recorded as a failure ("timeout")


# ── Waveforms ──


def xode_call(f: np.ndarray, par: dict, modes: list, tol: float) -> np.ndarray:
    """Plus and cross polarizations summed over modes, shape (2, len(f)), from a fresh
    XODE call at tolerance `tol` (cogwheel's interface, no waveform cache). XODE returns
    single precision; the result is cast to double so that squared differences of order
    1e-50 do not underflow."""
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    by_mode = xode.compute_hplus_hcross_by_mode_xode(f, dict(par), harmonic_modes=modes)
    modes_pf = np.array([np.asarray(v, dtype=np.complex128) for v in by_mode.values()])
    return np.sum(modes_pf, axis=0)


class CallTimeout(Exception):
    """An XODE call exceeded `CALL_LIMIT_S`."""


def _on_alarm(signum, frame):
    raise CallTimeout(f"call exceeded {CALL_LIMIT_S} s")


def safe_call(f: np.ndarray, par: dict, modes: list, tol: float):
    """`xode_call`, returning (waveform, None) or (None, error text). XODE retries with a
    smaller tolerance while its output is not finite (`waveLib.py`, `while not
    all_finite`), which can run without end; calls are cut at `CALL_LIMIT_S`."""
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(CALL_LIMIT_S)
    try:
        h = xode_call(f, par, modes, tol)
    except Exception as exc:  # noqa: BLE001 - every failure is recorded
        return None, repr(exc)
    finally:
        signal.alarm(0)
    if not np.all(np.isfinite(h)):
        return None, "non-finite values"
    return h, None


def epsilon(h: np.ndarray, h_conv: np.ndarray, w: np.ndarray) -> float:
    """Noise-weighted relative difference (design.md, "Waveform error")."""
    num = np.sum(np.abs(h - h_conv) ** 2 * w)
    den = np.sum(np.abs(h_conv) ** 2 * w)
    return float(np.sqrt(num / den))


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(BANK_PATHS))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=N_PER_BANK, help="exclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0,
                    help="template draw; 0 for the experiment, other values for the pilot")
    a = ap.parse_args()
    folder = BANKS / BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    fbin = np.array(cfg["fbin"])
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(len(bank), N_PER_BANK, replace=False))[a.first : a.last]
    order_rng = np.random.default_rng(1)  # order of the timed tolerances per template

    ed = EventData.gaussian_noise("", detector_names="H", duration=DURATION,
                                  asd_funcs=["asd_H_O3"], tgps=0.0, fmax=F_MAX)  # fmt: skip
    f_all = ed.frequencies
    band = (f_all >= BAND[0]) & (f_all <= BAND[1])
    w = (ed.wht_filter[0] ** 2)[band]
    grids = {fs: f_all[f_all >= fs] for fs in STARTS}
    in_band = {fs: (grids[fs] >= BAND[0]) & (grids[fs] <= BAND[1]) for fs in STARTS}

    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    header = {"bank": a.bank, "folder": str(folder), "host": socket.gethostname(),
              "commit": commit, "seed": a.seed, "first": a.first, "last": a.last,
              "xode_config": {k: v for k, v in xode.CONFIG.items()
                              if k not in ("atol", "rtol")}}  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.bank}_{a.first}-{a.last}.jsonl"
    with path.open("a") as fh:  # a resubmitted chunk keeps the templates already written
        fh.write(json.dumps({"header": header}) + "\n")
    t_start = time.time()
    for n, i in enumerate(idx):
        par = {k: float(bank.iloc[i][k]) for k in INTR} | FIXED
        entry = {"index": int(i), "params": par, "epsilon": {}, "failed": {},
                 "seconds": {}, "cost_order": []}  # fmt: skip
        t0 = time.time()
        # error against the converged waveform
        conv, err = safe_call(grids[15.0], par, modes, TOL_CONV)
        if conv is None:
            entry["failed"][f"{TOL_CONV:g}|15"] = err
        else:
            conv = conv[:, in_band[15.0]]
            for fs in STARTS:
                for tol in TOLS_ERROR + ((TOL_CONV,) if fs == 20.0 else ()):
                    h, err = safe_call(grids[fs], par, modes, tol)
                    key = f"{tol:g}|{fs:g}"
                    if h is None:
                        entry["failed"][key] = err
                    else:
                        entry["epsilon"][key] = epsilon(h[:, in_band[fs]], conv, w)
        entry["seconds_error_part"] = time.time() - t0
        # cost on the bank bins: one untimed call, then the tolerances in random order
        safe_call(fbin, par, modes, 1e-3)
        for tol in order_rng.permutation(TOLS_COST):
            t1 = time.perf_counter()
            h, err = safe_call(fbin, par, modes, float(tol))
            entry["seconds"][f"{tol:g}"] = time.perf_counter() - t1
            entry["cost_order"].append(f"{tol:g}")
            if h is None:
                entry["failed"][f"{tol:g}|bins"] = err
        with path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        e = entry["epsilon"]
        print(f"[{time.time() - t_start:7.0f} s] {n + 1:3d}/{len(idx)} index {i}: "
              f"eps(1e-3,15) {e.get('0.001|15', np.nan):.2e} "
              f"eps(1e-3,20) {e.get('0.001|20', np.nan):.2e} "
              f"eps(1e-6,20) {e.get('1e-06|20', np.nan):.2e} "
              f"failed {len(entry['failed'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
