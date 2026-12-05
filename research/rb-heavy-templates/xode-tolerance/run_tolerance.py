#!/usr/bin/env python
"""IMRPhenomXODE waveform error (`design.md`) and cost per bank call (`../xode-cost/design.md`)
against the integration tolerance, for 100 random templates of one bank.

Writes `<out>/<bank>.json`. The bank is only read.
"""

from __future__ import annotations

import argparse
import json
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
INPLANE = ("s1x_n", "s1y_n", "s2x_n", "s2y_n")
FIXED = {"l1": 0.0, "l2": 0.0, "d_luminosity": 1.0, "phi_ref": 0.0, "f_ref": 50.0}
TOLS_ERROR = (1e-3, 1e-4, 1e-5)
TOLS_COST = (1e-3, 1e-4, 1e-5, 1e-6)
TOL_CONV = 1e-6
STARTS = (15.0, 20.0)
F_MAX = 1600.0
DURATION = 120.0
BAND = (20.0, 1600.0)


# ── Waveforms ──


def xode_call(f: np.ndarray, par: dict, modes: list, tol: float) -> np.ndarray:
    """Plus and cross polarizations summed over modes, shape (2, len(f)), from a fresh
    XODE call at tolerance `tol` (cogwheel's interface, no waveform cache)."""
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    by_mode = xode.compute_hplus_hcross_by_mode_xode(f, dict(par), harmonic_modes=modes)
    return np.sum(np.array(list(by_mode.values())), axis=0)


def epsilon(h: np.ndarray, h_conv: np.ndarray, w: np.ndarray) -> float:
    """Noise-weighted relative difference (design.md, "Waveform error")."""
    num = np.sum(np.abs(h - h_conv) ** 2 * w)
    den = np.sum(np.abs(h_conv) ** 2 * w)
    return float(np.sqrt(num / den))


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(BANK_PATHS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    folder = BANKS / BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    fbin = np.array(cfg["fbin"])
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(bank), a.n, replace=False))

    ed = EventData.gaussian_noise("", detector_names="H", duration=DURATION,
                                  asd_funcs=["asd_H_O3"], tgps=0.0, fmax=F_MAX)  # fmt: skip
    f_all = ed.frequencies
    band = (f_all >= BAND[0]) & (f_all <= BAND[1])
    w = (ed.wht_filter[0] ** 2)[band]
    grids = {fs: f_all[f_all >= fs] for fs in STARTS}
    in_band = {fs: (grids[fs] >= BAND[0]) & (grids[fs] <= BAND[1]) for fs in STARTS}

    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    result = {"bank": a.bank, "folder": str(folder), "host": socket.gethostname(),
              "commit": commit, "xode_config": {k: v for k, v in xode.CONFIG.items()
                                                if k not in ("atol", "rtol")},
              "templates": []}  # fmt: skip
    t_start = time.time()
    for n, i in enumerate(idx):
        drawn = {k: float(bank.iloc[i][k]) for k in INTR}
        entry = {"index": int(i), "params": drawn}
        for label, intr in (("aligned", drawn | dict.fromkeys(INPLANE, 0.0)),
                            ("drawn", drawn)):
            par = intr | FIXED
            # error against the converged waveform
            conv = xode_call(grids[15.0], par, modes, TOL_CONV)[:, in_band[15.0]]
            err = {}
            for fs in STARTS:
                for tol in TOLS_ERROR + ((TOL_CONV,) if fs == 20.0 else ()):
                    h = xode_call(grids[fs], par, modes, tol)[:, in_band[fs]]
                    err[f"{tol:g}|{fs:g}"] = epsilon(h, conv, w)
            # cost on the bank bins
            xode_call(fbin, par, modes, 1e-3)  # untimed warm-up
            cost, nan = {}, {}
            for tol in TOLS_COST:
                t0 = time.perf_counter()
                h = xode_call(fbin, par, modes, tol)
                cost[f"{tol:g}"] = time.perf_counter() - t0
                nan[f"{tol:g}"] = bool(np.isnan(h).any())
            entry[label] = {"epsilon": err, "seconds": cost, "nan_on_bins": nan,
                            "conv_nan": bool(np.isnan(conv).any())}
        result["templates"].append(entry)
        if n % 10 == 0:
            e = entry["drawn"]["epsilon"]
            print(f"[{time.time() - t_start:7.0f} s] {n:3d}/{len(idx)} index {i}: "
                  f"eps(1e-3,15) {e['0.001|15']:.2e} eps(1e-3,20) {e['0.001|20']:.2e} "
                  f"eps(1e-6,20) {e['1e-06|20']:.2e}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.bank}.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
