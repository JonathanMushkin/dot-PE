#!/usr/bin/env python
"""Exploration: the fix as committed (`dot_pe.xode_settings`) on the templates of the
step-cap explorations (draw `default_rng(0)`, positions 50 to 99, outside the likelihood
set). Per template: ε of dot-PE's waveform and of released XODE (1e-3) against the
reference (tolerance 1e-7, step cap 1/1600; if any ODE solve of the reference fails,
tolerance 1e-6, flagged); time per bins call with dot-PE's settings; solves repeated at a
looser tolerance (dot-PE's fallback).
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.integrate
from cogwheel.data import EventData
from cogwheel.waveform_models.IMRPhenomXODE import precLib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))

import run_tolerance as rt  # noqa: E402

import dot_pe  # noqa: E402
from dot_pe import xode_settings as xs  # noqa: E402

assert Path(dot_pe.__file__).resolve().is_relative_to(ROOT), dot_pe.__file__
rt.CALL_LIMIT_S = 300
REF_K = 1600
SUCCESS: list[bool] = []


def _solve_ref(fun, t_span, y0, **kwargs):
    kwargs["max_step"] = abs(t_span[1] - t_span[0]) / REF_K
    sol = scipy.integrate.solve_ivp(fun, t_span, y0, **kwargs)
    SUCCESS.append(bool(sol.success))
    return sol


_INTEG_REF = types.ModuleType("integ_ref")
_INTEG_REF.__dict__.update(vars(scipy.integrate))
_INTEG_REF.solve_ivp = _solve_ref


def reference(f, par, modes):
    """Reference waveform and its tolerance; None if no tolerance gives a clean solve."""
    for tol in (1e-7, 1e-6):
        precLib.integ = _INTEG_REF
        SUCCESS.clear()
        try:
            h, err = rt.safe_call(f, par, modes, tol)
        finally:
            xs.install()
        if h is not None and all(SUCCESS):
            return h, tol, None
    return None, None, err or "ODE solver failed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(rt.BANK_PATHS))
    ap.add_argument("--first", type=int, default=50)
    ap.add_argument("--last", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    folder = rt.BANKS / rt.BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    fbin = np.array(cfg["fbin"])
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    idx = np.sort(np.random.default_rng(0).choice(len(bank), rt.N_PER_BANK,
                                                  replace=False))[a.first : a.last]  # fmt: skip
    ed = EventData.gaussian_noise("", detector_names="H", duration=rt.DURATION,
                                  asd_funcs=["asd_H_O3"], tgps=0.0, fmax=rt.F_MAX)  # fmt: skip
    f_all = ed.frequencies
    grid = f_all[f_all >= 15.0]
    in_band = (grid >= rt.BAND[0]) & (grid <= rt.BAND[1])
    w = (ed.wht_filter[0] ** 2)[(f_all >= rt.BAND[0]) & (f_all <= rt.BAND[1])]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.bank}_{a.first}-{a.last}.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps({"header": {"bank": a.bank, "host": socket.gethostname(),
                                        "commit": commit,
                                        "xode_settings": xs.get_xode_settings(),
                                        "max_evals": xs.XODE_MAX_EVALS}}) + "\n")  # fmt: skip
    t_start = time.time()
    for n, i in enumerate(idx):
        par = {k: float(bank.iloc[i][k]) for k in rt.INTR} | rt.FIXED
        e = {"index": int(i), "params": par, "epsilon": {}, "failed": {}, "seconds": {},
             "fallbacks": {}}  # fmt: skip
        ref, e["ref_tol"], err = reference(grid, par, modes)
        if ref is None:
            e["failed"]["ref"] = err
        tol0 = xs.XODE_TOLERANCE
        for name, setup in (("dotpe", xs.install),
                            ("released_1e-3",
                             lambda: xs.set_xode_resample_points(None))):  # fmt: skip
            setup()
            tol = tol0 if name == "dotpe" else 1e-3
            c0 = xs.get_fallback_count()
            if ref is not None:
                h, err = rt.safe_call(grid, par, modes, tol)
                if h is None:
                    e["failed"][name] = err
                else:
                    e["epsilon"][name] = rt.epsilon(h[:, in_band], ref[:, in_band], w)
            rt.safe_call(fbin, par, modes, tol)  # untimed first call
            t1 = time.perf_counter()
            h, err = rt.safe_call(fbin, par, modes, tol)
            e["seconds"][name] = time.perf_counter() - t1
            if h is None:
                e["failed"][f"{name}|bins"] = err
            e["fallbacks"][name] = xs.get_fallback_count() - c0
            xs.install()
        with path.open("a") as fh:
            fh.write(json.dumps(e) + "\n")
        print(f"[{time.time() - t_start:6.0f} s] {n + 1:2d}/{len(idx)} index {i}: "
              f"ref {e['ref_tol']} eps {e['epsilon']} s {e['seconds']} "
              f"fallbacks {e['fallbacks']} failed {list(e['failed'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
