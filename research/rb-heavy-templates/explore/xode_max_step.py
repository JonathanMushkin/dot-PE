#!/usr/bin/env python
"""Exploration: does IMRPhenomXODE's tolerance dependence come from the few solver steps
through which it fits the precession angles?

XODE fits cubic splines to the Euler angles through the accepted steps of `solve_ivp` only
(`precLib.py`, `wrap_ODE_fast_Euler_only`, `interp.splrep`). At a loose tolerance the solver
takes few steps. This script caps the step at 1/K of each integration interval, by
replacing `precLib.integ` in this process only (cogwheel's files are not changed), and
compares waveforms at several tolerances, with and without the cap, against a reference
waveform: tolerance 1e-7 with K = 1600 (and 1e-7 with K = 800 against it).

Templates: draw `default_rng(0)` of `../xode-tolerance/` (100 per bank), positions 50 to 99,
outside the likelihood result set (positions 0 to 49). One JSON line per template.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))
import run_tolerance as rt  # noqa: E402

ARMS = (  # (tolerance, K); K = None is XODE as released
    (1e-3, None), (1e-5, None), (1e-6, None),
    (1e-3, 25), (1e-3, 50), (1e-3, 100), (1e-3, 200), (1e-3, 400),
    (1e-5, 100), (1e-5, 200),
)  # fmt: skip
REFERENCE = (1e-7, 1600)
CHECK = (1e-7, 800)  # a second reference, to show the reference has converged
TIMED = ((1e-3, None), (1e-3, 50), (1e-3, 100), (1e-3, 200), (1e-3, 400),
         (1e-5, None))  # fmt: skip
rt.CALL_LIMIT_S = 120


# ── Step cap ──

_STATE = {"K": None, "n_steps": []}


def _solve_ivp_capped(fun, t_span, y0, **kwargs):
    """`scipy.integrate.solve_ivp` with max_step = |t1 - t0| / K when K is an int; with K
    a string "dN", the solver takes its own steps and the solution is resampled from its
    dense output at N points evenly spaced between the first and last accepted step.
    Records the number of accepted steps."""
    K = _STATE["K"]
    if isinstance(K, int):
        kwargs["max_step"] = abs(t_span[1] - t_span[0]) / K
    dense = isinstance(K, str)
    if dense:
        kwargs["dense_output"] = True
    sol = scipy.integrate.solve_ivp(fun, t_span, y0, **kwargs)
    _STATE["n_steps"].append(len(sol.t))
    if dense and sol.sol is not None and len(sol.t) > 1:
        t = np.linspace(sol.t[0], sol.t[-1], int(K[1:]))
        sol.t, sol.y = t, sol.sol(t)
    return sol


_integ = types.ModuleType("integ_capped")
_integ.__dict__.update(vars(scipy.integrate))
_integ.solve_ivp = _solve_ivp_capped
precLib.integ = _integ


def call(f, par, modes, tol, K):
    _STATE["K"] = K
    _STATE["n_steps"] = []
    h, err = rt.safe_call(f, par, modes, tol)
    return h, err, list(_STATE["n_steps"])


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(rt.BANK_PATHS))
    ap.add_argument("--first", type=int, default=50)
    ap.add_argument("--last", type=int, default=100, help="exclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default=None,
                    help="tol:K,... (K = None for XODE as released); default ARMS")
    ap.add_argument("--reference", default=None, help="tol:K; default REFERENCE")
    ap.add_argument("--check", default=None, help="tol:K; default CHECK")
    ap.add_argument("--timed", default=None, help="tol:K,...; default TIMED")
    a = ap.parse_args()

    def parse(text: str) -> tuple:
        tol, k = text.split(":")
        return float(tol), None if k == "None" else k if k.startswith("d") else int(k)

    arms = ARMS if a.arms is None else tuple(map(parse, a.arms.split(",")))
    reference = REFERENCE if a.reference is None else parse(a.reference)
    check = CHECK if a.check is None else parse(a.check)
    timed = TIMED if a.timed is None else tuple(map(parse, a.timed.split(",")))
    folder = rt.BANKS / rt.BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    fbin = np.array(cfg["fbin"])
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(bank), rt.N_PER_BANK, replace=False))[a.first : a.last]

    ed = EventData.gaussian_noise("", detector_names="H", duration=rt.DURATION,
                                  asd_funcs=["asd_H_O3"], tgps=0.0, fmax=rt.F_MAX)  # fmt: skip
    f_all = ed.frequencies
    grid = f_all[f_all >= 15.0]
    in_band = (grid >= rt.BAND[0]) & (grid <= rt.BAND[1])
    w = (ed.wht_filter[0] ** 2)[(f_all >= rt.BAND[0]) & (f_all <= rt.BAND[1])]

    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.bank}_{a.first}-{a.last}.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps({"header": {"bank": a.bank, "host": socket.gethostname(),
                                        "commit": commit, "first": a.first,
                                        "last": a.last, "arms": arms,
                                        "reference": reference, "check": check,
                                        "timed": timed}}) + "\n")  # fmt: skip
    t_start = time.time()
    for n, i in enumerate(idx):
        par = {k: float(bank.iloc[i][k]) for k in rt.INTR} | rt.FIXED
        e = {"index": int(i), "position": a.first + n, "params": par, "epsilon": {},
             "failed": {}, "n_steps": {}, "seconds_bins": {}}  # fmt: skip
        ref, err, steps = call(grid, par, modes, *reference)
        e["n_steps"]["ref"] = steps
        if ref is None:
            e["failed"]["ref"] = err
        else:
            ref = ref[:, in_band]
            for tol, K in arms + (check,):
                key = f"{tol:g}|{K}"
                h, err, steps = call(grid, par, modes, tol, K)
                e["n_steps"][key] = steps
                if h is None:
                    e["failed"][key] = err
                else:
                    e["epsilon"][key] = rt.epsilon(h[:, in_band], ref, w)
        call(fbin, par, modes, 1e-3, None)  # untimed first call
        for tol, K in timed:
            t1 = time.perf_counter()
            h, err, _ = call(fbin, par, modes, tol, K)
            e["seconds_bins"][f"{tol:g}|{K}"] = time.perf_counter() - t1
            if h is None:
                e["failed"][f"{tol:g}|{K}|bins"] = err
        with path.open("a") as fh:
            fh.write(json.dumps(e) + "\n")
        eps = e["epsilon"]
        print(f"[{time.time() - t_start:6.0f} s] {n + 1:2d}/{len(idx)} index {i}: "
              + " ".join(f"{k} {v:.1e}" for k, v in eps.items())
              + f" failed {list(e['failed'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
