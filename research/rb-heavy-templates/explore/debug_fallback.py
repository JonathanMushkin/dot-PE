"""Exploration: XODE stalls at tolerance 1e-6 for some heavy low-mass-ratio templates
(explore/dense, low_q_bank_57 index 567728 and very_low_q_bank_57 index 569987, bank
bins). Why does the solver fail, and does retrying a failed solve at a looser tolerance
(x10 per try, at most 1e-3) give a finite waveform quickly?"""

import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import scipy.integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))

import run_tolerance as rt  # noqa: E402
from cogwheel.waveform_models.IMRPhenomXODE import precLib  # noqa: E402

from dot_pe import xode_settings as xs  # noqa: E402

LOG = []


def solve_logged(fun, t_span, y0, **kw):
    n = [0]

    def counted(t, y):
        n[0] += 1
        if n[0] % 100000 == 0:
            print("      evals", n[0], "t", t, flush=True)
        return fun(t, y)

    sol = scipy.integrate.solve_ivp(counted, t_span, y0, **kw)
    LOG.append((kw.get("rtol"), bool(sol.success), sol.message[:60], len(sol.t),
                float(t_span[0]), float(t_span[1]), float(sol.t[-1])))
    return sol


MAX_EVALS = 20000


class TooManyEvals(Exception):
    pass


def solve_fallback(fun, t_span, y0, **kw):
    """Resampled solve; on failure or more than MAX_EVALS right-hand-side evaluations,
    retry at 10 times looser tolerance up to 1e-3."""
    while True:
        count = [0]

        def limited(t, y):
            count[0] += 1
            if count[0] > MAX_EVALS:
                raise TooManyEvals
            return fun(t, y)

        try:
            sol = solve_logged(limited, t_span, y0, **(kw | {"dense_output": True}))
            ok = sol.success
        except TooManyEvals:
            LOG.append((kw.get("rtol"), False, "too many evaluations", None,
                        float(t_span[0]), float(t_span[1]), None))
            ok = False
        if ok or kw["rtol"] >= 1e-3:
            break
        kw = kw | {"rtol": min(kw["rtol"] * 10, 1e-3), "atol": min(kw["atol"] * 10, 1e-3)}
    if not ok:
        return scipy.integrate.solve_ivp(fun, t_span, y0, **kw)
    if sol.success:
        t = np.linspace(sol.t[0], sol.t[-1], 800)
        sol.t, sol.y = t, sol.sol(t)
    return sol


def alarm(s, f):
    raise TimeoutError


signal.signal(signal.SIGALRM, alarm)
cases = [("low_q_bank_57", 567728), ("very_low_q_bank_57", 569987)]
for bank, idx in cases:
    folder = rt.BANKS / rt.BANK_PATHS[bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    import pandas as pd

    b = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    par = {k: float(b.iloc[idx][k]) for k in rt.INTR} | rt.FIXED
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    fbin = np.array(cfg["fbin"])
    for name, fn in (("logged (no resample)", solve_logged), ("fallback", solve_fallback)):
        precLib.integ = type(scipy.integrate)("x")
        precLib.integ.__dict__.update(vars(scipy.integrate))
        precLib.integ.solve_ivp = fn
        LOG.clear()
        signal.alarm(30)
        t0 = time.time()
        try:
            h = rt.xode_call(fbin, par, modes, 1e-6)
            res = f"finite {np.all(np.isfinite(h))} norm {np.linalg.norm(h):.3e}"
        except TimeoutError:
            res = "timeout 30 s"
        finally:
            signal.alarm(0)
        print(bank, idx, name, res, f"{time.time() - t0:.2f} s", flush=True)
        for row in LOG[:12]:
            print("   ", row)
        print("    solves:", len(LOG), flush=True)
    xs.install()
    h3 = rt.xode_call(fbin, par, modes, 1e-3)
    print(bank, idx, "released-like 1e-3 resampled norm", f"{np.linalg.norm(h3):.3e}")
