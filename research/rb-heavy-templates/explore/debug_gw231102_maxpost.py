"""Exploration: GW231102_052214 run_0, the max-ln-posterior row. Before the fix every route
gives lnL ≈ 30; with dot-PE's XODE settings every route gives −38. Which waveform is right?
Compare, for that row's parameters on the event's frequency grid from 15 Hz: released XODE at
1e-3, dot-PE's settings, and step-capped references (1/1600 of each interval) at 1e-6 and
1e-7, with each solve's success and dot-PE's repeats."""

import json
import signal
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.integrate

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/rb-reference-time/coherent"))
from cogwheel.utils import read_json  # noqa: E402
from cogwheel.waveform_models import xode  # noqa: E402
from cogwheel.waveform_models.IMRPhenomXODE import precLib  # noqa: E402
from run_rows import WF_PARAMS  # noqa: E402

from dot_pe import xode_settings as xs  # noqa: E402

RD = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/artifacts/pe/"
          "dotpe/GW231102_052214/run_0")
ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
            "rb-reference-time/e1_solution/rows_GW231102_052214.json")
lk = read_json(RD / "Posterior.json").likelihood
s = pd.read_feather(RD / "samples.feather")
rows = json.loads(ROWS.read_text())["rows"]
f = lk.event_data.frequencies
f15 = f[f >= 15.0]
band = (f15 >= 20.0)
w = (lk.event_data.wht_filter[0] ** 2)[f >= 20.0]
SUCCESS = []


def capped(n):
    def solve(fun, t_span, y0, **kw):
        kw["max_step"] = abs(t_span[1] - t_span[0]) / n
        sol = scipy.integrate.solve_ivp(fun, t_span, y0, **kw)
        SUCCESS.append(bool(sol.success))
        return sol
    m = types.ModuleType("c")
    m.__dict__.update(vars(scipy.integrate))
    m.solve_ivp = solve
    return m


class Timeout(Exception):
    pass


def _alarm(sig, frame):
    raise Timeout


signal.signal(signal.SIGALRM, _alarm)


def wave(par, tol):
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    signal.alarm(120)
    try:
        hm = xode.compute_hplus_hcross_by_mode_xode(f15, dict(par))
    except Timeout:
        print(f"    timeout at {tol:g}", flush=True)
        return None
    finally:
        signal.alarm(0)
    return np.sum([np.asarray(v, complex) for v in hm.values()], axis=0)[:, band]


def rel(a, b):
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2 * w) / np.sum(np.abs(b) ** 2 * w)))


for name in ("max_ln_posterior", "drawn_13", "drawn_6"):
    row = s.loc[rows[name]["idx"]]
    par = {p: float(row[p]) for p in WF_PARAMS} | {"d_luminosity": 1.0}
    print(name, {k: round(v, 3) for k, v in par.items()}, flush=True)
    out = {}
    xs.set_xode_resample_points(None)
    for tol in (1e-3, 1e-4, 1e-5, 1e-6):
        out[f"released_{tol:g}"] = wave(par, tol)
    xs.install()
    c0 = xs.get_fallback_count()
    out["dotpe"] = wave(par, xs.XODE_TOLERANCE)
    print("  dot-PE repeats:", xs.get_fallback_count() - c0)
    for tol in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        precLib.integ = capped(1600)
        SUCCESS.clear()
        out[f"cap1600_{tol:g}"] = wave(par, tol)
        print(f"  cap1600 {tol:g}: solves ok {SUCCESS[:8]} n {len(SUCCESS)}", flush=True)
    precLib.integ = capped(3200)
    SUCCESS.clear()
    out["cap3200_1e-7"] = wave(par, 1e-7)
    print(f"  cap3200 1e-7: solves ok {SUCCESS[:8]} n {len(SUCCESS)}", flush=True)
    xs.install()
    keys = [k for k in out if out[k] is not None and np.all(np.isfinite(out[k]))]
    ref = "cap1600_1e-05" if "cap1600_1e-05" in keys else keys[-1]
    for k in keys:
        print(f"  {k:16s} vs {ref}: {rel(out[k], out[ref]):.2e}", flush=True)
    for k in []:
        print(f"  {k:16s} norm {np.sqrt(np.sum(np.abs(out[k])**2*w)):.3e} "
              + " ".join(f"vs {j}: {rel(out[k], out[j]):.2e}" for j in keys if j != k))
