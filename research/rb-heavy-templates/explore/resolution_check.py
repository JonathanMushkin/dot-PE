"""Exploration: is the 1e-6 waveform really independent of the start frequency for the pilot
templates, and is the pilot's ~0.01 s per bins call real? Fresh process per comparison
order; drawn_13 of GW231102 as the template known to differ."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))
import run_tolerance as rt
cfg = json.loads((rt.BANKS / "bank_57/bank_config.json").read_text())
modes = [tuple(m) for m in cfg["harmonic_modes"]]
fbin = np.array(cfg["fbin"])
bank = pd.read_feather(rt.BANKS / "bank_57/intrinsic_sample_bank.feather")
rows = json.loads(Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/rb-reference-time/e1_solution/rows_GW231102_052214.json").read_text())
s = pd.read_feather(Path(rows["rundir"]) / "samples.feather")
r13 = s.loc[rows["rows"]["drawn_13"]["idx"]]
f = np.arange(15.0, 1600.0 + 1e-9, 1 / 120)
sel20 = f >= 20.0
for name, par in (("bank_57 31060", {k: float(bank.iloc[31060][k]) for k in rt.INTR}),
                  ("drawn_13", {k: float(r13[k]) for k in rt.INTR})):
    par = par | rt.FIXED
    print(name, {k: round(par[k], 3) for k in rt.INTR}, flush=True)
    for tol in (1e-3, 1e-5, 1e-6):
        a = rt.xode_call(f, par, modes, tol)[:, sel20]
        b = rt.xode_call(f[sel20], par, modes, tol)
        print(f"  tol {tol:g}: max |a-b|/max|a| = {np.abs(a-b).max()/np.abs(a).max():.3e}", flush=True)
    for tol in (1e-3, 1e-6):
        t0 = time.perf_counter(); rt.xode_call(fbin, par, modes, tol); t1 = time.perf_counter()
        print(f"  bins call tol {tol:g}: {t1-t0:.3f} s", flush=True)
