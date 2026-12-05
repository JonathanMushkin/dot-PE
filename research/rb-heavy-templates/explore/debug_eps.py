"""Exploration: why does run_tolerance.py give eps(1e-6, 20) exactly 0 in the pilot?"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))
import run_tolerance as rt
from cogwheel.data import EventData
cfg = json.loads((rt.BANKS / "bank_57/bank_config.json").read_text())
modes = [tuple(m) for m in cfg["harmonic_modes"]]
bank = pd.read_feather(rt.BANKS / "bank_57/intrinsic_sample_bank.feather")
par = {k: float(bank.iloc[31060][k]) for k in rt.INTR} | rt.FIXED
ed = EventData.gaussian_noise("", detector_names="H", duration=rt.DURATION, asd_funcs=["asd_H_O3"], tgps=0.0, fmax=rt.F_MAX)
f_all = ed.frequencies
grids = {fs: f_all[f_all >= fs] for fs in rt.STARTS}
print("grid starts", {fs: repr(g[0]) for fs, g in grids.items()}, "len", {fs: len(g) for fs, g in grids.items()})
band = (f_all >= 20) & (f_all <= 1600)
print("band first", repr(f_all[band][0]), "n band", band.sum(), "w>0", np.count_nonzero(ed.wht_filter[0][band]))
conv = rt.xode_call(grids[15.0], par, modes, 1e-6)
h20 = rt.xode_call(grids[20.0], par, modes, 1e-6)
in15 = (grids[15.0] >= 20) & (grids[15.0] <= 1600); in20 = (grids[20.0] >= 20) & (grids[20.0] <= 1600)
a, b = conv[:, in15], h20[:, in20]
print("shapes", a.shape, b.shape, "max rel diff", np.abs(a - b).max() / np.abs(a).max())
print("identical objects?", conv is h20, np.shares_memory(conv, h20))
