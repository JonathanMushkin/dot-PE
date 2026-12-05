"""Exploration: does IMRPhenomXODE give the same values at the bin frequencies when it is
called on the bins alone as when it is called on the full frequency grid, both starting at
15 Hz?

Grid: 120 s, 15-1600 Hz (dot-PE's `config.EVENT_DATA_KWARGS`), on which the bank_57 bins lie.
Templates: the GW231102_052214 rows drawn_13, drawn_14, drawn_5, drawn_6, and 10 random
templates from each of bank_57, low_q_bank_57, very_low_q_bank_57 (seed 0); each also with
its in-plane spins set to zero. Tolerances: cogwheel's 1e-3 and 1e-5.
Measure: noise-weighted relative difference over the bins (O3 H1 ASD),
sqrt(sum |a-b|^2 w / sum |a|^2 w), all modes and both polarizations."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness  # noqa: E402
from cogwheel.waveform_models import xode  # noqa: E402

from dot_pe import config  # noqa: E402

ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
            "rb-reference-time/e1_solution/rows_GW231102_052214.json")
BANKS = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/"
             "artifacts/banks/tiled")
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
INPLANE = ("s1x_n", "s1y_n", "s2x_n", "s2y_n")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"

cfg = harness.load_bank_config()
setup = harness.make_setup({"m1": 100.0, "m2": 50.0, "s1z": 0.0, "s2z": 0.0, "iota": 1.0})
ed, wfg = setup.event_data, setup.wfg
fbin = np.array(cfg["fbin"])
full = ed.frequencies[ed.frequencies >= fbin[0]]
idx = np.searchsorted(full, fbin)
assert np.allclose(full[idx], fbin, rtol=0, atol=1e-9), "bins not on the 120 s grid"
w = (ed.wht_filter[0] ** 2)[np.searchsorted(ed.frequencies, fbin)]

templates = {}
rows = json.loads(ROWS.read_text())
s = pd.read_feather(Path(rows["rundir"]) / "samples.feather")
for name in ("drawn_13", "drawn_14", "drawn_5", "drawn_6"):
    row = s.loc[rows["rows"][name]["idx"]]
    templates[f"GW231102 {name}"] = {k: float(row[k]) for k in INTR}
rng = np.random.default_rng(0)
for b in ("bank_57", "low_q_banks/low_q_bank_57", "very_low_q_banks/very_low_q_bank_57"):
    bank = pd.read_feather(BANKS / b / "intrinsic_sample_bank.feather")
    for i in rng.choice(len(bank), 10, replace=False):
        templates[f"{b.split('/')[-1]} {i}"] = {k: float(bank.iloc[i][k]) for k in INTR}


def xode_on(f: np.ndarray, par: dict) -> np.ndarray:
    by_mode = xode.compute_hplus_hcross_by_mode_xode(
        f, dict(par), harmonic_modes=wfg.harmonic_modes)
    return np.array(list(by_mode.values()))  # (mode, pol, f)


out = {}
for tol in (1e-3, 1e-5):
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    for name, t in templates.items():
        for label, tt in (("as drawn", t), ("in-plane zero", t | dict.fromkeys(INPLANE, 0.0))):
            par = harness.full_par_dic(tt, 1.0) | config.DEFAULT_PARAMS_DICT
            a = xode_on(fbin, par)
            b = xode_on(full, par)[..., idx]
            num = np.sum(np.abs(a - b) ** 2 * w)
            den = np.sum(np.abs(b) ** 2 * w)
            d = float(np.sqrt(num / den)) if den > 0 else float("nan")
            inplane = float(np.hypot(tt["s1x_n"], tt["s1y_n"]) + np.hypot(tt["s2x_n"], tt["s2y_n"]))
            out[f"{tol} | {name} | {label}"] = {"rel_diff_bins_vs_full": d,
                                                "inplane_sum": inplane}
            print(f"tol {tol:g}  {name:28s} {label:14s} in-plane {inplane:5.2f}  "
                  f"bins vs full grid: {d:.3e}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "grid_dependence.json").write_text(json.dumps(out, indent=1))
