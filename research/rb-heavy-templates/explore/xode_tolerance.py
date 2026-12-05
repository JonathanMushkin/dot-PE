"""Exploration: is the start-frequency dependence of IMRPhenomXODE a numerical-tolerance
effect? cogwheel calls XODE with atol = rtol = 1e-3. For three GW231102_052214 templates,
compare the waveform at start 15 Hz and 20 Hz with tolerances 1e-3, 1e-4, 1e-5, 1e-6, and each
against the 1e-6, 15 Hz waveform (XODE returns NaN at 1e-7). XODE is called directly (no waveform-generator cache)."""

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
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"

rows = json.loads(ROWS.read_text())
s = pd.read_feather(Path(rows["rundir"]) / "samples.feather")
setup = harness.make_setup({"m1": 100.0, "m2": 50.0, "s1z": 0.0, "s2z": 0.0, "iota": 1.0})
ed, wfg = setup.event_data, setup.wfg
f = ed.frequencies
common = f >= 20.0
ww = (ed.wht_filter[0] ** 2)[common]


def wave(par: dict, f0: float, tol: float) -> np.ndarray:
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    sel = f >= f0
    by_mode = xode.compute_hplus_hcross_by_mode_xode(
        f[sel], dict(par), harmonic_modes=wfg.harmonic_modes)
    h = np.zeros((len(by_mode), 2, len(f)), complex)
    h[..., sel] = np.array(list(by_mode.values()))
    return h[..., common]


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2 * ww) / np.sum(np.abs(b) ** 2 * ww)))


out = {}
for name in ("drawn_13", "drawn_14", "drawn_5"):
    row = s.loc[rows["rows"][name]["idx"]]
    par = harness.full_par_dic({k: float(row[k]) for k in INTR}, 1.0) \
        | config.DEFAULT_PARAMS_DICT
    ref = wave(par, 15.0, 1e-6)
    out[name] = {}
    for tol in (1e-3, 1e-4, 1e-5, 1e-6):
        a, b = wave(par, 15.0, tol), wave(par, 20.0, tol)
        out[name][tol] = {"15_vs_20": rel(a, b), "15_vs_converged": rel(a, ref),
                          "20_vs_converged": rel(b, ref)}
        print(name, tol, out[name][tol], flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "xode_tolerance.json").write_text(json.dumps(
    {k: {str(t): v for t, v in d.items()} for k, d in out.items()}, indent=1))
