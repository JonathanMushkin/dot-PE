"""Exploration: does an IMRPhenomXODE template depend on the first frequency of the grid it
is evaluated on? cogwheel passes `f_lower = f[0]` to XODE; banks are generated on `fbin`
(first value 15 Hz), the real events' data start at 20 Hz.

For GW231102_052214 rows drawn_13, drawn_14, drawn_5, drawn_6 and the same templates with
in-plane spins set to zero: the waveform per mode on the full grid starting at 15 Hz and at
20 Hz, compared on f >= 20 Hz by the relative noise-weighted difference (O3 H1 ASD)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness  # noqa: E402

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
w2 = ed.wht_filter[0] ** 2
out = {}
for name in ("drawn_13", "drawn_14", "drawn_5", "drawn_6"):
    row = s.loc[rows["rows"][name]["idx"]]
    tmpl = {k: float(row[k]) for k in INTR}
    for label, par in (("as drawn", tmpl),
                       ("in-plane zero", tmpl | dict.fromkeys(("s1x_n", "s1y_n", "s2x_n",
                                                               "s2y_n"), 0.0))):
        par = harness.full_par_dic(par, 1.0) | config.DEFAULT_PARAMS_DICT
        res = {}
        for f0 in (15.0, 20.0):
            sel = f >= f0
            h = np.zeros((len(wfg.m_arr), 2, len(f)), complex)
            h[..., sel] = wfg.get_hplus_hcross(f[sel], par, by_m=True)
            res[f0] = h
        common = f >= 20.0
        a, b = res[15.0][..., common], res[20.0][..., common]
        ww = w2[common]
        diff = np.sqrt(np.sum(np.abs(a - b) ** 2 * ww) / np.sum(np.abs(a) ** 2 * ww))
        per_m = {int(m): float(np.sqrt(np.sum(np.abs(a[j] - b[j]) ** 2 * ww)
                                       / np.sum(np.abs(a[j]) ** 2 * ww)))
                 for j, m in enumerate(wfg.m_arr)}
        out[f"{name} {label}"] = {"rel_diff": float(diff), "per_m": per_m,
                                  "in_plane": [tmpl["s1x_n"], tmpl["s1y_n"],
                                               tmpl["s2x_n"], tmpl["s2y_n"]]}
        print(f"{name:9s} {label:14s} relative difference 15 Hz vs 20 Hz start: "
              f"{diff:.3e}  per m {per_m}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "start_frequency.json").write_text(json.dumps(out, indent=1))
