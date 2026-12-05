"""Exploration: is there a sharp feature in the template itself at f = m x 21 Hz?

drawn_5 of GW231102_052214 (precessing), and the same template with the in-plane spins set
to zero. Plots per mode m: amplitude of the plus polarization and the time delay
-dphi/df / (2 pi), on the full frequency grid."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
row = s.loc[rows["rows"]["drawn_5"]["idx"]]
tmpl = {k: float(row[k]) for k in INTR}
print("drawn_5", tmpl, flush=True)
aligned = tmpl | {"s1x_n": 0.0, "s1y_n": 0.0, "s2x_n": 0.0, "s2y_n": 0.0}
setup = harness.make_setup({k: tmpl[k] for k in ("m1", "m2", "s1z", "s2z", "iota")})
ed = setup.event_data
f = ed.frequencies[ed.fslice]
sel = (f > 25) & (f < 120)
fig, axes = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
for name, par, ls in (("precessing", tmpl, "-"), ("in-plane spins zero", aligned, ":")):
    h = setup.wfg.get_hplus_hcross(f, harness.full_par_dic(par, 1.0)
                                   | config.DEFAULT_PARAMS_DICT, by_m=True)
    for j, m in enumerate(setup.wfg.m_arr):
        hp = h[j, 0]
        axes[0].plot(f[sel], np.abs(hp[sel]), ls, color=f"C{j}", label=f"m={m} {name}")
        phase = np.unwrap(np.angle(hp))
        tau = -np.gradient(phase, f) / (2 * np.pi)
        axes[1].plot(f[sel], tau[sel], ls, color=f"C{j}")
        if name == "precessing":
            d2 = np.abs(np.diff(phase, 2))[sel[1:-1]]
            print(f"m={m}: largest phase second difference {d2.max():.3f} rad at "
                  f"{f[1:-1][sel[1:-1]][np.argmax(d2)]:.2f} Hz", flush=True)
axes[0].set_yscale("log")
axes[0].legend(fontsize=6, ncol=2)
axes[0].set_title("drawn_5 template, plus polarization per mode m", fontsize=9)
axes[1].set_ylabel("-dphi/df / 2pi [s]")
axes[1].set_ylim(-0.5, 0.5)
axes[1].set_xlabel("frequency [Hz]")
fig.tight_layout()
fig.savefig(OUT / "template_features.png", dpi=110)
