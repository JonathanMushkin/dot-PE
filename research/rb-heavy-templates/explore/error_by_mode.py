"""Exploration: which mode carries the relative-binning reconstruction error, and does the
reference's amplitude in that mode pass near zero there?

GW231102_052214 reference; templates drawn_5 and drawn_14 (largest errors in
`error_by_frequency.py`)."""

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
from cogwheel import skyloc_angles  # noqa: E402
from lal import GreenwichMeanSiderealTime  # noqa: E402

from dot_pe import config  # noqa: E402
from dot_pe.waveform_banks import get_waveform  # noqa: E402

ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
            "rb-reference-time/e1_solution/rows_GW231102_052214.json")
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"

rows = json.loads(ROWS.read_text())
s = pd.read_feather(Path(rows["rundir"]) / "samples.feather")
post = json.loads((Path(rows["rundir"]) / "Posterior.json").read_text())
par0 = post["init_kwargs"]["likelihood"]["init_kwargs"]["par_dic_0"]
ref = {k: par0[k] for k in ("m1", "m2", "s1z", "s2z", "iota")}
setup = harness.make_setup(ref)
ed, lf, isp = setup.event_data, setup.likelihood, setup.isp
f, fbin, fs = ed.frequencies, lf.fbin, ed.fslice
m_arr = list(setup.wfg.m_arr)
h0_dmpf, h0_dmpb = harness.reference_dmp(setup)
w2 = ed.wht_filter**2
gmst = GreenwichMeanSiderealTime(ed.tgps)

fig, axes = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
ax = axes[0]
for j, m in enumerate(m_arr):
    for p, ls in ((0, "-"), (1, ":")):
        ax.plot(f[fs], np.abs(h0_dmpf[0, j, p, fs]), ls, color=f"C{j}",
                label=f"m={m} {'plus' if p == 0 else 'cross'}")
ax.set_yscale("log")
ax.set_title("reference |h0| per mode m and polarization (H)", fontsize=9)
ax.legend(fontsize=6, ncol=4)
out = {}
for ax, name in zip(axes[1:], ("drawn_5", "drawn_14")):
    row = s.loc[rows["rows"][name]["idx"]]
    tmpl = {k: float(row[k]) for k in INTR}
    amp, ph = get_waveform(setup.wfg, tmpl, fbin, override_dic=config.DEFAULT_PARAMS_DICT)
    ph, dt = isp.get_relative_linfree_dt_from_waveform(amp[None], ph[None])
    ext = pd.DataFrame({"lat": [harness.EXTRINSIC["dec"]],
                        "lon": [skyloc_angles.ra_to_lon(harness.EXTRINSIC["ra"], gmst)],
                        "psi": [harness.EXTRINSIC["psi"]], "t_geocenter": [float(dt[0])]})
    resp_b, ts_b = setup.esp.get_components(ext, fbin, ed.tcoarse)
    resp_f, ts_f = setup.esp.get_components(ext, f, ed.tcoarse)
    # template modes on the full grid, same linear-free shift
    h_mpf = np.zeros((len(m_arr), 2, len(f)), complex)
    h_mpf[..., fs] = setup.wfg.get_hplus_hcross(
        f[fs], harness.full_par_dic(tmpl, 1.0) | config.DEFAULT_PARAMS_DICT, by_m=True)
    h_mpf *= np.exp(2j * np.pi * dt[0] * f)
    y_f = h_mpf[None] * resp_f[:, None, :, 0, None] * ts_f[:, None, None, :, 0]
    y_b = (amp * np.exp(1j * ph[0]))[None] * resp_b[:, None, :, 0, None] \
        * ts_b[:, None, None, :, 0]
    r = (y_b / h0_dmpb).reshape(-1, len(fbin))
    r_hat = np.asarray(lf._basis_splines.T @ (r @ lf._coefficients).T).T.reshape(
        h0_dmpf.shape)
    e = h0_dmpf * r_hat - y_f  # d m p f
    norm = np.sum(np.abs(y_f.sum(axis=(1, 2))) ** 2 * w2)
    out[name] = {}
    for j, m in enumerate(m_arr):
        e_m = np.sum(np.abs(e[:, j].sum(axis=1)) ** 2 * w2, axis=0)
        ax.plot(f, np.cumsum(e_m) / norm, color=f"C{j}", label=f"m={m}")
        out[name][m] = float(e_m.sum() / norm)
    ax.set_title(f"{name}: cumulative |ĥ−h|²/|h|² per mode m", fontsize=9)
    ax.legend(fontsize=7)
    print(name, out[name], flush=True)
axes[-1].set_xscale("log")
axes[-1].set_xlim(15, 400)
axes[-1].set_xlabel("frequency [Hz]")
fig.tight_layout()
fig.savefig(OUT / "error_by_mode.png", dpi=110)
(OUT / "error_by_mode.json").write_text(json.dumps(out, indent=1))
