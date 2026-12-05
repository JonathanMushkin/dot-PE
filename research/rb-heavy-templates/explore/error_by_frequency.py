"""Exploration: where in frequency is the relative-binning reconstruction error?

GW231102_052214 reference, templates: the reference itself, the 1.4x heavier one, and the
production templates drawn_13, drawn_14, drawn_5. Writes the cumulative noise-weighted
|h_hat - h|^2 and |h|^2 against frequency, and the fade band of each mode."""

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
ed, lf = setup.event_data, setup.likelihood
f = ed.frequencies
templates = {"reference": ref, "1.4x mass": ref | {"m1": ref["m1"] * 1.4,
                                                   "m2": ref["m2"] * 1.4}}
for name in ("drawn_13", "drawn_14", "drawn_5"):
    row = s.loc[rows["rows"][name]["idx"]]
    templates[name] = {k: float(row[k]) for k in INTR}

# fade band per mode (as cogwheel's _stall_ringdown finds it), from the reference
isp = setup.isp
h0 = isp.get_hplus_hcross_0(lf.par_dic_0, f=f, force_fslice=True)
wht = np.linalg.norm(ed.wht_filter, axis=0)
fade = {}
for j, m in enumerate(setup.wfg.m_arr):
    c = np.cumsum((np.abs(h0[j, 0]) * wht) ** 2)
    c /= c[-1]
    f99 = f[np.searchsorted(c, 0.99)]
    ib = np.searchsorted(lf.fbin, f99)
    fade[int(m)] = (float(lf.fbin[ib - 3]), float(lf.fbin[ib]))
print("fade bands [Hz] per m:", fade, flush=True)

fig, axes = plt.subplots(len(templates), 1, figsize=(7, 2.2 * len(templates)),
                         sharex=True)
summary = {"fade": fade}
for ax, (name, tmpl) in zip(axes, templates.items()):
    for with_noise in (False,):
        r = harness.evaluate(setup, tmpl, snr=8.0)
    h1 = harness.strain_at_detectors(setup, harness.full_par_dic(tmpl, 1.0))
    # rebuild h_hat as evaluate does (same call chain)
    from cogwheel import skyloc_angles
    from lal import GreenwichMeanSiderealTime

    from dot_pe import config
    from dot_pe.waveform_banks import get_waveform

    bank_row = dict.fromkeys(("s1x_n", "s1y_n", "s2x_n", "s2y_n"), 0.0) | tmpl
    amp, ph = get_waveform(setup.wfg, bank_row, lf.fbin,
                           override_dic=config.DEFAULT_PARAMS_DICT)
    ph, dt = isp.get_relative_linfree_dt_from_waveform(amp[None], ph[None])
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    ext = pd.DataFrame({"lat": [harness.EXTRINSIC["dec"]],
                        "lon": [skyloc_angles.ra_to_lon(harness.EXTRINSIC["ra"], gmst)],
                        "psi": [harness.EXTRINSIC["psi"]],
                        "t_geocenter": [float(dt[0])]})
    resp, ts = setup.esp.get_components(ext, lf.fbin, ed.tcoarse)
    hh = harness.binned_strain(setup, amp * np.exp(1j * ph[0]), resp[..., 0], ts[..., 0])
    w2 = ed.wht_filter**2
    err_f = np.sum(np.abs(hh - h1) ** 2 * w2, axis=0)
    sig_f = np.sum(np.abs(h1) ** 2 * w2, axis=0)
    norm = sig_f.sum()
    ax.plot(f, np.cumsum(err_f) / norm, label="cumulative |ĥ−h|² / |h|²")
    ax.plot(f, 0.01 * np.cumsum(sig_f) / norm, label="0.01 × cumulative |h|² / |h|²")
    for m, (a, b) in fade.items():
        ax.axvspan(a, b, alpha=0.15, color=f"C{m}")
    ax.set_xscale("log")
    ax.set_xlim(15, 1600)
    ax.set_title(f"{name}: ε={r['reconstruction_error']:.3g}", fontsize=9)
    summary[name] = {"eps": r["reconstruction_error"],
                     "f50_err": float(f[np.searchsorted(np.cumsum(err_f), 0.5 * err_f.sum())]),
                     "f50_sig": float(f[np.searchsorted(np.cumsum(sig_f), 0.5 * norm)])}
    print(name, summary[name], flush=True)
axes[0].legend(fontsize=7)
axes[-1].set_xlabel("frequency [Hz]")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "error_by_frequency.png", dpi=110)
(OUT / "error_by_frequency.json").write_text(json.dumps(summary, indent=1))
