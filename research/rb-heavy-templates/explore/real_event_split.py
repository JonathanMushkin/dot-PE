"""Exploration: where in frequency does the production error of GW231102_052214 build up?

Real event data (production `Posterior.json`, read only), production bank waveform, extrinsic
sample and phase of each row. The (d|h) error of dot-PE is Re(d | h_hat - h), with h_hat the
relative-binning reconstruction of the template; its cumulative sum over frequency is plotted
together with the noise-weighted power of the template."""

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

from cogwheel.utils import read_json  # noqa: E402

from dot_pe import config  # noqa: E402
from dot_pe.likelihood_calculating import LinearFree  # noqa: E402
from dot_pe.sample_processing import (  # noqa: E402
    ExtrinsicSampleProcessor,
    IntrinsicSampleProcessor,
)
from dot_pe.utils import waveform_generator_from_config  # noqa: E402

ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
            "rb-reference-time/e1_solution/rows_GW231102_052214.json")
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"

rows = json.loads(ROWS.read_text())
rd = Path(rows["rundir"])
kw = json.loads((rd / "run_kwargs.json").read_text())
lk = read_json(rd / "Posterior.json").likelihood
ed, par0 = lk.event_data, lk.par_dic_0
s = pd.read_feather(rd / "samples.feather")
ext_all = pd.read_feather(rd / "extrinsic_samples.feather")
f, fs = ed.frequencies, ed.fslice
n_phi = int(kw["n_phi"])
phi_grid = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
drift = np.atleast_1d(lk.asd_drift)

names = ("drawn_13", "drawn_14", "drawn_5", "drawn_6")
fig, axes = plt.subplots(len(names), 1, figsize=(7.5, 2.4 * len(names)), sharex=True)
summary = {}
setups = {}
for ax, name in zip(axes, names):
    x = rows["rows"][name]
    bid = int(str(x["bank_id"]).split("_")[-1])
    bf = Path(kw["bank_folder"][bid])
    if bid not in setups:
        cfg = json.loads((bf / "bank_config.json").read_text())
        wfg = waveform_generator_from_config(ed, cfg)
        lf = LinearFree(ed, wfg, par0, np.array(cfg["fbin"]))
        isp = IntrinsicSampleProcessor(lf)
        h0_mpf = isp.get_hplus_hcross_0(par0, f=f, force_fslice=True)
        h0_mpb = isp.get_hplus_hcross_0(par0, f=lf.fbin)
        sf, sb = np.exp(-2j * np.pi * f * ed.tcoarse), np.exp(-2j * np.pi * lf.fbin * ed.tcoarse)
        h0_mpf, h0_mpb = h0_mpf * sf.conj(), h0_mpb * sb.conj()
        lf._stall_ringdown(h0_mpf, h0_mpb)
        h0_mpf, h0_mpb = h0_mpf * sf, h0_mpb * sb
        t_d = isp.get_reference_arrival_times()
        h0_dmpf = h0_mpf[None] * np.exp(-2j * np.pi * t_d[:, None] * f)[:, None, None]
        h0_dmpb = h0_mpb[None] * np.exp(-2j * np.pi * t_d[:, None] * lf.fbin)[:, None, None]
        setups[bid] = (cfg, wfg, lf, isp, h0_dmpf, h0_dmpb)
    cfg, wfg, lf, isp, h0_dmpf, h0_dmpb = setups[bid]
    row = s.loc[x["idx"]]
    tmpl = {k: float(row[k]) for k in INTR}
    i, e, o = int(row["i"]), int(row["e"]), int(row["o"])
    bs = int(cfg["blocksize"])
    amp = np.load(bf / f"waveforms/amplitudes_block_{i // bs}.npy", mmap_mode="r")[i % bs]
    ph = np.load(bf / f"waveforms/phase_block_{i // bs}.npy", mmap_mode="r")[i % bs]
    ph, dt = isp.get_relative_linfree_dt_from_waveform(np.array(amp)[None], np.array(ph)[None])
    m_arr = np.array(cfg["m_arr"])
    mphase = np.exp(1j * m_arr * phi_grid[o])[:, None, None]
    esp = ExtrinsicSampleProcessor(ed.detector_names)
    resp_b, ts_b = esp.get_components(ext_all.iloc[[e]], lf.fbin, ed.tcoarse)
    resp_f, ts_f = esp.get_components(ext_all.iloc[[e]], f, ed.tcoarse)
    y_b = (np.array(amp) * np.exp(1j * ph[0]) * mphase)[None] \
        * resp_b[:, None, :, 0, None] * ts_b[:, None, None, :, 0]
    h_mpf = np.zeros((len(m_arr), 2, len(f)), complex)
    h_mpf[..., fs] = wfg.get_hplus_hcross(f[fs], tmpl | config.DEFAULT_PARAMS_DICT, by_m=True)
    h_mpf *= np.exp(2j * np.pi * dt[0] * f) * mphase
    y_f = h_mpf[None] * resp_f[:, None, :, 0, None] * ts_f[:, None, None, :, 0]
    r = (y_b / h0_dmpb).reshape(-1, len(lf.fbin))
    r_hat = np.asarray(lf._basis_splines.T @ (r @ lf._coefficients).T).T.reshape(h0_dmpf.shape)
    h_hat = np.sum(h0_dmpf * r_hat, axis=(1, 2))
    h = np.sum(y_f, axis=(1, 2))
    w = ed.wht_filter**2 / drift[:, None] ** 2
    d = float(row["d_luminosity"])
    dh_err_f = 4 * ed.df * np.sum(np.real(ed.blued_strain / ed.wht_filter**2 * w
                                          * np.conj(h_hat - h)), axis=0) / d
    # blued_strain = wht^2 * strain; w carries the drift
    dh_err_f = np.nan_to_num(dh_err_f)
    sig_f = 4 * ed.df * np.sum(np.abs(h) ** 2 * w, axis=0) / d**2
    dh_rb = 4 * ed.df * np.sum(np.nan_to_num(ed.blued_strain / ed.wht_filter**2) * w
                               * np.conj(h_hat)).real
    summary[name] = {"production_delta": x["delta"],
                     "dh_error_over_d": float(dh_err_f.sum()),
                     "dotpe_dh_over_d_from_rows": x["dotpe"]["d_h_1Mpc"] / d,
                     "dh_hat_over_d": float(dh_rb / d),
                     "rel_recon_error": float(np.sqrt(
                         np.sum(np.abs(h_hat - h) ** 2 * w) / np.sum(np.abs(h) ** 2 * w)))}
    print(name, summary[name], flush=True)
    ax.plot(f, np.cumsum(dh_err_f), label="cumulative (d|ĥ−h)/D [nat]")
    ax.plot(f, np.cumsum(sig_f), label="cumulative (h|h)/D² [nat]")
    ax.set_title(f"{name}: production Δ {x['delta']:+.2f} nat", fontsize=9)
    ax.legend(fontsize=7)
axes[-1].set_xscale("log")
axes[-1].set_xlim(15, 1000)
axes[-1].set_xlabel("frequency [Hz]")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "real_event_split.png", dpi=110)
(OUT / "real_event_split.json").write_text(json.dumps(summary, indent=1))
