"""Relative-binning log-likelihood of dot-PE against the exact value, for one template.

The data are noise-free: the strain is the template itself, at a chosen network
signal-to-noise ratio, injected with the bank's waveform settings. The relative-binning
reference waveform is set separately (`par_dic_0`). Two routes give the log-likelihood
at the template's own parameters:

- dot-PE route: summary weights from `IntrinsicSampleProcessor.get_summary`, the template
  at the bins as a bank stores it (`waveform_banks.get_waveform`), aligned to the
  reference by `get_relative_linfree_dt_from_waveform`, detector response and time shift
  from `ExtrinsicSampleProcessor.get_components`, then `LikelihoodCalculator.get_dh_hh_ieo`;
- exact route: (d|h) and (h|h) summed over the full frequency grid of the data.

Both routes use the same waveform generator, so they differ only by relative binning.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

BANK_CONFIG = Path(
    "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/artifacts/banks/"
    "tiled/bank_57/bank_config.json"
)
EXTRINSIC = {"ra": 1.0, "dec": 0.3, "psi": 0.5, "t_geocenter": 0.0, "phi_ref": 0.0}
SEED = 7


# ── Setup ──


@dataclass
class Setup:
    """Event data, waveform generator, likelihood and sample processors of one reference."""

    event_data: object
    wfg: object
    likelihood: object
    isp: object
    esp: object
    calc: object
    reference: dict
    noise: np.ndarray


def load_bank_config() -> dict:
    """The bank_57 configuration (waveform settings and frequency bins), read only."""
    return json.loads(BANK_CONFIG.read_text())


def make_setup(reference: dict, bank_cfg: dict | None = None) -> Setup:
    """Build the likelihood objects for one reference waveform.

    Parameters
    ----------
    reference
        Intrinsic parameters of the reference (m1, m2, s1z, s2z, iota); the extrinsic
        parameters are `EXTRINSIC`, the same as the signal's.
    bank_cfg
        Bank configuration; default `load_bank_config()`.
    """
    from cogwheel.data import EventData

    from dot_pe import config
    from dot_pe.likelihood_calculating import LikelihoodCalculator, LinearFree
    from dot_pe.sample_processing import (
        ExtrinsicSampleProcessor,
        IntrinsicSampleProcessor,
    )
    from dot_pe.utils import waveform_generator_from_config

    bank_cfg = bank_cfg or load_bank_config()
    ed = EventData.gaussian_noise("", **config.EVENT_DATA_KWARGS, seed=SEED)
    wfg = waveform_generator_from_config(ed, bank_cfg)
    par0 = full_par_dic(reference, d_luminosity=1.0)
    lf = LinearFree(ed, wfg, par0, np.array(bank_cfg["fbin"]))
    return Setup(
        event_data=ed,
        wfg=wfg,
        likelihood=lf,
        isp=IntrinsicSampleProcessor(lf),
        esp=ExtrinsicSampleProcessor(ed.detector_names),
        calc=LikelihoodCalculator(n_phi=8, m_arr=np.array(bank_cfg["m_arr"])),
        reference=dict(reference),
        noise=ed.strain.copy(),
    )


def full_par_dic(intrinsic: dict, d_luminosity: float) -> dict:
    """Intrinsic parameters completed with zero in-plane spins, `EXTRINSIC` and
    dot-PE's default l1, l2 and f_ref."""
    from dot_pe import config

    par = {"s1x_n": 0.0, "s1y_n": 0.0, "s2x_n": 0.0, "s2y_n": 0.0}
    par |= {k: config.DEFAULT_PARAMS_DICT[k] for k in ("l1", "l2", "f_ref")}
    return par | dict(intrinsic) | EXTRINSIC | {"d_luminosity": d_luminosity}


# ── Routes ──


def strain_at_detectors(setup: Setup, par: dict) -> np.ndarray:
    """Detector strain on the full frequency grid, zero outside `fslice`."""
    ed = setup.event_data
    h = np.zeros((len(ed.detector_names), len(ed.frequencies)), complex)
    h[:, ed.fslice] = setup.wfg.get_strain_at_detectors(ed.frequencies[ed.fslice], par)
    return h


def inner(setup: Setup, a: np.ndarray, b: np.ndarray) -> complex:
    """Noise-weighted inner product summed over detectors, 4 df sum(a b* / S)."""
    ed = setup.event_data
    return complex(4 * ed.df * np.sum(a * b.conj() * ed.wht_filter**2))


def match(setup: Setup, a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two detector strains, maximized over a common time shift and a
    common phase: max_t |(a|b e^{2 pi i f t})| / sqrt((a|a)(b|b))."""
    ed = setup.event_data
    x = np.sum(a.conj() * b * ed.wht_filter**2, axis=0)
    norm = np.sqrt(inner(setup, a, a).real * inner(setup, b, b).real) / (4 * ed.df)
    pad = 4
    n = pad * len(x)
    z = np.abs(np.fft.ifft(x, n)) * n
    j = int(np.argmax(z))
    dt = 1 / (pad * len(x) * ed.df)
    t0 = j * dt if j < n // 2 else (j - n) * dt
    f = ed.frequencies

    def neg(t: float) -> float:
        return -abs(np.sum(x * np.exp(2j * np.pi * f * t)))

    res = minimize_scalar(neg, bounds=(t0 - dt, t0 + dt), method="bounded",
                          options={"xatol": 1e-7})  # fmt: skip
    return float(-res.fun / norm)


def reference_dmp(setup: Setup, stall: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The reference of `get_summary` per detector, mode and polarization, on the full
    grid and at the bins: tcoarse shift, ringdown fade, arrival time per detector."""
    ed, lf, isp = setup.event_data, setup.likelihood, setup.isp
    par = lf.par_dic_0 | getattr(lf, "_ref_dic", {})
    f, fbin = ed.frequencies, lf.fbin
    h0_mpf = isp.get_hplus_hcross_0(par, f=f, force_fslice=True)
    h0_mpb = isp.get_hplus_hcross_0(par, f=fbin)
    s_f = np.exp(-2j * np.pi * f * ed.tcoarse)
    s_b = np.exp(-2j * np.pi * fbin * ed.tcoarse)
    h0_mpf, h0_mpb = h0_mpf * s_f.conj(), h0_mpb * s_b.conj()
    if stall:
        lf._stall_ringdown(h0_mpf, h0_mpb)
    h0_mpf, h0_mpb = h0_mpf * s_f, h0_mpb * s_b
    t_d = isp.get_reference_arrival_times()
    a_df = np.exp(-2j * np.pi * t_d[:, None] * f[None])
    a_db = np.exp(-2j * np.pi * t_d[:, None] * fbin[None])
    return h0_mpf[None] * a_df[:, None, None], h0_mpb[None] * a_db[:, None, None]


def binned_strain(
    setup: Setup,
    h_mpb: np.ndarray,
    response_dp: np.ndarray,
    timeshift_db: np.ndarray,
    stall: bool = True,
) -> np.ndarray:
    """The detector strain that dot-PE's (d|h) effectively uses: the reference times the
    spline interpolation of the template-to-reference ratio, summed over modes and
    polarizations, so that dot-PE's (d|h) equals the exact (d|ĥ)."""
    lf = setup.likelihood
    h0_dmpf, h0_dmpb = reference_dmp(setup, stall)
    y_dmpb = h_mpb[None] * response_dp[:, None, :, None] * timeshift_db[:, None, None, :]
    r = (y_dmpb / h0_dmpb).reshape(-1, len(lf.fbin))
    coeff = r @ lf._coefficients  # spline coefficients of the interpolant
    r_hat = np.asarray(lf._basis_splines.T @ coeff.T).T.reshape(h0_dmpf.shape)
    return np.sum(h0_dmpf * r_hat, axis=(1, 2))


def evaluate(
    setup: Setup,
    template: dict,
    snr: float,
    stall: bool = True,
    with_noise: bool = False,
) -> dict:
    """dot-PE and exact log-likelihood at the template's own parameters.

    Parameters
    ----------
    setup
        Output of `make_setup` for the reference.
    template
        Intrinsic parameters of the template, which is also the signal in the data.
    snr
        Network signal-to-noise ratio of the signal, sqrt((h|h)).
    stall
        If False, the reference waveform is built without cogwheel's ringdown fade
        (`_stall_ringdown`); used only by the ringdown-fade experiment.
    with_noise
        If True, the data are the signal plus the Gaussian noise drawn in `make_setup`
        (seed `SEED`); otherwise the signal alone.
    """
    from cogwheel import skyloc_angles
    from lal import GreenwichMeanSiderealTime

    from dot_pe import config
    from dot_pe.waveform_banks import get_waveform

    ed, lf, isp = setup.event_data, setup.likelihood, setup.isp

    # signal = template, scaled to the requested network SNR
    h1 = strain_at_detectors(setup, full_par_dic(template, 1.0))
    hh_1 = inner(setup, h1, h1).real
    distance = float(np.sqrt(hh_1) / snr)
    ed._set_strain(h1 / distance + (setup.noise if with_noise else 0.0))

    # dot-PE route
    if stall:
        dh_w, hh_w = isp.get_summary()
    else:
        original = lf._stall_ringdown
        lf._stall_ringdown = lambda *args, **kwargs: None
        try:
            dh_w, hh_w = isp.get_summary()
        finally:
            lf._stall_ringdown = original
    bank_row = dict.fromkeys(("s1x_n", "s1y_n", "s2x_n", "s2y_n"), 0.0) | template
    amp, phase = get_waveform(setup.wfg, bank_row, lf.fbin,
                              override_dic=config.DEFAULT_PARAMS_DICT)  # fmt: skip
    phase, dt_rel = isp.get_relative_linfree_dt_from_waveform(amp[None], phase[None])
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    ext = pd.DataFrame({
        "lat": [EXTRINSIC["dec"]],
        "lon": [skyloc_angles.ra_to_lon(EXTRINSIC["ra"], gmst)],
        "psi": [EXTRINSIC["psi"]],
        "t_geocenter": [EXTRINSIC["t_geocenter"] + float(dt_rel[0])],
    })  # fmt: skip
    response_dpe, timeshift_dbe = setup.esp.get_components(ext, lf.fbin, ed.tcoarse)
    dh_ieo, hh_ieo = setup.calc.get_dh_hh_ieo(
        dh_w, amp * np.exp(1j * phase), response_dpe, timeshift_dbe, hh_w,
        np.ones(len(ed.detector_names)),
    )  # fmt: skip
    dh_rb = float(np.real(dh_ieo[0, 0, 0]))
    hh_rb = float(np.real(hh_ieo[0, 0, 0]))

    # exact route (at 1 Mpc)
    dh_x = inner(setup, ed.strain, h1).real
    hh_x = hh_1

    # the template as relative binning reconstructs it on the full grid
    h_hat = binned_strain(setup, amp * np.exp(1j * phase[0]), response_dpe[..., 0],
                          timeshift_dbe[..., 0], stall)  # fmt: skip
    dh_hat = inner(setup, ed.strain, h_hat).real

    # reference strain with the same extrinsic parameters, for the match
    h0 = strain_at_detectors(setup, full_par_dic(setup.reference, 1.0))

    def lnl(dh: float, hh: float) -> float:
        return dh / distance - hh / (2 * distance**2)

    out = {
        "distance": distance,
        "dt_rel": float(dt_rel[0]),
        "dotpe": {"d_h_1Mpc": dh_rb, "h_h_1Mpc": hh_rb, "lnl": lnl(dh_rb, hh_rb)},
        "exact": {"d_h_1Mpc": dh_x, "h_h_1Mpc": hh_x, "lnl": lnl(dh_x, hh_x)},
        "match": match(setup, h1, h0),
        "reconstruction_error": float(
            np.sqrt(inner(setup, h_hat - h1, h_hat - h1).real / hh_1)
        ),
        "dh_hat_minus_dotpe": dh_hat - dh_rb,
    }
    out["delta"] = out["dotpe"]["lnl"] - out["exact"]["lnl"]
    return out
