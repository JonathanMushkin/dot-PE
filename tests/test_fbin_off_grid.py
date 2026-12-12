"""Relative-binning frequencies off the FFT grid.

dot-PE's bank waveforms are computed at the bank's `fbin`. cogwheel rounds `fbin` to the FFT
grid of the event data when a relative-binning likelihood is built, so a `LinearFree` object used
to build its summary weights, reference waveform and time shifts at the rounded frequencies while
the template stayed at the bank's. For a long, low-mass signal the phase of the template changes
by about 2π τ(f) δf over the rounding offset δf (τ the time to merger), which lowers (d|h).
These tests use a chirp-mass-2 injection and an `fbin` offset from the grid by 0.37 of its
spacing, with the template computed at that `fbin`, as a bank stores it.
"""

import numpy as np
import pandas as pd
import pytest
from cogwheel import skyloc_angles
from cogwheel.data import EventData
from cogwheel.likelihood import RelativeBinningLikelihood
from lal import GreenwichMeanSiderealTime

from dot_pe.likelihood_calculating import LikelihoodCalculator, LinearFree
from dot_pe.sample_processing import ExtrinsicSampleProcessor, IntrinsicSampleProcessor
from dot_pe.utils import waveform_generator_from_config

APPROXIMANT = "IMRPhenomXAS"
M_ARR = [2]
EVENT_DATA_KWARGS = {
    "detector_names": "HL",
    "duration": 256.0,
    "asd_funcs": ["asd_H_O3", "asd_L_O3"],
    "tgps": 0.0,
    "fmin": 20.0,
    "fmax": 1600.0,
}
INJECTION = {
    "m1": 2.95, "m2": 1.85, "s1z": 0.1, "s2z": 0.0, "s1x_n": 0.0, "s1y_n": 0.0,
    "s2x_n": 0.0, "s2y_n": 0.0, "iota": 0.8, "l1": 0.0, "l2": 0.0, "f_ref": 50.0,
    "ra": 1.0, "dec": 0.3, "psi": 0.5, "phi_ref": 0.0, "t_geocenter": 0.0,
    "d_luminosity": 100.0,
}  # fmt: skip
OFFSET = 0.37  # of the FFT-grid spacing


# ── Fixtures ──


@pytest.fixture(scope="module")
def problem():
    """Injection in Gaussian noise, an `fbin` off the FFT grid, and a `LinearFree` likelihood
    with `par_dic_0` at the injection."""
    event_data = EventData.gaussian_noise("", **EVENT_DATA_KWARGS, seed=11)
    event_data.inject_signal(INJECTION, APPROXIMANT)
    wfg = waveform_generator_from_config(event_data, {"approximant": APPROXIMANT, "m_arr": M_ARR})
    on_grid = RelativeBinningLikelihood(event_data, wfg, INJECTION, pn_phase_tol=0.05).fbin
    fbin = on_grid + OFFSET * event_data.df
    fbin[-1] = on_grid[-1]
    like = LinearFree(event_data, wfg, INJECTION, fbin)
    return like, IntrinsicSampleProcessor(like), fbin


def _binned_lnl(like, isp, fbin_template):
    """Coherent-stage log-likelihood at the injection, template computed at `fbin_template`."""
    ed = like.event_data
    h_impb = (
        isp.get_hplus_hcross_0(INJECTION, f=fbin_template)
        * np.exp(2j * np.pi * fbin_template * ed.tcoarse)
    )[None]
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    ext = pd.DataFrame({
        "lat": [INJECTION["dec"]], "lon": [skyloc_angles.ra_to_lon(INJECTION["ra"], gmst)],
        "psi": [INJECTION["psi"]], "t_geocenter": [INJECTION["t_geocenter"]]})  # fmt: skip
    response_dpe, timeshift_dbe = ExtrinsicSampleProcessor(ed.detector_names).get_components(
        ext, like.fbin, ed.tcoarse
    )
    dh_w, hh_w = isp.get_summary()
    calc = LikelihoodCalculator(n_phi=8, m_arr=np.array(M_ARR))
    dh_ieo, hh_ieo = calc.get_dh_hh_ieo(
        dh_w, h_impb, response_dpe, timeshift_dbe, hh_w, like.asd_drift
    )
    d = INJECTION["d_luminosity"]
    return float(np.real(dh_ieo[0, 0, 0])) / d - float(np.real(hh_ieo[0, 0, 0])) / (2 * d**2)


def _exact_lnl(like):
    """cogwheel's FFT-grid log-likelihood at the injection."""
    h_f = like._get_h_f(INJECTION)
    return float(
        np.sum(np.real(like._compute_d_h(h_f))) - 0.5 * np.sum(like._compute_h_h(h_f))
    )


# ── Tests ──


def test_fbin_is_kept_as_given(problem):
    """`LinearFree` keeps `fbin` off the FFT grid, unrounded."""
    like, _, fbin = problem
    np.testing.assert_array_equal(like.fbin, fbin)
    assert np.max(np.abs(like.fbin[:-1] / like.event_data.df % 1 - OFFSET)) < 1e-6


def test_extrinsic_likelihood_keeps_fbin(problem):
    """The extrinsic likelihood keeps the same `fbin` as `LinearFree`: its `fbin` sets the stored
    extrinsic time shifts (`CoherentExtrinsicSamplesGenerator`, `timeshift_dbe.npy`), which the
    coherent stage combines with `LinearFree`'s summary weights. The stored time shifts are
    `get_components(..., self.likelihood.fbin, ...)` of that generator
    (`CoherentExtrinsicSamplesGenerator.draw_extrinsic_samples_from_indices`), so they are at
    this `fbin`; a change that passes another `fbin` there is not caught by this test."""
    from dot_pe.marginalization import MarginalizationExtrinsicSamplerFreeLikelihood

    like, _, fbin = problem
    marg = MarginalizationExtrinsicSamplerFreeLikelihood(
        like.event_data, like.waveform_generator, INJECTION, fbin,
        coherent_score={"min_n_effective_prior": 100},
    )  # fmt: skip
    np.testing.assert_array_equal(marg.fbin, fbin)
    np.testing.assert_array_equal(marg.fbin, like.fbin)


def test_fbin_shape_and_order_checked(problem):
    """A (1, n) `fbin` is flattened; a non-increasing one is rejected."""
    like, _, fbin = problem
    flat = LinearFree(like.event_data, like.waveform_generator, INJECTION, fbin[None, :])
    np.testing.assert_array_equal(flat.fbin, fbin)
    with pytest.raises(ValueError):
        LinearFree(like.event_data, like.waveform_generator, INJECTION, fbin[::-1])


def test_binned_lnl_matches_exact_off_grid(problem):
    """With the template at the same (off-grid) `fbin` as the summary weights, the binned
    log-likelihood of a chirp-mass-2 signal equals the exact one."""
    like, isp, fbin = problem
    exact = _exact_lnl(like)
    assert exact > 50  # a loud enough injection for a loss to show
    binned = _binned_lnl(like, isp, fbin)
    assert abs(binned - exact) < 0.1, (binned, exact)
