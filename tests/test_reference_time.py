"""The relative-binning reference waveform is placed at each detector's arrival time.

`IntrinsicSampleProcessor.get_summary` used to build the summary weights from a reference at
`tcoarse`. A signal arriving tens of ms away then loses part of (d|h): the
template-to-reference ratio carries a linear phase that relative binning does not resolve.
These tests use an injection 80 ms after `tcoarse` at the geocenter (64 to 71 ms at H, L,
V) and compare the coherent-stage log-likelihood with cogwheel's FFT-grid value at the
injection parameters.
"""

import numpy as np
import pandas as pd
import pytest
from cogwheel import skyloc_angles
from cogwheel.data import EventData
from cogwheel.gw_utils import time_delay_from_geocenter
from lal import GreenwichMeanSiderealTime

from dot_pe import config
from dot_pe.likelihood_calculating import LikelihoodCalculator, LinearFree
from dot_pe.sample_processing import ExtrinsicSampleProcessor, IntrinsicSampleProcessor
from dot_pe.utils import waveform_generator_from_config

M_ARR = [2, 1, 3, 4]
T_OFFSET = 0.080  # s, injection time after tcoarse at the geocenter
INJECTION = {
    "m1": 30.0, "m2": 25.0, "s1z": 0.2, "s2z": -0.1, "s1x_n": 0.0, "s1y_n": 0.0,
    "s2x_n": 0.0, "s2y_n": 0.0, "iota": 0.8, "l1": 0.0, "l2": 0.0, "f_ref": 50.0,
    "ra": 1.0, "dec": 0.3, "psi": 0.5, "phi_ref": 0.0, "t_geocenter": T_OFFSET,
    "d_luminosity": 800.0,
}  # fmt: skip


# ── Fixtures ──


@pytest.fixture(scope="module")
def problem():
    """Injection in Gaussian noise, a `LinearFree` likelihood with `par_dic_0` at the
    injection, and its `IntrinsicSampleProcessor`."""
    event_data = EventData.gaussian_noise("", **config.EVENT_DATA_KWARGS, seed=7)
    event_data.inject_signal(INJECTION, config.APPROXIMANT)
    wfg = waveform_generator_from_config(
        event_data, {"approximant": config.APPROXIMANT, "m_arr": M_ARR}
    )
    like = LinearFree(event_data, wfg, INJECTION, config.DEFAULT_FBIN)
    return like, IntrinsicSampleProcessor(like)


def _binned_lnl(like, isp, weights):
    """Coherent-stage log-likelihood at the injection, with the given summary weights."""
    dh_weights_dmpb, hh_weights_dmppb = weights
    ed = like.event_data
    fbin = like.fbin
    # template at the bins without the tcoarse factor, as the bank stores it
    h_impb = (
        isp.get_hplus_hcross_0(INJECTION, f=fbin)
        * np.exp(2j * np.pi * fbin * ed.tcoarse)
    )[None]
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    ext = pd.DataFrame(
        {
            "lat": [INJECTION["dec"]],
            "lon": [skyloc_angles.ra_to_lon(INJECTION["ra"], gmst)],
            "psi": [INJECTION["psi"]],
            "t_geocenter": [INJECTION["t_geocenter"]],
        }
    )
    response_dpe, timeshift_dbe = ExtrinsicSampleProcessor(
        ed.detector_names
    ).get_components(ext, fbin, ed.tcoarse)
    calc = LikelihoodCalculator(n_phi=8, m_arr=np.array(like.waveform_generator.m_arr))
    dh_ieo, hh_ieo = calc.get_dh_hh_ieo(
        dh_weights_dmpb, h_impb, response_dpe, timeshift_dbe, hh_weights_dmppb,
        like.asd_drift,
    )  # fmt: skip
    d = INJECTION["d_luminosity"]
    return float(np.real(dh_ieo[0, 0, 0])) / d - float(np.real(hh_ieo[0, 0, 0])) / (
        2 * d**2
    )


def _exact_lnl(like):
    """cogwheel's FFT-grid log-likelihood at the injection."""
    h_f = like._get_h_f(INJECTION)
    return float(
        np.sum(np.real(like._compute_d_h(h_f))) - 0.5 * np.sum(like._compute_h_h(h_f))
    )


# ── Tests ──


def test_reference_arrival_times_follow_cogwheel(problem):
    """The reference arrival time is t_geocenter plus cogwheel's geocentric delay."""
    like, isp = problem
    ed = like.event_data
    expected = T_OFFSET + np.ravel(
        time_delay_from_geocenter(
            tuple(ed.detector_names), INJECTION["ra"], INJECTION["dec"], ed.tgps
        )
    )
    np.testing.assert_allclose(isp.get_reference_arrival_times(), expected, atol=0)


def test_hh_weights_do_not_depend_on_arrival_time(problem):
    """The arrival time cancels in h0 h0*: the (h|h) weights are unchanged."""
    _, isp = problem
    n_det = len(isp.likelihood.event_data.detector_names)
    hh_shifted = isp.get_summary()[1]
    hh_tcoarse = isp.get_summary(np.zeros(n_det))[1]
    np.testing.assert_array_equal(hh_shifted, hh_tcoarse)


def test_zero_arrival_time_gives_reference_at_tcoarse(problem):
    """Zero arrival times reproduce the weights of a reference at `tcoarse`."""
    like, isp = problem
    ed = like.event_data
    n_det = len(ed.detector_names)
    h0_mpf = isp.get_hplus_hcross_0(like.par_dic_0, f=ed.frequencies, force_fslice=True)
    h0_mpb = isp.get_hplus_hcross_0(like.par_dic_0, f=like.fbin)
    s_f = np.exp(-2j * np.pi * ed.frequencies * ed.tcoarse)
    s_b = np.exp(-2j * np.pi * like.fbin * ed.tcoarse)
    h0_mpf, h0_mpb = h0_mpf * s_f.conj(), h0_mpb * s_b.conj()
    like._stall_ringdown(h0_mpf, h0_mpb)
    h0_mpf, h0_mpb = h0_mpf * s_f, h0_mpb * s_b
    expected = (
        like._get_summary_weights(ed.blued_strain[:, None, None, :] * h0_mpf.conj())
        / h0_mpb.conj()
    )
    np.testing.assert_allclose(
        isp.get_summary(np.zeros(n_det))[0], expected, rtol=1e-12, atol=0
    )


def test_binned_lnl_matches_exact_with_arrival_time(problem):
    """With the reference at the arrival time, the binned log-likelihood of a signal 80 ms
    after `tcoarse` equals the exact one; with the reference at `tcoarse`, it does not."""
    like, isp = problem
    n_det = len(like.event_data.detector_names)
    exact = _exact_lnl(like)
    assert exact > 50  # a loud enough injection for the loss to show
    fixed = _binned_lnl(like, isp, isp.get_summary())
    at_tcoarse = _binned_lnl(like, isp, isp.get_summary(np.zeros(n_det)))
    assert abs(fixed - exact) < 0.1, (fixed, exact)
    assert exact - at_tcoarse > 0.5, (at_tcoarse, exact)
