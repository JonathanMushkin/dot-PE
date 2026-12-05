"""
IMRPhenomXODE settings (``dot_pe.xode_settings``).

As released, XODE's precessing waveforms change by up to order 1 with the integration
tolerance and the first requested frequency (``research/rb-heavy-templates/``). With
dot-PE's settings they do not.
"""

from __future__ import annotations

import logging
import types

import numpy as np
import pytest
import scipy.integrate
from cogwheel.waveform_models import xode
from cogwheel.waveform_models.IMRPhenomXODE import precLib

import dot_pe  # noqa: F401  (installs the settings)
from dot_pe import xode_settings
from dot_pe.utils import warn_xode_settings

# ── Templates ──

FIXED = {"l1": 0.0, "l2": 0.0, "d_luminosity": 1.0, "phi_ref": 0.0, "f_ref": 50.0}
# GW231102_052214 run_0 posterior row "drawn_13": start-frequency dependence 29 %
LIGHT = {"m1": 112.1004, "m2": 75.2946, "s1z": 0.9996, "s2z": 0.9895,
         "s1x_n": 0.0091, "s1y_n": 0.0216, "s2x_n": -0.026, "s2y_n": -0.0668,
         "iota": 0.4159} | FIXED  # fmt: skip
# bank_58 template 567728 (f_ref above the ISCO frequency): tolerance dependence 6 %
HEAVY = {"m1": 276.2182, "m2": 221.4587, "s1z": 0.7865, "s2z": 0.481,
         "s1x_n": -0.2706, "s1y_n": -0.4493, "s2x_n": 0.8316, "s2y_n": 0.1612,
         "iota": 2.4356} | FIXED  # fmt: skip
MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4)]
F20 = np.geomspace(20.0, 1600.0, 400)
F15 = np.concatenate([[15.0, 17.5], F20])
TOL = 2e-3  # agreement required with dot-PE's settings


def waveform(par: dict, f: np.ndarray, tol: float | None = None) -> np.ndarray:
    """h+ and h× summed over modes at f >= 20 Hz, double precision; `tol` overrides
    the tolerance for this call."""
    saved = xode.CONFIG["atol"], xode.CONFIG["rtol"]
    if tol is not None:
        xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    try:
        by_mode = xode.compute_hplus_hcross_by_mode_xode(
            f, dict(par), harmonic_modes=MODES
        )
    finally:
        xode.CONFIG["atol"], xode.CONFIG["rtol"] = saved
    h = np.sum([np.asarray(v, np.complex128) for v in by_mode.values()], axis=0)
    return h[:, f >= 20.0]


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Relative difference weighted by f^(-7/3), a stand-in for 1/PSD."""
    w = F20 ** (-7 / 3)
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2 * w) / np.sum(np.abs(b) ** 2 * w)))


@pytest.fixture
def released_xode():
    """XODE as released (tolerance 1e-3, no resampling) for a test, then dot-PE's."""
    xode_settings.set_xode_resample_points(None)
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = 1e-3
    yield
    xode_settings.install()


def _solve_ivp_capped(fun, t_span, y0, **kwargs):
    """Solver step capped at 1/1600 of the interval: the reference of
    ``research/rb-heavy-templates/`` (converged to 2e-4 against 1/3200). XODE's solver
    fails for LIGHT at tolerance 1e-7 (near-maximal aligned spins), so the reference
    tolerance is set per template."""
    kwargs["max_step"] = abs(t_span[1] - t_span[0]) / 1600
    return scipy.integrate.solve_ivp(fun, t_span, y0, **kwargs)


_integ_capped = types.ModuleType("integ_capped")
_integ_capped.__dict__.update(vars(scipy.integrate))
_integ_capped.solve_ivp = _solve_ivp_capped


REFERENCE_TOL = {"light": 1e-6, "heavy": 1e-7}


def use_reference_settings(name: str):
    precLib.integ = _integ_capped
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = REFERENCE_TOL[name]


@pytest.fixture
def reference_xode(request):
    """Reference settings (step cap 1/1600), then dot-PE's."""
    yield use_reference_settings
    xode_settings.install()


# ── Tests ──


def test_settings_installed_on_import():
    settings = xode_settings.get_xode_settings()
    assert settings["resample_points"] == xode_settings.XODE_RESAMPLE_POINTS
    assert precLib.integ.solve_ivp is xode_settings._solve_ivp_resampled
    assert xode.CONFIG["atol"] == xode.CONFIG["rtol"] == xode_settings.XODE_TOLERANCE


def test_set_none_restores_released():
    xode_settings.set_xode_resample_points(None)
    try:
        assert precLib.integ is scipy.integrate
        assert xode_settings.get_xode_settings()["resample_points"] is None
    finally:
        xode_settings.install()
    assert xode_settings.get_xode_settings()["resample_points"] is not None


@pytest.mark.parametrize("name, par", [("light", LIGHT), ("heavy", HEAVY)])
def test_close_to_reference(name, par, reference_xode):
    h = waveform(par, F15)
    reference_xode(name)
    ref = waveform(par, F15)
    assert np.all(np.isfinite(ref))
    assert rel_diff(h, ref) < TOL


def test_failed_integration_not_resampled(monkeypatch):
    """A solve that fails at every tolerance must reach XODE as a failure (as
    released: non-finite output), not be resampled into a finite waveform."""
    failed = types.SimpleNamespace(
        t=np.linspace(0, 1, 5), y=np.zeros((1, 5)), success=False, sol=lambda t: t
    )
    monkeypatch.setattr(xode_settings.scipy.integrate, "solve_ivp",
                        lambda *a, **k: failed)  # fmt: skip
    sol = xode_settings._solve_ivp_resampled(
        lambda t, y: [0.0], (0.0, 1.0), [0.0], rtol=1e-6, atol=1e-6
    )
    assert not sol.success
    assert len(sol.t) == 5


def test_stalling_solve_falls_back():
    """A solve whose step shrinks without end (singular right-hand side) is repeated
    at a looser tolerance instead of running indefinitely."""
    before = xode_settings.get_fallback_count()
    sol = xode_settings._solve_ivp_resampled(
        lambda t, y: [1 / (1 - t) ** 2], (0.0, 2.0), [0.0], rtol=1e-6, atol=1e-6
    )
    assert xode_settings.get_fallback_count() > before
    assert sol is not None


def test_start_frequency_independent():
    assert rel_diff(waveform(LIGHT, F15), waveform(LIGHT, F20)) < TOL


@pytest.mark.parametrize("name, par", [("light", LIGHT), ("heavy", HEAVY)])
def test_released_xode_shows_the_error(name, par, released_xode):
    """The same comparison with XODE as released fails: the tests above detect the
    bug."""
    h = waveform(par, F15)
    use_reference_settings(name)
    ref = waveform(par, F15)
    assert np.all(np.isfinite(ref))
    assert rel_diff(h, ref) > 1e-2


def test_bank_config_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="dot_pe.utils"):
        warn_xode_settings({"approximant": "IMRPhenomXODE"}, "old_bank")
    assert "no xode_settings" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dot_pe.utils"):
        warn_xode_settings(
            {"approximant": "IMRPhenomXODE",
             "xode_settings": xode_settings.get_xode_settings()}, "new_bank"
        )  # fmt: skip
        warn_xode_settings({"approximant": "IMRPhenomXPHM"}, "xphm_bank")
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING, logger="dot_pe.utils"):
        warn_xode_settings(
            {"approximant": "IMRPhenomXODE",
             "xode_settings": {"resample_points": 50, "atol": 1e-3, "rtol": 1e-3}},
            "other_bank",
        )  # fmt: skip
    assert "other_bank" in caplog.text
