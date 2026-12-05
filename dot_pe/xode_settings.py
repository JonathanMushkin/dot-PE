"""
IMRPhenomXODE solver settings used by dot-PE.

IMRPhenomXODE (vendored in cogwheel, ``cogwheel.waveform_models.IMRPhenomXODE``)
integrates the precession equations with ``scipy.integrate.solve_ivp`` and fits the
Euler angles with cubic splines through the solver's accepted steps only
(``precLib.wrap_ODE_fast_Euler_only``). The solver takes few steps (9 to 26 in heavy
templates), and the splines then misrepresent the angles: the waveform of a precessing
template changes by up to order 1 with the tolerance or the first requested frequency,
and does not converge as the tolerance is tightened (``research/rb-heavy-templates/``).

This module makes ``solve_ivp`` return its solution resampled from its own dense output
(``dense_output=True``) at ``XODE_RESAMPLE_POINTS`` evenly spaced points between its first
and last accepted step, so that XODE's splines have enough nodes; the solver's steps
and accuracy are still set by the tolerance, ``XODE_TOLERANCE``.

At a tight tolerance the solver can stall: for heavy templates whose reference
frequency is far above the ISCO frequency, the backward integration from ``f_ref``
starts where the precession equations become singular, and the step size shrinks
without end (XODE then retries with an even smaller tolerance). A solve that fails, or
that needs more than ``XODE_MAX_EVALS`` evaluations of the right-hand side, is
therefore repeated at a tolerance 10 times looser, up to ``XODE_FALLBACK_TOLERANCE``
(cogwheel's default); the number of such repeats is counted
(``get_fallback_count``). It is installed when ``dot_pe`` is
imported, by replacing the ``integ`` module reference of ``precLib`` with a copy of
``scipy.integrate`` whose ``solve_ivp`` does the resampling. It applies to every
IMRPhenomXODE call in the process, including cogwheel's own likelihoods, so that dot-PE
and cogwheel stay consistent. cogwheel's files are not changed.
"""

from __future__ import annotations

import types

import numpy as np
import scipy.integrate
from cogwheel.waveform_models import xode
from cogwheel.waveform_models.IMRPhenomXODE import precLib

# ── Settings ──

XODE_RESAMPLE_POINTS: int | None = 800
"""Points per integration interval at which the solution is resampled; None for XODE as
released. Chosen in ``research/rb-heavy-templates/`` (``explore/xode_max_step.py``)."""

XODE_TOLERANCE = 1e-6
"""atol = rtol passed to XODE (cogwheel's default is 1e-3). Chosen in
``research/rb-heavy-templates/``."""

XODE_MAX_EVALS = 20000
"""Right-hand-side evaluations after which a solve is abandoned and repeated at a
looser tolerance (a normal solve at 1e-6 takes a few hundred)."""

XODE_FALLBACK_TOLERANCE = 1e-3
"""Loosest tolerance of the repeats."""


# ── Resampled solver ──

_resample_points: dict[str, int | None] = {"value": None}
_fallbacks = {"count": 0}


class _TooManyEvaluations(Exception):
    """A solve exceeded ``XODE_MAX_EVALS`` right-hand-side evaluations."""


def _solve_limited(fun, t_span, y0, **kwargs):
    """``scipy.integrate.solve_ivp`` stopped after ``XODE_MAX_EVALS`` evaluations;
    None when stopped."""
    count = [0]

    def limited(t, y):
        count[0] += 1
        if count[0] > XODE_MAX_EVALS:
            raise _TooManyEvaluations
        return fun(t, y)

    try:
        return scipy.integrate.solve_ivp(limited, t_span, y0, **kwargs)
    except _TooManyEvaluations:
        return None


def _solve_ivp_resampled(fun, t_span, y0, **kwargs):
    """``scipy.integrate.solve_ivp``, with the solution resampled from its dense output
    at the set number of evenly spaced points between the first and the last accepted
    step (the last one is the terminal event's time if one fired). Event outputs are
    not changed.

    A solve that fails or exceeds ``XODE_MAX_EVALS`` evaluations is repeated at a
    10 times looser tolerance, up to ``XODE_FALLBACK_TOLERANCE``; the last attempt
    runs without the evaluation limit. A failed integration is not resampled, so that
    XODE sees the failure."""
    n = _resample_points["value"]
    kwargs["dense_output"] = True
    while True:
        loosest = (kwargs.get("rtol", 1e-3) >= XODE_FALLBACK_TOLERANCE
                   and kwargs.get("atol", 1e-6) >= XODE_FALLBACK_TOLERANCE)  # fmt: skip
        if loosest:
            sol = scipy.integrate.solve_ivp(fun, t_span, y0, **kwargs)
            break
        sol = _solve_limited(fun, t_span, y0, **kwargs)
        if sol is not None and sol.success:
            break
        _fallbacks["count"] += 1
        for key in ("rtol", "atol"):
            kwargs[key] = min(10 * kwargs.get(key, XODE_FALLBACK_TOLERANCE),
                              XODE_FALLBACK_TOLERANCE)  # fmt: skip
    if n is not None and sol.success and sol.sol is not None and len(sol.t) > 1:
        t = np.linspace(sol.t[0], sol.t[-1], n)
        sol.t, sol.y = t, sol.sol(t)
    return sol


def get_fallback_count() -> int:
    """Number of solves repeated at a looser tolerance in this process."""
    return _fallbacks["count"]


_integ_resampled = types.ModuleType("scipy_integrate_resampled")
_integ_resampled.__dict__.update(vars(scipy.integrate))
_integ_resampled.solve_ivp = _solve_ivp_resampled


def set_xode_resample_points(n: int | None) -> None:
    """
    Set the number of points at which XODE's ODE solution is resampled.

    Parameters
    ----------
    n : int or None
        Points per integration interval (at least 6, XODE's own minimum); None
        restores XODE as released.
    """
    if n is not None and n < 6:
        raise ValueError(f"resample points must be at least 6, got {n}")
    _resample_points["value"] = n
    precLib.integ = scipy.integrate if n is None else _integ_resampled


def get_xode_settings() -> dict:
    """
    IMRPhenomXODE settings in effect, as stored in ``bank_config.json``.

    Returns
    -------
    dict
        ``{"resample_points": int | None, "atol": float, "rtol": float}``;
        ``resample_points`` is None when XODE runs as released.
    """
    active = precLib.integ is _integ_resampled
    return {
        "resample_points": _resample_points["value"] if active else None,
        "atol": xode.CONFIG["atol"],
        "rtol": xode.CONFIG["rtol"],
    }


def install() -> None:
    """Apply dot-PE's settings: tolerance and resampling."""
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = XODE_TOLERANCE
    set_xode_resample_points(XODE_RESAMPLE_POINTS)


install()
