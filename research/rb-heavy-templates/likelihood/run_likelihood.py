#!/usr/bin/env python
"""dot-PE log-likelihood with bank waveforms against the signal's own waveform (`design.md`).

For the first 50 of the 100 templates per bank of `../xode-tolerance/` (seed 0), in one
Gaussian-noise realization per template, two evaluations of Δ = lnL_dotPE − lnL_exact at the
template's own parameters:
- "drawn": the signal is the template's converged waveform (XODE at tolerance 1e-7 with the
  solver step capped at 1/1600 of each interval, set by this script for the signal only);
- "control": the signal is the template's bank waveform (dot-PE's XODE settings, start at the
  first bin frequency), so the waveform difference is zero and Δ is the relative-binning error.
One JSON line per template is appended to `<out>/<bank>.jsonl`. The dot-PE code is the
checkout given by `--dotpe` (its commit is recorded), and every XODE call made through
cogwheel's waveform generator is recorded with its tolerance, first frequency, solver
(label), the length of each solve's output (`n_steps`: solver steps, or the number of
resampled points for dot-PE's resampled solver), each solve's success and tolerance, and
dot-PE's looser-tolerance repeats.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# dot-PE checkout under test, read before dot_pe is imported
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--dotpe", type=Path, required=True)
DOTPE = _pre.parse_known_args()[0].dotpe.resolve()
sys.path.insert(0, str(DOTPE))
sys.path.insert(0, str(HERE.parent / "xode-tolerance"))

import scipy.integrate  # noqa: E402

import cogwheel  # noqa: E402
from cogwheel import skyloc_angles, waveform  # noqa: E402
from cogwheel.data import EventData  # noqa: E402
from cogwheel.waveform_models import xode  # noqa: E402
from cogwheel.waveform_models.IMRPhenomXODE import precLib  # noqa: E402
from lal import GreenwichMeanSiderealTime  # noqa: E402
from run_tolerance import BANK_PATHS, BANKS, INTR, N_PER_BANK  # noqa: E402

import dot_pe  # noqa: E402
from dot_pe import config  # noqa: E402
from dot_pe.likelihood_calculating import LikelihoodCalculator, LinearFree  # noqa: E402
from dot_pe.sample_processing import (  # noqa: E402
    ExtrinsicSampleProcessor,
    IntrinsicSampleProcessor,
)
from dot_pe.utils import resolve_bank_modes, waveform_generator_from_config  # noqa: E402
from dot_pe.waveform_banks import get_waveform  # noqa: E402

N_TEMPLATES = 50
SNR = 20.0
TOL_CONV = 1e-7
TOL_CONV_FALLBACK = 1e-6  # if an ODE solve at TOL_CONV fails (near-maximal spins)
STEPS_CONV = 1600  # solver steps per interval for the converged signal
EVAL_LIMIT_S = 1200
EXTRINSIC = {"ra": 1.0, "dec": 0.3, "psi": 0.5, "t_geocenter": 0.0, "phi_ref": 0.0}
INPLANE = ("s1x_n", "s1y_n", "s2x_n", "s2y_n")
EVENT_KWARGS = {"detector_names": "HL", "duration": 120.0,
                "asd_funcs": ["asd_H_O3", "asd_L_O3"], "tgps": 0.0, "fmin": 20.0,
                "fmax": 1600.0}  # fmt: skip


# ── Converged-signal step cap (this script's own, for the signal only) ──


def _solve_ivp_conv(fun, t_span, y0, **kwargs):
    kwargs["max_step"] = abs(t_span[1] - t_span[0]) / STEPS_CONV
    return scipy.integrate.solve_ivp(fun, t_span, y0, **kwargs)


_INTEG_CONV = types.ModuleType("integ_converged")
_INTEG_CONV.__dict__.update(vars(scipy.integrate))
_INTEG_CONV.solve_ivp = _solve_ivp_conv


def solver_label() -> str | None:
    """XODE solver now installed: None for XODE as released, "cap:<K>" for this script's
    converged signal, "dotpe:<settings>" for dot-PE's (`dot_pe.xode_settings`), else
    "unknown"."""
    integ = precLib.integ
    if integ is scipy.integrate:
        return None
    if integ is _INTEG_CONV:
        return f"cap:{STEPS_CONV}"
    settings = getattr(dot_pe, "xode_settings", None)
    if settings is not None and any(integ is v for k, v in vars(settings).items()
                                    if k.startswith("_integ")):
        cfg = settings.get_xode_settings()
        return "dotpe:" + ",".join(f"{k}={v}" for k, v in sorted(cfg.items())
                                   if k not in ("atol", "rtol"))
    return "unknown"


@contextlib.contextmanager
def converged_solver(tol: float = TOL_CONV):
    """XODE at `tol` with STEPS_CONV for the block, then the settings dot-PE runs with."""
    saved = precLib.integ
    precLib.integ = _INTEG_CONV
    try:
        with xode_tolerance(tol):
            yield
    finally:
        precLib.integ = saved


# ── Record of XODE calls ──

CALLS: list[dict] = []
_ORIGINAL = waveform.APPROXIMANTS["IMRPhenomXODE"]


def _recorded(f, *args, **kwargs):
    """The XODE call, recorded with its settings and, per solve, the length of the
    output (solver steps, or resampled points), success and requested tolerance."""
    installed = precLib.integ
    n_steps, success, rtols = [], [], []

    def counted(*a, **kw):
        rtols.append(kw.get("rtol"))
        sol = installed.solve_ivp(*a, **kw)
        n_steps.append(len(sol.t))
        success.append(bool(sol.success))
        return sol

    proxy = types.ModuleType("integ_counted")
    proxy.__dict__.update(vars(installed))
    proxy.solve_ivp = counted
    call = {"f0": float(f[0]), "n_f": int(len(f)), "atol": xode.CONFIG["atol"],
            "rtol": xode.CONFIG["rtol"], "solver": solver_label(),
            "n_steps": n_steps, "solver_success": success, "solve_rtol": rtols}  # fmt: skip
    CALLS.append(call)
    settings = getattr(dot_pe, "xode_settings", None)
    fallbacks = getattr(settings, "get_fallback_count", lambda: 0)
    before = fallbacks()
    precLib.integ = proxy
    try:
        return _ORIGINAL.hplus_hcross_by_mode_func(f, *args, **kwargs)
    finally:
        precLib.integ = installed
        call["fallbacks"] = fallbacks() - before  # dot-PE's looser-tolerance repeats
        # XODE retries with a smaller tolerance on its own (waveLib `while not all_finite`,
        # precLib `resolution_flag`); a first attempt solves at rtol, 2 rtol and 4 rtol
        nominal = {call["rtol"] * m for m in (1, 2, 4)}
        call["retried"] = any(not any(np.isclose(r, x, rtol=1e-6, atol=0) for x in nominal)
                              for r in rtols)
        call["cap_short"] = (call["solver"] == f"cap:{STEPS_CONV}"
                             and max(n_steps, default=0) < STEPS_CONV)


waveform.APPROXIMANTS["IMRPhenomXODE"] = _ORIGINAL._replace(
    hplus_hcross_by_mode_func=_recorded
)


# ── Helpers ──


class EvalTimeout(Exception):
    """An evaluation exceeded `EVAL_LIMIT_S`."""


@contextlib.contextmanager
def time_limit(seconds: int):
    def handler(signum, frame):
        raise EvalTimeout(f"exceeded {seconds} s")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


@contextlib.contextmanager
def xode_tolerance(atol: float, rtol: float | None = None):
    """Set XODE's tolerances for the block, then restore the values dot-PE runs with."""
    saved = (xode.CONFIG["atol"], xode.CONFIG["rtol"])
    xode.CONFIG["atol"], xode.CONFIG["rtol"] = atol, atol if rtol is None else rtol
    try:
        yield
    finally:
        xode.CONFIG["atol"], xode.CONFIG["rtol"] = saved


def inner(ed, a: np.ndarray, b: np.ndarray) -> float:
    """(a|b) summed over detectors."""
    return float(4 * ed.df * np.sum(np.real(a * b.conj()) * ed.wht_filter**2))


def evaluate(bank_cfg: dict, intr: dict, seed: int, signal_kind: str) -> dict:
    """Δ = lnL_dotPE − lnL_exact for one template in its noise realization.

    signal_kind "converged": the signal is XODE at TOL_CONV (TOL_CONV_FALLBACK if a solve
    fails) with STEPS_CONV. "bank": the signal is XODE with dot-PE's settings, as the bank
    waveform. Both on the full grid from the first bin frequency, zero outside the data
    band. For
    "converged", the bank waveform is also computed, and its network error ε_det against the
    signal recorded.
    """
    ed = EventData.gaussian_noise("", **EVENT_KWARGS, seed=seed)
    fbin = np.array(bank_cfg["fbin"])
    fixed = {k: config.DEFAULT_PARAMS_DICT[k] for k in ("l1", "l2", "f_ref")}
    par = intr | fixed | EXTRINSIC | {"d_luminosity": 1.0}
    ref = par | dict.fromkeys(INPLANE, 0.0)
    noise = ed.strain.copy()

    # template at the bins, as a bank stores it, with dot-PE's XODE settings (first, so
    # that the control signal can use the tolerance this call recorded)
    wfg = waveform_generator_from_config(ed, bank_cfg)
    wfg.n_cached_waveforms = 0
    CALLS.clear()
    bank_row = {k: intr[k] for k in INTR}
    amp, phase = get_waveform(wfg, bank_row, fbin, override_dic=config.DEFAULT_PARAMS_DICT)
    template_calls = list(CALLS)

    # signal, with cogwheel's own waveform generator (no dot-PE code), no cache
    wfg_signal = waveform.WaveformGenerator.from_event_data(
        ed, bank_cfg["approximant"], harmonic_modes=resolve_bank_modes(bank_cfg)[0])
    wfg_signal.n_cached_waveforms = 0
    in_data = np.zeros(len(ed.frequencies), bool)
    in_data[ed.fslice] = True

    from_bin = ed.frequencies >= fbin[0]

    def signal_from_bin(context) -> np.ndarray:
        """Signal on the full grid from the first bin frequency (as the template), zero
        outside the data band."""
        h = np.zeros_like(ed.strain)
        with context:
            h[:, from_bin] = wfg_signal.get_strain_at_detectors(
                ed.frequencies[from_bin], dict(par))
        h[:, ~in_data] = 0.0  # no data weight outside the data band
        return h

    def bank_signal() -> np.ndarray:
        return signal_from_bin(
            xode_tolerance(template_calls[0]["atol"], template_calls[0]["rtol"]))

    h1 = np.zeros_like(ed.strain)
    CALLS.clear()
    eps_det, eps_calls, eps_failed = None, [], None
    conv_tol = None
    if signal_kind == "converged":
        for conv_tol in (TOL_CONV, TOL_CONV_FALLBACK):
            CALLS.clear()
            h1 = signal_from_bin(converged_solver(conv_tol))
            signal_calls = list(CALLS)
            if all(ok for c in signal_calls for ok in c["solver_success"]):
                break
        if template_calls:
            CALLS.clear()
            try:
                h_bank = bank_signal()
                eps_det = float(np.sqrt(inner(ed, h_bank - h1, h_bank - h1)
                                        / inner(ed, h1, h1)))  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - recorded; Δ is kept
                eps_failed = repr(exc)
            eps_calls = list(CALLS)
    else:
        if template_calls:
            h1 = bank_signal()
        signal_calls = list(CALLS)
    hh1 = inner(ed, h1, h1)
    distance = float(np.sqrt(hh1) / SNR)
    ed._set_strain(noise + h1 / distance)

    # dot-PE route: summary weights from the data, template aligned to the reference
    lf = LinearFree(ed, wfg, ref, fbin)
    isp = IntrinsicSampleProcessor(lf)
    dh_w, hh_w = isp.get_summary()
    phase, dt_rel = isp.get_relative_linfree_dt_from_waveform(amp[None], phase[None])
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    ext = pd.DataFrame({
        "lat": [EXTRINSIC["dec"]],
        "lon": [skyloc_angles.ra_to_lon(EXTRINSIC["ra"], gmst)],
        "psi": [EXTRINSIC["psi"]],
        "t_geocenter": [EXTRINSIC["t_geocenter"] + float(dt_rel[0])],
    })  # fmt: skip
    resp, ts = ExtrinsicSampleProcessor(ed.detector_names).get_components(ext, lf.fbin,
                                                                          ed.tcoarse)
    calc = LikelihoodCalculator(n_phi=8, m_arr=np.array(bank_cfg["m_arr"]))
    dh_ieo, hh_ieo = calc.get_dh_hh_ieo(dh_w, amp * np.exp(1j * phase), resp, ts, hh_w,
                                        np.ones(len(ed.detector_names)))  # fmt: skip
    dh_rb, hh_rb = float(np.real(dh_ieo[0, 0, 0])), float(np.real(hh_ieo[0, 0, 0]))

    # exact route with the signal's own waveform
    dh_x, hh_x = inner(ed, ed.strain, h1), hh1

    def lnl(dh: float, hh: float) -> float:
        return dh / distance - hh / (2 * distance**2)

    out = {"distance": distance,
           "dotpe": {"d_h_1Mpc": dh_rb, "h_h_1Mpc": hh_rb, "lnl": lnl(dh_rb, hh_rb)},
           "exact": {"d_h_1Mpc": dh_x, "h_h_1Mpc": hh_x, "lnl": lnl(dh_x, hh_x)},
           "delta": lnl(dh_rb, hh_rb) - lnl(dh_x, hh_x),
           "eps_det": eps_det, "eps_failed": eps_failed, "conv_tol": conv_tol,
           "signal_calls": signal_calls, "template_calls": template_calls,
           "eps_calls": eps_calls}  # fmt: skip

    def settings(calls: list[dict]) -> set:
        return {(c["atol"], c["rtol"], c["f0"], c["solver"]) for c in calls}

    if not np.isfinite(out["delta"]):
        out["failed"] = "non-finite"
    elif not signal_calls or not template_calls:
        out["failed"] = "XODE call not recorded"
    elif signal_kind == "bank" and settings(signal_calls) != settings(template_calls):
        out["failed"] = "control signal differs from the template's XODE settings or start"
    elif signal_kind == "bank" and (sum(c["fallbacks"] for c in signal_calls)
                                    != sum(c["fallbacks"] for c in template_calls)):
        out["failed"] = "control signal differs from the template in dot-PE's repeats"
    elif signal_kind == "converged" and not all(
            ok for c in signal_calls for ok in c["solver_success"]):
        # XODE does not check the solver's status; a failed integration can give a
        # finite but wrong waveform (2026-12-06, tolerance 1e-7, near-maximal spins)
        out["failed"] = "ODE solver failed in the converged signal"
    elif signal_kind == "converged" and settings(signal_calls) != {
            (conv_tol, conv_tol, float(ed.frequencies[from_bin][0]), f"cap:{STEPS_CONV}")}:
        out["failed"] = "signal not at the converged settings"
    elif "unknown" in {c["solver"]
                       for c in signal_calls + template_calls + eps_calls}:
        out["failed"] = "XODE solver not identified"
    if eps_calls and settings(eps_calls) != settings(template_calls):
        out["eps_det"] = None
        out["eps_failed"] = "bank waveform for ε_det differs from the template's settings"
    return out


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(BANK_PATHS))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=N_TEMPLATES, help="exclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dotpe", type=Path, required=True,
                    help="dot-PE checkout under test (problem: without the fix; solution: with)")
    ap.add_argument("--pilot", action="store_true",
                    help="allow templates 50-99 (not part of the results) for a pilot")
    a = ap.parse_args()
    assert Path(dot_pe.__file__).resolve().is_relative_to(DOTPE), dot_pe.__file__
    folder = BANKS / BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    idx = np.sort(np.random.default_rng(0).choice(len(bank), N_PER_BANK, replace=False))
    bank_slot = list(BANK_PATHS).index(a.bank)

    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", str(DOTPE), *args], capture_output=True,
                              text=True).stdout.strip()  # fmt: skip

    header = {"bank": a.bank, "host": socket.gethostname(), "commit": run("rev-parse", "HEAD"),
              "dirty": bool(run("status", "--porcelain", "dot_pe")),
              "dotpe": str(DOTPE),
              "script_commit": subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
              "xode_tolerance_at_start": [xode.CONFIG["atol"], xode.CONFIG["rtol"]],
              "xode_solver_at_start": solver_label(),
              "cogwheel": [getattr(cogwheel, "__version__", "?"), cogwheel.__file__],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "run_tolerance_sha256": hashlib.sha256(
                  (HERE.parent / "xode-tolerance/run_tolerance.py").read_bytes()).hexdigest(),
              "dirty_research": bool(subprocess.run(
                  ["git", "-C", str(HERE), "status", "--porcelain", "."],
                  capture_output=True, text=True).stdout.strip()),
              "first": a.first, "last": a.last}  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.bank}.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps({"header": header}) + "\n")
    print(header, flush=True)
    t_start = time.time()
    for k in range(a.first, min(a.last, N_PER_BANK if a.pilot else N_TEMPLATES)):
        i = int(idx[k])
        intr = {c: float(bank.iloc[i][c]) for c in INTR}
        entry = {"index": i, "k": k, "params": intr}
        seed = 1000 + 100 * bank_slot + k
        for label, kind in (("control", "bank"), ("drawn", "converged")):
            try:
                with time_limit(EVAL_LIMIT_S):
                    entry[label] = evaluate(cfg, intr, seed, kind)
            except Exception as exc:  # noqa: BLE001 - recorded, not dropped
                entry[label] = {"failed": repr(exc)}
        with path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        d = {lab: entry[lab].get("delta", np.nan) for lab in ("control", "drawn")}
        tol = {lab: [c["atol"] for c in entry[lab].get("template_calls", [])]
               for lab in ("control", "drawn")}  # fmt: skip
        print(f"[{time.time() - t_start:6.0f} s] k {k:2d} index {i}: delta control "
              f"{d['control']:+.3f} drawn {d['drawn']:+.3f}  template tol {tol}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
