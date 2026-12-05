#!/usr/bin/env python
"""dot-PE log-likelihood with bank waveforms against the signal's own waveform (`design.md`).

For the first 50 of the 100 templates per bank of `../xode-tolerance/` (seed 0), in one
Gaussian-noise realization per template, two evaluations of Δ = lnL_dotPE − lnL_exact at the
template's own parameters:
- "drawn": the signal is the template's converged waveform (XODE tolerance 1e-6);
- "control": the signal is the template's bank waveform (dot-PE's tolerance, start at the first
  bin frequency), so the waveform difference is zero and Δ is the relative-binning error.
One JSON line per template is appended to `<out>/<bank>.jsonl`. The dot-PE code is the
checkout this script runs in (its commit is recorded), and every XODE call made through
cogwheel's waveform generator is recorded with its tolerance and first frequency.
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
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "xode-tolerance"))

import cogwheel  # noqa: E402
from cogwheel import skyloc_angles, waveform  # noqa: E402
from cogwheel.data import EventData  # noqa: E402
from cogwheel.waveform_models import xode  # noqa: E402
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
TOL_CONV = 1e-6
EVAL_LIMIT_S = 1200
EXTRINSIC = {"ra": 1.0, "dec": 0.3, "psi": 0.5, "t_geocenter": 0.0, "phi_ref": 0.0}
INPLANE = ("s1x_n", "s1y_n", "s2x_n", "s2y_n")
EVENT_KWARGS = {"detector_names": "HL", "duration": 120.0,
                "asd_funcs": ["asd_H_O3", "asd_L_O3"], "tgps": 0.0, "fmin": 20.0,
                "fmax": 1600.0}  # fmt: skip


# ── Record of XODE calls ──

CALLS: list[dict] = []
_ORIGINAL = waveform.APPROXIMANTS["IMRPhenomXODE"]


def _recorded(f, *args, **kwargs):
    CALLS.append({"f0": float(f[0]), "n_f": int(len(f)), "atol": xode.CONFIG["atol"],
                  "rtol": xode.CONFIG["rtol"]})  # fmt: skip
    return _ORIGINAL.hplus_hcross_by_mode_func(f, *args, **kwargs)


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

    signal_kind "converged": the signal is XODE at tolerance 1e-6 on the data grid (from
    20 Hz). "bank": the signal is XODE at dot-PE's tolerance on the full grid from the first
    bin frequency, as the bank waveform, kept at the data's frequencies.
    """
    ed = EventData.gaussian_noise("", **EVENT_KWARGS, seed=seed)
    fbin = np.array(bank_cfg["fbin"])
    fixed = {k: config.DEFAULT_PARAMS_DICT[k] for k in ("l1", "l2", "f_ref")}
    par = intr | fixed | EXTRINSIC | {"d_luminosity": 1.0}
    ref = par | dict.fromkeys(INPLANE, 0.0)
    noise = ed.strain.copy()

    # template at the bins, as a bank stores it, with dot-PE's XODE tolerance (first, so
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
    h1 = np.zeros_like(ed.strain)
    CALLS.clear()
    if signal_kind == "converged":
        with xode_tolerance(TOL_CONV):
            h1[:, ed.fslice] = wfg_signal.get_strain_at_detectors(
                ed.frequencies[ed.fslice], dict(par))
    elif template_calls:
        from_bin = ed.frequencies >= fbin[0]
        with xode_tolerance(template_calls[0]["atol"], template_calls[0]["rtol"]):
            h1[:, from_bin] = wfg_signal.get_strain_at_detectors(
                ed.frequencies[from_bin], dict(par))
        in_data = np.zeros(len(ed.frequencies), bool)
        in_data[ed.fslice] = True
        h1[:, ~in_data] = 0.0  # no data weight outside the data band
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
           "signal_calls": signal_calls, "template_calls": template_calls}  # fmt: skip
    tol_f0 = {(c["atol"], c["rtol"], c["f0"]) for c in signal_calls}
    if not np.isfinite(out["delta"]):
        out["failed"] = "non-finite"
    elif not signal_calls or not template_calls:
        out["failed"] = "XODE call not recorded"
    elif signal_kind == "bank" and tol_f0 != {(c["atol"], c["rtol"], c["f0"])
                                              for c in template_calls}:
        out["failed"] = "control signal differs from the template's tolerance or start"
    elif signal_kind == "converged" and any(c["atol"] != TOL_CONV or c["rtol"] != TOL_CONV
                                            for c in signal_calls):
        out["failed"] = "signal not at the converged tolerance"
    return out


# ── Main ──


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=sorted(BANK_PATHS))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=N_TEMPLATES, help="exclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true",
                    help="allow templates 50-99 (not part of the results) for a pilot")
    a = ap.parse_args()
    assert Path(dot_pe.__file__).resolve().is_relative_to(REPO), dot_pe.__file__
    folder = BANKS / BANK_PATHS[a.bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    bank = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    idx = np.sort(np.random.default_rng(0).choice(len(bank), N_PER_BANK, replace=False))
    bank_slot = list(BANK_PATHS).index(a.bank)

    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                              text=True).stdout.strip()  # fmt: skip

    header = {"bank": a.bank, "host": socket.gethostname(), "commit": run("rev-parse", "HEAD"),
              "dirty": bool(run("status", "--porcelain", "dot_pe")),
              "xode_tolerance_at_start": [xode.CONFIG["atol"], xode.CONFIG["rtol"]],
              "cogwheel": [getattr(cogwheel, "__version__", "?"), cogwheel.__file__],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "dirty_research": bool(run("status", "--porcelain",
                                         "research/rb-heavy-templates/likelihood")),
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
