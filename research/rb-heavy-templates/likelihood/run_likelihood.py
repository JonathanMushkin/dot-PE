#!/usr/bin/env python
"""dot-PE log-likelihood with bank waveforms against the converged waveform (`design.md`).

For the first 50 of the 100 templates per bank of `../xode-tolerance/` (seed 0), each as drawn
(precessing) and with in-plane spins set to zero (control): Gaussian noise plus the converged
signal at network SNR 20, dot-PE's coherent-stage log-likelihood and the exact one of the
converged waveform. One JSON line per template is appended to `<out>/<bank>.jsonl`. The dot-PE
code is the checkout this script runs in (its commit is recorded).
"""

from __future__ import annotations

import argparse
import contextlib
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

from cogwheel import skyloc_angles  # noqa: E402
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
from dot_pe.utils import waveform_generator_from_config  # noqa: E402
from dot_pe.waveform_banks import get_waveform  # noqa: E402

N_TEMPLATES = 50
SNR = 20.0
TOL_CONV = 1e-6
CALL_LIMIT_S = 300
EXTRINSIC = {"ra": 1.0, "dec": 0.3, "psi": 0.5, "t_geocenter": 0.0, "phi_ref": 0.0}
INPLANE = ("s1x_n", "s1y_n", "s2x_n", "s2y_n")
EVENT_KWARGS = {"detector_names": "HL", "duration": 120.0,
                "asd_funcs": ["asd_H_O3", "asd_L_O3"], "tgps": 0.0, "fmin": 20.0,
                "fmax": 1600.0}  # fmt: skip


# ── Helpers ──


class CallTimeout(Exception):
    """A computation exceeded `CALL_LIMIT_S`."""


@contextlib.contextmanager
def time_limit(seconds: int):
    def handler(signum, frame):
        raise CallTimeout(f"exceeded {seconds} s")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


@contextlib.contextmanager
def xode_tolerance(tol: float):
    """Set XODE's tolerance for the block, then restore the value dot-PE runs with."""
    saved = (xode.CONFIG["atol"], xode.CONFIG["rtol"])
    xode.CONFIG["atol"] = xode.CONFIG["rtol"] = tol
    try:
        yield
    finally:
        xode.CONFIG["atol"], xode.CONFIG["rtol"] = saved


def inner(ed, a: np.ndarray, b: np.ndarray) -> float:
    """(a|b) summed over detectors."""
    return float(4 * ed.df * np.sum(np.real(a * b.conj()) * ed.wht_filter**2))


def evaluate(bank_cfg: dict, intr: dict, seed: int) -> dict:
    """Δ = lnL_dotPE − lnL_conv for one template in its own noise realization."""
    ed = EventData.gaussian_noise("", **EVENT_KWARGS, seed=seed)
    wfg = waveform_generator_from_config(ed, bank_cfg)
    wfg.n_cached_waveforms = 0
    fixed = {k: config.DEFAULT_PARAMS_DICT[k] for k in ("l1", "l2", "f_ref")}
    par = intr | fixed | EXTRINSIC | {"d_luminosity": 1.0}
    ref = par | dict.fromkeys(INPLANE, 0.0)
    noise = ed.strain.copy()

    # converged signal on the full grid, scaled to SNR
    h1 = np.zeros_like(ed.strain)
    with xode_tolerance(TOL_CONV):
        h1[:, ed.fslice] = wfg.get_strain_at_detectors(ed.frequencies[ed.fslice], dict(par))
    hh1 = inner(ed, h1, h1)
    distance = float(np.sqrt(hh1) / SNR)
    ed._set_strain(noise + h1 / distance)

    # dot-PE route, with dot-PE's XODE tolerance
    lf = LinearFree(ed, wfg, ref, np.array(bank_cfg["fbin"]))
    isp = IntrinsicSampleProcessor(lf)
    dh_w, hh_w = isp.get_summary()
    bank_row = {k: intr[k] for k in INTR}
    amp, phase = get_waveform(wfg, bank_row, lf.fbin, override_dic=config.DEFAULT_PARAMS_DICT)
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

    # exact route with the converged waveform
    dh_x, hh_x = inner(ed, ed.strain, h1), hh1

    def lnl(dh: float, hh: float) -> float:
        return dh / distance - hh / (2 * distance**2)

    return {"distance": distance,
            "dotpe": {"d_h_1Mpc": dh_rb, "h_h_1Mpc": hh_rb, "lnl": lnl(dh_rb, hh_rb)},
            "conv": {"d_h_1Mpc": dh_x, "h_h_1Mpc": hh_x, "lnl": lnl(dh_x, hh_x)},
            "delta": lnl(dh_rb, hh_rb) - lnl(dh_x, hh_x)}  # fmt: skip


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
              "xode_tolerance": [xode.CONFIG["atol"], xode.CONFIG["rtol"]],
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
        uid = 100 * bank_slot + k
        for label, tt, seed in (("control", intr | dict.fromkeys(INPLANE, 0.0), 5000 + uid),
                                ("drawn", intr, 1000 + uid)):
            try:
                with time_limit(CALL_LIMIT_S * 4):
                    entry[label] = evaluate(cfg, tt, seed)
            except Exception as exc:  # noqa: BLE001 - recorded, not dropped
                entry[label] = {"failed": repr(exc)}
        with path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        d = {lab: entry[lab].get("delta", np.nan) for lab in ("control", "drawn")}
        print(f"[{time.time() - t_start:6.0f} s] k {k:2d} index {i}: delta control "
              f"{d['control']:+.3f} drawn {d['drawn']:+.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
