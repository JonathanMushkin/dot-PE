#!/usr/bin/env python
"""Exploration: does a waveform depend on the first frequency it is evaluated from, on
many templates, with released XODE (tolerance 1e-3) and with dot-PE's settings
(`dot_pe/xode_settings.py`)?

Two modes:

1. `--bank NAME`: 100 templates of the bank drawn with `numpy.random.default_rng(1)` (a draw
   not used by the other experiments). Per template and setting: the waveform (plus and
   cross, summed over modes) on the 120 s grid from 15 Hz and from 20 Hz, and their
   noise-weighted relative difference on 20-1600 Hz (O3 H1 noise),
       eps_start = sqrt( (h15 - h20 | h15 - h20) / (h20 | h20) ).
2. `--event NAME --run RUN`: posterior rows of a dot-PE production run (read only), drawn
   by weight with `default_rng(0)`. Per row and setting: the log-likelihood at the row's
   parameters and distance on the full grid of the event data, with the waveform evaluated
   from 15 Hz and from 20 Hz (as `cogwheel_same_scheme.py`, `exact_from_15/20`).

Every XODE call is cut at 300 s and recorded as failed.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from cogwheel.data import EventData
from cogwheel.utils import read_json

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xode-tolerance"))
sys.path.insert(0, str(ROOT / "research/rb-reference-time/coherent"))

import run_tolerance as rt  # noqa: E402
from run_rows import WF_PARAMS  # noqa: E402

import dot_pe  # noqa: E402
from dot_pe import xode_settings as xs  # noqa: E402

assert Path(dot_pe.__file__).resolve().is_relative_to(ROOT), dot_pe.__file__
DOTPE = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/"
             "artifacts/pe/dotpe")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore/start_check"
STARTS = (15.0, 20.0)
CALL_LIMIT_S = 300


# ── Settings and calls ──


def use_setting(name: str) -> float:
    """Install the XODE setting `name`; return its tolerance."""
    if name == "dotpe":
        xs.install()
        return xs.XODE_TOLERANCE
    xs.set_xode_resample_points(None)
    return 1e-3


class CallTimeout(Exception):
    """An XODE call exceeded `CALL_LIMIT_S`."""


def _on_alarm(signum, frame):
    raise CallTimeout(f"call exceeded {CALL_LIMIT_S} s")


def limited(fun, *args):
    """`fun(*args)`, returning (value, None) or (None, error text)."""
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(CALL_LIMIT_S)
    try:
        v = fun(*args)
    except Exception as exc:  # noqa: BLE001 - every failure is recorded
        return None, repr(exc)
    finally:
        signal.alarm(0)
    if not np.all(np.isfinite(v)):
        return None, "non-finite values"
    return v, None


def header(extra: dict) -> dict:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    return {"header": {"host": socket.gethostname(), "commit": commit,
                       "dotpe_settings": xs.get_xode_settings()} | extra}  # fmt: skip


# ── Bank mode ──


def run_bank(bank: str) -> Path:
    folder = rt.BANKS / rt.BANK_PATHS[bank]
    cfg = json.loads((folder / "bank_config.json").read_text())
    modes = [tuple(m) for m in cfg["harmonic_modes"]]
    tab = pd.read_feather(folder / "intrinsic_sample_bank.feather")
    idx = np.sort(np.random.default_rng(1).choice(len(tab), 100, replace=False))
    ed = EventData.gaussian_noise("", detector_names="H", duration=rt.DURATION,
                                  asd_funcs=["asd_H_O3"], tgps=0.0, fmax=rt.F_MAX)  # fmt: skip
    f = ed.frequencies
    band = (f >= rt.BAND[0]) & (f <= rt.BAND[1])
    w = (ed.wht_filter[0] ** 2)[band]
    path = OUT / f"bank_{bank}.jsonl"
    with path.open("w") as fh:
        fh.write(json.dumps(header({"bank": bank, "seed": 1})) + "\n")
    t0 = time.time()
    for n, i in enumerate(idx):
        par = {k: float(tab.iloc[i][k]) for k in rt.INTR} | rt.FIXED
        e = {"index": int(i), "params": par, "eps_start": {}, "failed": {}}
        for name in ("released_1e-3", "dotpe"):
            tol = use_setting(name)
            h = {}
            for f0 in STARTS:
                sel = f >= f0
                full = np.zeros((2, len(f)), complex)
                v, err = limited(rt.xode_call, f[sel], par, modes, tol)
                if v is None:
                    e["failed"][f"{name}|{f0}"] = err
                    break
                full[:, sel] = v
                h[f0] = full[:, band]
            if len(h) == 2:
                e["eps_start"][name] = rt.epsilon(h[15.0], h[20.0], w)
        xs.install()
        with path.open("a") as fh:
            fh.write(json.dumps(e) + "\n")
        print(f"[{time.time() - t0:6.0f} s] {n + 1:3d}/100 index {i}: "
              f"eps_start {e['eps_start']} failed {list(e['failed'])}", flush=True)
    return path


# ── Event mode ──


def run_event(event: str, run: str, n_rows: int) -> Path:
    rd = DOTPE / event / run
    lk = read_json(rd / "Posterior.json").likelihood
    wfg, f = lk.waveform_generator, lk.event_data.frequencies
    s = pd.read_feather(rd / "samples.feather")
    p = s["weights"].to_numpy(float)
    rows = np.unique(np.random.default_rng(0).choice(len(s), n_rows, p=p / p.sum()))
    path = OUT / f"event_{event}_{run}.jsonl"
    with path.open("w") as fh:
        fh.write(json.dumps(header({"event": event, "run": run, "seed": 0,
                                    "n_drawn": n_rows, "n_unique": len(rows)})) + "\n")  # fmt: skip

    def exact(h: np.ndarray) -> float:
        return float(np.sum(np.real(lk._compute_d_h(h)))
                     - 0.5 * np.sum(lk._compute_h_h(h)))

    def strain(f0: float, par: dict) -> np.ndarray:
        wfg.n_cached_waveforms = wfg.n_cached_waveforms  # empties cogwheel's cache
        sel = f >= f0
        h = np.zeros((len(lk.event_data.detector_names), len(f)), complex)
        h[:, sel] = wfg.get_strain_at_detectors(f[sel], par)
        return h

    t0 = time.time()
    for n, j in enumerate(rows):
        row = s.iloc[j]
        par = {k: float(row[k]) for k in WF_PARAMS} | {
            "d_luminosity": float(row["d_luminosity"])}
        e = {"row": int(j), "m1": float(row["m1"]), "m2": float(row["m2"]),
             "stored": float(row["lnl"]), "lnl": {}, "failed": {}}  # fmt: skip
        for name in ("released_1e-3", "dotpe"):
            use_setting(name)
            for f0 in STARTS:
                h, err = limited(strain, f0, par)
                if h is None:
                    e["failed"][f"{name}|{f0}"] = err
                else:
                    e["lnl"][f"{name}|{f0}"] = exact(h)
        xs.install()
        with path.open("a") as fh:
            fh.write(json.dumps(e) + "\n")
        print(f"[{time.time() - t0:6.0f} s] {n + 1:3d}/{len(rows)} row {j}: "
              + " ".join(f"{k} {v:7.2f}" for k, v in e["lnl"].items())
              + f" failed {list(e['failed'])}", flush=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", choices=sorted(rt.BANK_PATHS))
    ap.add_argument("--event")
    ap.add_argument("--run", default="run_0")
    ap.add_argument("--rows", type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.bank:
        run_bank(a.bank)
    else:
        run_event(a.event, a.run, a.rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
