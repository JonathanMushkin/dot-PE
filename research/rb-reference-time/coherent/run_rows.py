#!/usr/bin/env python
"""E1: dot-PE coherent-stage log-likelihood against the exact one, per posterior row.

For each row (rules in `design.md`), at the row's drawn distance:
- dot-PE route: summary weights from `CoherentLikelihoodProcessor` (that is, `get_summary`) of the
  dot-PE checkout given by `--dotpe`, the response and time shift recomputed by
  `ExtrinsicSampleProcessor.get_components`, then `LikelihoodCalculator.get_dh_hh_ieo`;
- exact route: cogwheel's FFT-grid (d|h) and (h|h) at the row's standardized parameters, with
  the run's `Posterior.json` likelihood (as `o4b-pe-paper/dev/bestfit_offset/three_routes.py`).

Writes `<out>/rows_<event>.json`. The production rundirs are only read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVENTS = HERE.parent / "events.json"
THREE_ROUTES = Path(
    "/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4b-pe-paper/dev/"
    "bestfit_offset/three_routes.json"
)
WF_PARAMS = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota", "l1",
             "l2", "f_ref", "ra", "dec", "psi", "phi_ref", "t_geocenter")  # fmt: skip
N_DRAWN = 20


# ── Helpers ──


def git_commit(path: Path) -> dict:
    """Commit and dirty flag of the dot-PE checkout at `path`."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "dot_pe")),
    }


def bank_folders(kw: dict) -> list[Path]:
    """Bank folders of a run, in bank_id order."""
    f = kw["bank_folder"]
    return [Path(x) for x in (f if isinstance(f, list) else [f])]


def bank_index(bank_id: str) -> int:
    """Integer index of a `bank_id` value ("bank_2" or "2")."""
    return int(str(bank_id).split("_")[-1])


def pick_rows(s, event: str) -> dict[str, int]:
    """Row indices of `samples.feather` for one run (rules in design.md)."""
    import numpy as np

    pick = {"max_ln_posterior": int(s["ln_posterior"].idxmax()),
            "max_bestfit_lnlike": int(s["bestfit_lnlike"].idxmax())}  # fmt: skip
    if THREE_ROUTES.exists():
        prev = json.loads(THREE_ROUTES.read_text()).get(event, {}).get("rows", {})
        for name, r in prev.items():
            m = s.index[(s["bank_id"].astype(str) == str(r["bank_id"])) & (s["i"] == r["i"])
                         & (s["e"] == r["e"]) & (s["o"] == r["o"])]  # fmt: skip
            pick[f"handoff_{name}"] = int(m[0])
    w = s["weights"].to_numpy(float)
    p = w / w.sum()
    rng = np.random.default_rng(0)
    n = min(N_DRAWN, int(np.count_nonzero(p)))
    for j, idx in enumerate(rng.choice(len(s), n, replace=False, p=p)):
        pick[f"drawn_{j}"] = int(idx)
    seen, out = set(), {}
    for name, idx in pick.items():
        if idx not in seen:
            seen.add(idx)
            out[name] = idx
    return out


# ── Main ──


def main_job(dotpe: Path, event: str, out: Path) -> int:
    sys.path.insert(0, str(dotpe))
    import numpy as np
    import pandas as pd
    from cogwheel import gw_utils
    from cogwheel.utils import read_json

    import dot_pe
    from dot_pe.coherent_processing import CoherentLikelihoodProcessor
    from dot_pe.likelihood_calculating import LinearFree
    from dot_pe.utils import waveform_generator_from_config

    assert Path(dot_pe.__file__).resolve().is_relative_to(dotpe.resolve()), (
        dot_pe.__file__
    )
    ev = json.loads(EVENTS.read_text())[event]
    rd = Path(ev["rundir"])
    kw = json.loads((rd / "run_kwargs.json").read_text())
    folders = bank_folders(kw)
    lk = read_json(rd / "Posterior.json").likelihood
    ed, par0 = lk.event_data, lk.par_dic_0
    dets = list(ed.detector_names)
    tau_ref = np.ravel(gw_utils.time_delay_from_geocenter(
        tuple(dets), par0["ra"], par0["dec"], ed.tgps)) + par0["t_geocenter"]  # fmt: skip
    s = pd.read_feather(rd / "samples.feather")
    ext = pd.read_feather(rd / "extrinsic_samples.feather")
    picks = pick_rows(s, event)
    print(event, rd, "dot_pe from", dot_pe.__file__, "rows", len(picks), flush=True)

    result = {"event": event, "rundir": str(rd), "set": ev["set"], "dotpe": str(dotpe),
              **git_commit(dotpe), "detectors": dets,
              "tau_ref_ms": [1e3 * float(t) for t in tau_ref],
              "asd_drift_posterior": [float(x) for x in np.atleast_1d(lk.asd_drift)],
              "rows": {}}  # fmt: skip
    clps, banks = {}, {}
    for name, idx in picks.items():
        row = s.loc[idx]
        bid = str(row["bank_id"])
        if bid not in clps:
            bf = folders[bank_index(bid)]
            cfg = json.loads((bf / "bank_config.json").read_text())
            lf = LinearFree(ed, waveform_generator_from_config(ed, cfg), par0,
                            np.array(cfg["fbin"]))  # fmt: skip
            clp = CoherentLikelihoodProcessor(
                bf / "intrinsic_sample_bank.feather", bf / "waveforms", int(kw["n_phi"]),
                np.array(cfg["m_arr"]), lf, size_limit=int(kw["size_limit"]))  # fmt: skip
            clps[bid] = (clp, lf, bf)
            drift = np.atleast_1d(lf.asd_drift)
            if not np.allclose(drift, np.atleast_1d(lk.asd_drift), rtol=1e-6, atol=0):
                raise SystemExit(f"ASD drift differs: {drift} vs {lk.asd_drift}")
            result.setdefault("asd_drift_linearfree", {})[bid] = [
                float(x) for x in drift
            ]
        clp, lf, bf = clps[bid]
        i, e, o = int(row["i"]), int(row["e"]), int(row["o"])

        # dot-PE route
        amp, ph = clp.intrinsic_sample_processor.load_amp_and_phase(
            clp.waveform_dir, np.array([i]))  # fmt: skip
        response_dpe, timeshift_dbe = clp.extrinsic_sample_processor.get_components(
            ext.iloc[[e]], lf.fbin, ed.tcoarse)  # fmt: skip
        dh_ieo, hh_ieo = clp.likelihood_calculator.get_dh_hh_ieo(
            clp.dh_weights_dmpb, amp * np.exp(1j * ph), response_dpe, timeshift_dbe,
            clp.hh_weights_dmppb, lf.asd_drift)  # fmt: skip
        dh_c, hh_c = float(np.real(dh_ieo[0, 0, o])), float(np.real(hh_ieo[0, 0, o]))

        # exact route
        par = {p: float(row[p]) for p in WF_PARAMS}
        h_f = lk._get_h_f(par | {"d_luminosity": 1.0})
        dh_x = float(np.sum(np.real(lk._compute_d_h(h_f))))
        hh_x = float(np.sum(lk._compute_h_h(h_f)))

        # arrival time of extrinsic sample e per detector, after tcoarse
        x = ext.iloc[[e]]
        tau_e = (gw_utils.get_geocenter_delays(dets, x["lat"].values, x["lon"].values).T[0]
                 + float(x["t_geocenter"].values[0]))  # fmt: skip
        if bid not in banks:
            banks[bid] = pd.read_feather(bf / "intrinsic_sample_bank.feather")
        bank = banks[bid]
        bank_cols = [c for c in bank.columns if c != "log_prior_weights" and c in row]
        b_i = bank.iloc[i][bank_cols].to_numpy(float)
        r_i = row[bank_cols].to_numpy(float)
        template_rel_diff = {
            c: float(abs(b - r) / max(abs(b), 1e-12))
            for c, b, r in zip(bank_cols, b_i, r_i)
        }
        d = float(row["d_luminosity"])

        def lnl(dh: float, hh: float) -> float:
            return dh / d - hh / (2 * d * d)

        result["rows"][name] = {
            "idx": idx, "bank_id": bid, "i": i, "e": e, "o": o, "d_luminosity": d,
            "template_rel_diff": template_rel_diff,
            "tau_e_ms": [1e3 * float(t) for t in tau_e],
            "offset_ms": 1e3 * float(np.max(np.abs(tau_e))),
            "stored": {"d_h_1Mpc": float(row["d_h_1Mpc"]), "h_h_1Mpc": float(row["h_h_1Mpc"]),
                       "lnl": float(row["lnl"])},
            "dotpe": {"d_h_1Mpc": dh_c, "h_h_1Mpc": hh_c, "lnl": lnl(dh_c, hh_c)},
            "exact": {"d_h_1Mpc": dh_x, "h_h_1Mpc": hh_x, "lnl": lnl(dh_x, hh_x)},
        }  # fmt: skip
        r = result["rows"][name]
        r["delta"] = r["dotpe"]["lnl"] - r["exact"]["lnl"]
        r["deficit"] = 1 - dh_c / dh_x
        print(f"{name:22s} offset {r['offset_ms']:6.1f} ms  dotpe {r['dotpe']['lnl']:8.2f}  "
              f"exact {r['exact']['lnl']:8.2f}  delta {r['delta']:7.2f}", flush=True)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rows_{event}.json").write_text(json.dumps(result, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, required=True, help="dot-PE checkout to test")
    ap.add_argument("--event", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return main_job(a.dotpe, a.event, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
