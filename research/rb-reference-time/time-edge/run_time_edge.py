#!/usr/bin/env python
"""E3: Δ, dot-PE minus exact log-likelihood, across the arrival-time prior (design.md).

For the largest-`bestfit_lnlike` row of three handoff runs, the extrinsic sample's and the
standardized `t_geocenter` move by the same shift. The arrival time in the prior's reference
detector covers [t0_refdet - dt0, t0_refdet + dt0] in 41 steps. Both routes are as in E1
(`../coherent/run_rows.py`).

Writes `<out>/time_edge.json`. The production rundirs are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coherent"))
from run_rows import WF_PARAMS, bank_folders, bank_index, git_commit  # noqa: E402

EVENTS = HERE.parent / "events.json"
RUNS = ("GW240531_040326", "GW240625_073331", "GW240615_160735")
N_STEPS = 41


def main_job(dotpe: Path, out: Path) -> int:
    sys.path.insert(0, str(dotpe))
    import numpy as np
    import pandas as pd
    from cogwheel import gw_utils
    from cogwheel.utils import read_json

    import dot_pe
    from dot_pe.coherent_processing import CoherentLikelihoodProcessor
    from dot_pe.likelihood_calculating import LinearFree
    from dot_pe.utils import waveform_generator_from_config

    assert Path(dot_pe.__file__).resolve().is_relative_to(dotpe.resolve())
    events = json.loads(EVENTS.read_text())
    result = {"dotpe": str(dotpe), **git_commit(dotpe), "runs": {}}
    for event in RUNS:
        rd = Path(events[event]["rundir"])
        kw = json.loads((rd / "run_kwargs.json").read_text())
        prior_kw = json.loads((rd / "Posterior.json").read_text())["init_kwargs"][
            "prior"
        ]["init_kwargs"]
        t0, dt0, ref_det = (
            prior_kw["t0_refdet"],
            prior_kw["dt0"],
            prior_kw["ref_det_name"],
        )
        lk = read_json(rd / "Posterior.json").likelihood
        ed, par0 = lk.event_data, lk.par_dic_0
        dets = list(ed.detector_names)
        s = pd.read_feather(rd / "samples.feather")
        ext = pd.read_feather(rd / "extrinsic_samples.feather")
        row = s.loc[int(s["bestfit_lnlike"].idxmax())]
        bid = str(row["bank_id"])
        bf = bank_folders(kw)[bank_index(bid)]
        cfg = json.loads((bf / "bank_config.json").read_text())
        lf = LinearFree(ed, waveform_generator_from_config(ed, cfg), par0,
                        np.array(cfg["fbin"]))  # fmt: skip
        clp = CoherentLikelihoodProcessor(
            bf / "intrinsic_sample_bank.feather", bf / "waveforms", int(kw["n_phi"]),
            np.array(cfg["m_arr"]), lf, size_limit=int(kw["size_limit"]))  # fmt: skip
        i, e, o = int(row["i"]), int(row["e"]), int(row["o"])
        # the fix's own reference arrival times (par_dic_0 | _ref_dic)
        tau_ref = clp.intrinsic_sample_processor.get_reference_arrival_times()
        amp, ph = clp.intrinsic_sample_processor.load_amp_and_phase(
            clp.waveform_dir, np.array([i]))  # fmt: skip
        x0 = ext.iloc[[e]].copy()
        delays = gw_utils.get_geocenter_delays(
            dets, x0["lat"].values, x0["lon"].values
        ).T[0]
        tau_e0 = delays + float(x0["t_geocenter"].values[0])
        ref_index = dets.index(ref_det)
        targets = np.linspace(t0 - dt0, t0 + dt0, N_STEPS)
        shifts = targets - tau_e0[ref_index]
        d = float(row["d_luminosity"])
        curve = []
        for t_shift in shifts:
            x = x0.copy()
            x["t_geocenter"] = x["t_geocenter"] + t_shift
            response_dpe, timeshift_dbe = clp.extrinsic_sample_processor.get_components(
                x, lf.fbin, ed.tcoarse)  # fmt: skip
            dh_ieo, hh_ieo = clp.likelihood_calculator.get_dh_hh_ieo(
                clp.dh_weights_dmpb, amp * np.exp(1j * ph), response_dpe, timeshift_dbe,
                clp.hh_weights_dmppb, lf.asd_drift)  # fmt: skip
            dh_c, hh_c = (
                float(np.real(dh_ieo[0, 0, o])),
                float(np.real(hh_ieo[0, 0, o])),
            )
            par = {p: float(row[p]) for p in WF_PARAMS}
            par["t_geocenter"] += t_shift
            h_f = lk._get_h_f(par | {"d_luminosity": 1.0})
            dh_x = float(np.sum(np.real(lk._compute_d_h(h_f))))
            hh_x = float(np.sum(lk._compute_h_h(h_f)))
            tau_e = tau_e0 + t_shift
            c = {"t_shift_ms": 1e3 * float(t_shift),
                 "arrival_ref_det_ms": 1e3 * float(tau_e[ref_index]),
                 "residual_offset_ms": 1e3 * float(np.max(np.abs(tau_e - tau_ref))),
                 "arrival_minus_ref_ms": 1e3 * float(tau_e[ref_index] - tau_ref[ref_index]),
                 "dotpe_lnl": dh_c / d - hh_c / (2 * d * d),
                 "exact_lnl": dh_x / d - hh_x / (2 * d * d)}  # fmt: skip
            c["delta"] = c["dotpe_lnl"] - c["exact_lnl"]
            curve.append(c)
            print(event, f"shift {c['t_shift_ms']:7.1f} ms residual "
                  f"{c['residual_offset_ms']:6.1f} ms exact {c['exact_lnl']:8.2f} "
                  f"delta {c['delta']:7.3f}", flush=True)  # fmt: skip
        result["runs"][event] = {"rundir": str(rd), "row": int(row.name), "t0_refdet": t0,
                                 "dt0": dt0, "ref_det": ref_det, "detectors": dets,
                                 "tau_ref_ms": [1e3 * float(t) for t in tau_ref],
                                 "curve": curve}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "time_edge.json").write_text(json.dumps(result, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return main_job(a.dotpe, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
