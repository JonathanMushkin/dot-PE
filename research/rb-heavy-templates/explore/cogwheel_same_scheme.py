"""Exploration: cogwheel's likelihood with dot-PE's frequency bins.

For posterior rows of a dot-PE production run (read only), the log-likelihood at the row's
parameters and distance by six routes:

1. `stored`: the production value in samples.feather;
2. `dotpe`: dot-PE's coherent-stage route with this branch's code (reference-time fix in),
   as `research/rb-reference-time/coherent/run_rows.py`;
3. `cogwheel_dotpe_bins`: cogwheel `RelativeBinningLikelihood` with the bank bins (first bin
   15 Hz), i.e. the likelihood stored in the dot-PE run's Posterior.json;
4. `cogwheel_own_bins`: cogwheel `RelativeBinningLikelihood` with cogwheel's own bins
   (`pn_phase_tol` 0.05 from the event's frequency range, first bin 20 Hz), as the cogwheel
   production runs;
5. `exact_from_20`: full grid, waveform evaluated from the data's first frequency (20 Hz);
6. `exact_from_15`: full grid, waveform evaluated from 15 Hz; the data have zero weight
   below 20 Hz.

All routes share `par_dic_0`, the ASD drift and the waveform settings (IMRPhenomXODE with the
settings of the dot-PE checkout imported: before `dot_pe/xode_settings.py`, cogwheel's
tolerance 1e-3; after it, dot-PE's settings, applied to cogwheel's routes too). The `dotpe`
route uses the production bank's stored waveforms.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/rb-reference-time/coherent"))

from cogwheel.likelihood import RelativeBinningLikelihood  # noqa: E402
from cogwheel.utils import read_json  # noqa: E402
from run_rows import WF_PARAMS, bank_index, pick_rows  # noqa: E402

from dot_pe.coherent_processing import CoherentLikelihoodProcessor  # noqa: E402
from dot_pe.likelihood_calculating import LinearFree  # noqa: E402
from dot_pe.utils import waveform_generator_from_config  # noqa: E402

DOTPE = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper/"
             "artifacts/pe/dotpe")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"
PRIOR_ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
                  "rb-reference-time/e1_solution")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="", help="suffix of the output file")
    a = ap.parse_args()
    rd = DOTPE / a.event / a.run
    kw = json.loads((rd / "run_kwargs.json").read_text())
    lk = read_json(rd / "Posterior.json").likelihood  # cogwheel RB, bank bins
    ed, par0 = lk.event_data, lk.par_dic_0
    lk_own = RelativeBinningLikelihood(ed, lk.waveform_generator, par0, pn_phase_tol=0.05)
    s = pd.read_feather(rd / "samples.feather")
    ext = pd.read_feather(rd / "extrinsic_samples.feather")
    prior = PRIOR_ROWS / f"rows_{a.event}.json"
    picks = ({n: r["idx"] for n, r in json.loads(prior.read_text())["rows"].items()}
             if prior.exists() else pick_rows(s, a.event))
    f = ed.frequencies
    print(a.event, rd, "rows", len(picks), "bins: dot-PE from", lk.fbin[0],
          "cogwheel own from", lk_own.fbin[0], "n", len(lk.fbin), len(lk_own.fbin),
          flush=True)
    folders = [Path(x) for x in kw["bank_folder"]]
    clps, out = {}, {}
    for name, idx in picks.items():
        row = s.loc[idx]
        bid = str(row["bank_id"])
        if bid not in clps:
            bf = folders[bank_index(bid)]
            cfg = json.loads((bf / "bank_config.json").read_text())
            lf = LinearFree(ed, waveform_generator_from_config(ed, cfg), par0,
                            np.array(cfg["fbin"]))
            clps[bid] = (CoherentLikelihoodProcessor(
                bf / "intrinsic_sample_bank.feather", bf / "waveforms", int(kw["n_phi"]),
                np.array(cfg["m_arr"]), lf, size_limit=int(kw["size_limit"])), lf)
        clp, lf = clps[bid]
        i, e, o = int(row["i"]), int(row["e"]), int(row["o"])
        d = float(row["d_luminosity"])
        amp, ph = clp.intrinsic_sample_processor.load_amp_and_phase(clp.waveform_dir,
                                                                    np.array([i]))
        resp, ts = clp.extrinsic_sample_processor.get_components(ext.iloc[[e]], lf.fbin,
                                                                 ed.tcoarse)
        dh, hh = clp.likelihood_calculator.get_dh_hh_ieo(
            clp.dh_weights_dmpb, amp * np.exp(1j * ph), resp, ts, clp.hh_weights_dmppb,
            lf.asd_drift)
        dh, hh = float(np.real(dh[0, 0, o])), float(np.real(hh[0, 0, o]))
        par = {p: float(row[p]) for p in WF_PARAMS} | {"d_luminosity": d}
        h20 = lk._get_h_f(par)
        sel = f >= 15.0
        h15 = np.zeros_like(h20)
        h15[:, sel] = lk.waveform_generator.get_strain_at_detectors(f[sel], par)

        def exact(h: np.ndarray) -> float:
            return float(np.sum(np.real(lk._compute_d_h(h)))
                         - 0.5 * np.sum(lk._compute_h_h(h)))

        r = {"stored": float(row["lnl"]),
             "dotpe": dh / d - hh / (2 * d * d),
             "cogwheel_dotpe_bins": float(lk.lnlike(par)),
             "cogwheel_own_bins": float(lk_own.lnlike(par)),
             "exact_from_20": exact(h20),
             "exact_from_15": exact(h15),
             "inplane": float(np.hypot(row["s1x_n"], row["s1y_n"])
                              + np.hypot(row["s2x_n"], row["s2y_n"])),
             "bank_id": bid}
        out[name] = r
        print(f"{name:20s} " + " ".join(f"{k} {v:8.2f}" for k, v in r.items()
                                        if isinstance(v, float)), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cogwheel_same_scheme_{a.event}{a.tag}.json").write_text(json.dumps(
        {"event": a.event, "rundir": str(rd), "fbin_dotpe_first": float(lk.fbin[0]),
         "fbin_own_first": float(lk_own.fbin[0]), "rows": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
