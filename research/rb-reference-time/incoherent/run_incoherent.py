#!/usr/bin/env python
"""E2: incoherent-stage per-detector maximum log-likelihood against the exact maximum.

For each template (bank, i) of E1's rows and each detector:
- dot-PE maximum: `inference.run_for_single_detector` of the checkout `--dotpe`, maximized over
  the time grid, the orbital-phase grid and the response-over-distance vector;
- exact maximum: the same maximization on the same grids, with (d|h_mp)(t) and (h_mp|h_m'p') from
  the FFT grid instead of the summary weights.

The maximization steps of `SingleDetectorProcessor.get_response_over_distance_and_lnlike` after
the inner products are copied in `maximize`. As a check, `maximize` applied to the binned inner
products must give the dot-PE maximum (field `replica_max_abs_diff`).

Writes `<out>/incoherent_<event>.json`. The production rundirs are only read.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coherent"))
from run_rows import bank_folders, bank_index, git_commit  # noqa: E402

EVENTS = HERE.parent / "events.json"


# ── Maximization (copied from single_detector.get_response_over_distance_and_lnlike) ──


def maximize(dh_impt, hh_iMpP, n_phi, m_arr, get_phasors):
    """lnlike_iot from complex (d|h_mp)(t) before the phasor and (h_mp|h_m'P) per mode pair.

    Parameters
    ----------
    dh_impt
        Complex inner products, shape (i, m, p, t), with the ASD drift applied.
    hh_iMpP
        Complex inner products per mode pair M, shape (i, M, p, P), with the ASD drift and the
        factor 2 of off-diagonal mode pairs applied.
    n_phi
        Number of orbital phases.
    m_arr
        Azimuthal mode numbers.
    get_phasors
        `single_detector._get_phasors`.

    Returns
    -------
    lnlike_iot
        Maximum over the response-over-distance vector, shape (i, o, t).
    """
    import numpy as np

    i, m, p, t = dh_impt.shape
    dh_phasor_mo, hh_phasor_Mo = get_phasors(n_phi, m_arr)
    dh_itpm = np.moveaxis(dh_impt, (1, 3), (3, 1))
    dh_itpo = (dh_itpm.reshape(i * t * p, m) @ dh_phasor_mo).real.reshape(
        i, t, p, n_phi
    )
    dh_iotp = np.moveaxis(dh_itpo, 3, 1)
    hh_ippM = np.moveaxis(hh_iMpP, (2, 3, 1), (1, 2, 3))
    hh_iopp = np.moveaxis((hh_ippM @ hh_phasor_Mo).real, (1, 2, 3), (2, 3, 1))
    det = (
        hh_iopp[..., 0, 0] * hh_iopp[..., 1, 1]
        - hh_iopp[..., 0, 1] * hh_iopp[..., 1, 0]
    )
    inv = np.empty_like(hh_iopp)
    inv[..., 0, 0] = hh_iopp[..., 1, 1] / det
    inv[..., 0, 1] = -hh_iopp[..., 0, 1] / det
    inv[..., 1, 0] = -hh_iopp[..., 1, 0] / det
    inv[..., 1, 1] = hh_iopp[..., 0, 0] / det
    r_iotp = np.einsum("iopP,iotP->iotp", inv, dh_iotp)
    return 0.5 * (r_iotp * dh_iotp).sum(axis=-1)


# ── Main ──


def main_job(dotpe: Path, event: str, rows_dir: Path, out: Path) -> int:
    sys.path.insert(0, str(dotpe))
    import numpy as np
    import pandas as pd
    from cogwheel import skyloc_angles
    from cogwheel.gw_utils import DETECTORS, get_geocenter_delays
    from cogwheel.utils import read_json

    import dot_pe
    from dot_pe import config, inference
    from dot_pe.single_detector import _get_phasors

    assert Path(dot_pe.__file__).resolve().is_relative_to(dotpe.resolve()), (
        dot_pe.__file__
    )
    ev = json.loads(EVENTS.read_text())[event]
    rd = Path(ev["rundir"])
    kw = json.loads((rd / "run_kwargs.json").read_text())
    folders = bank_folders(kw)
    lk = read_json(rd / "Posterior.json").likelihood
    ed, par0 = lk.event_data, lk.par_dic_0
    n_t = int(kw.get("n_t", 128))
    n_phi = int(kw.get("n_phi_incoherent") or kw["n_phi"])
    rows = json.loads((rows_dir / f"rows_{event}.json").read_text())["rows"]
    templates = sorted({(r["bank_id"], r["i"]) for r in rows.values()})
    print(
        event,
        rd,
        "dot_pe from",
        dot_pe.__file__,
        "templates",
        len(templates),
        flush=True,
    )

    result = {"event": event, "rundir": str(rd), "set": ev["set"], "dotpe": str(dotpe),
              **git_commit(dotpe), "n_t": n_t, "n_phi": n_phi, "values": []}  # fmt: skip
    for bid in sorted({b for b, _ in templates}):
        inds = np.array([i for b, i in templates if b == bid])
        bf = folders[bank_index(bid)]
        cfg = json.loads((bf / "bank_config.json").read_text())
        fbin, m_arr = np.array(cfg["fbin"]), np.array(cfg["m_arr"])
        bank = pd.read_feather(bf / "intrinsic_sample_bank.feather")
        for det in ed.detector_names:
            sdp = inference._create_single_detector_processor(
                ed, det, par0, bf, fbin, cfg["approximant"], n_phi, m_arr,
                int(kw["single_detector_blocksize"]), int(kw["size_limit"]))  # fmt: skip
            lnl_dotpe, h_impb = inference.run_for_single_detector(
                ed, det, par0, bf, inds, fbin, None, cfg["approximant"], n_phi,
                int(kw["single_detector_blocksize"]), m_arr, n_t, sdp=sdp)  # fmt: skip
            lk1, isp = sdp.likelihood, sdp.intrinsic_sample_processor
            ed1 = lk1.event_data
            drift2 = float(np.atleast_1d(lk1.asd_drift)[0]) ** -2
            m_inds, mp_inds = map(
                list,
                zip(*itertools.combinations_with_replacement(range(len(m_arr)), 2)),
            )
            offdiag = np.not_equal(m_inds, mp_inds)

            # time grid, as run_for_single_detector builds it
            lat, lon = skyloc_angles.cart3d_to_latlon(
                skyloc_angles.normalize(DETECTORS[det].location))  # fmt: skip
            pd_sky = sdp.transform_par_dic_by_sky_poisition(
                det, par0, lon, lat, ed1.tgps
            )
            delay = get_geocenter_delays(det, pd_sky["lat"], pd_sky["lon"])[0]
            t_grid = (np.arange(n_t) - n_t // 2) * ed1.times[1]
            t_grid += pd_sky["t_geocenter"] + ed1.tcoarse + delay

            # binned inner products -> replica check
            # the likelihood's fbin: cogwheel snaps the bank's fbin to the FFT grid
            fbin_lk = np.asarray(lk1.fbin)
            ts_bt = np.exp(-2j * np.pi * fbin_lk[:, None] * t_grid[None, :])
            dh_b = np.einsum("mpb,impb,bt->impt", sdp.dh_weights_dmpb[0], h_impb.conj(),
                             ts_bt.conj()) * drift2  # fmt: skip
            hh_b = np.einsum("MpPb,iMpb,iMPb->iMpP", sdp.hh_weights_dmppb[0],
                             h_impb[:, m_inds], h_impb.conj()[:, mp_inds]) * drift2  # fmt: skip
            replica = maximize(dh_b, hh_b, n_phi, m_arr, _get_phasors).max(axis=(1, 2))

            # exact inner products on the FFT grid
            fs = ed1.fslice
            f = ed1.frequencies[fs]
            blued = ed1.blued_strain[0, fs]
            wht2 = np.abs(ed1.wht_filter[0, fs]) ** 2
            e_ft = np.exp(2j * np.pi * f[:, None] * t_grid[None, :])
            for k, i in enumerate(inds):
                # completed as the bank completes them (waveform_banks.py)
                par = (config.DEFAULT_PARAMS_DICT | bank.iloc[i].to_dict()
                       | {"f_ref": cfg["f_ref"]})  # fmt: skip
                dt = isp.cached_dt_linfree_relative[i]
                # the bank's waveform call (waveform_banks.get_waveform), with the
                # linear-free shift applied as load_amp_and_phase applies it
                wfg = lk1.waveform_generator
                h_mpf = (wfg.get_hplus_hcross(f, par, by_m=True)
                         * np.exp(2j * np.pi * f * dt))  # fmt: skip
                h_mpb = (wfg.get_hplus_hcross(fbin, par, by_m=True)
                         * np.exp(2j * np.pi * fbin_lk * dt))  # fmt: skip
                bank_vs_fresh = float(np.max(np.abs(h_mpb - h_impb[k]))
                                      / np.max(np.abs(h_impb[k])))  # fmt: skip
                dh_x = (4 * ed1.df * drift2) * np.einsum(
                    "f,mpf,ft->mpt", blued, h_mpf.conj(), e_ft
                )
                hh_x = (4 * ed1.df * drift2) * np.einsum(
                    "f,Mpf,MPf->MpP", wht2, h_mpf[m_inds], h_mpf[mp_inds].conj()
                )
                hh_x[offdiag] *= 2
                exact = float(maximize(dh_x[None], hh_x[None], n_phi, m_arr,
                                       _get_phasors).max())  # fmt: skip
                tau_ref_d = float(t_grid[n_t // 2] - ed1.tcoarse)
                v = {"bank_id": bid, "i": int(i), "detector": det,
                     "tau_ref_ms": 1e3 * tau_ref_d, "dotpe": float(lnl_dotpe[k]),
                     "exact": exact, "delta_inc": float(lnl_dotpe[k]) - exact,
                     "deficit_inc": (exact - float(lnl_dotpe[k])) / exact,
                     "replica_max_abs_diff": float(abs(replica[k] - lnl_dotpe[k])),
                     "bank_vs_fresh_max_rel": bank_vs_fresh}  # fmt: skip
                result["values"].append(v)
                print(f"{bid} {i:8d} {det} tau_ref {v['tau_ref_ms']:6.1f} ms  dotpe "
                      f"{v['dotpe']:8.2f}  exact {exact:8.2f}  delta {v['delta_inc']:7.2f}  "
                      f"replica {v['replica_max_abs_diff']:.1e}  bank/fresh "
                      f"{bank_vs_fresh:.1e}", flush=True)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / f"incoherent_{event}.json").write_text(json.dumps(result, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, required=True, help="dot-PE checkout to test")
    ap.add_argument("--event", required=True)
    ap.add_argument(
        "--rows", type=Path, required=True, help="directory of E1 rows_*.json"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return main_job(a.dotpe, a.event, a.rows, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
