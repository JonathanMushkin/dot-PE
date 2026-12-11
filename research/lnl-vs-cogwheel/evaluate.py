#!/usr/bin/env python
"""E1 and E2: dot-PE's log-likelihood of posterior samples along seven routes (0 to 6), and the
log-likelihood marginalized over distance and phase, exact and dot-PE's.

For each of 200 posterior samples of one run (`steps/design.md`, "Runs, samples and what is held
fixed"), (d|h) and (h|h) at 1 Mpc from:
0. exact: FFT-grid inner products with the run's `Posterior.json` likelihood, waveform from the
   event's f_min;
1. the same with the waveform computed from the bank's first frequency (union of the FFT grid and
   `fbin`);
2. cogwheel's relative binning of the `Posterior.json` likelihood (gridded `fbin`);
3. dot-PE's relative-binning arithmetic (`get_dh_hh_ieo`) on a fresh waveform at the gridded
   `fbin` and the sample's standardized parameters, with the dot-PE of `--dotpe`;
4. the same with the fresh waveform computed at the bank's `fbin`;
5. dot-PE's CPU evaluation from (i, e, o): stored bank waveform with the run's cached
   linear-free time shift, extrinsic sample e;
6. the stored `d_h_1Mpc`, `h_h_1Mpc`.
For E2, ln L̄ over the `n_phi` phases from route 0 (modes rotated), the run's value from the
stored columns, and route 5 as a check (`weights/design.md`).

Writes `<out>/samples_<event>_<run>.json`. The analysis repos are only read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
O4A = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4a-pe-paper")
O4B = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe/o4b-pe-paper")
CROSS_EVAL = O4B / "dev/bestfit_offset/cross_eval_{event}_{run}_posterior.json"
WF_PARAMS = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota", "l1",
             "l2", "f_ref", "ra", "dec", "psi", "phi_ref", "t_geocenter")  # fmt: skip
N_SAMPLES = 200
SEED = 0


# ── Helpers ──


def git_commit(path: Path) -> dict:
    """Commit and dirty flag (of `dot_pe/`) of the checkout at `path`."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "dot_pe")),
    }


def weighted_draws_positions(samples, n: int = N_SAMPLES, seed: int = SEED):
    """Positions of the rows of o4b-pe-paper `gallery.weighted_draws(samples, n, seed)`."""
    import numpy as np

    w = samples["weights"].to_numpy(float) if "weights" in samples else np.ones(len(samples))
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    k = int(min(n, np.count_nonzero(w)))
    rng = np.random.default_rng(seed)
    return rng.choice(len(samples), size=k, replace=False, p=w / w.sum())


def bank_folders(kw: dict) -> list[Path]:
    """Bank folders of a run, in bank_id order."""
    f = kw["bank_folder"]
    return [Path(x) for x in (f if isinstance(f, list) else [f])]


def bank_index(bank_id: str) -> int:
    """Integer index of a `bank_id` value ("bank_2" or "2")."""
    return int(str(bank_id).split("_")[-1])


# ── Main ──


def main_job(dotpe: Path, event: str, run: str, out: Path, n: int,
             rundir_root: Path = O4A / "artifacts/pe/dotpe") -> int:
    sys.path.insert(0, str(dotpe))
    import numpy as np
    import pandas as pd
    from cogwheel import skyloc_angles
    from cogwheel.likelihood import LookupTable
    from cogwheel.utils import read_json
    from lal import GreenwichMeanSiderealTime
    from scipy.special import logsumexp

    import dot_pe
    from dot_pe import config
    from dot_pe.coherent_processing import CoherentLikelihoodProcessor
    from dot_pe.likelihood_calculating import LinearFree
    from dot_pe.utils import waveform_generator_from_config
    from dot_pe.waveform_banks import get_waveform

    assert Path(dot_pe.__file__).resolve().is_relative_to(dotpe.resolve()), dot_pe.__file__
    rd = rundir_root / event / run
    kw = json.loads((rd / "run_kwargs.json").read_text())
    folders = bank_folders(kw)
    n_phi = int(kw["n_phi"])
    lk = read_json(rd / "Posterior.json").likelihood
    ed, par0, wfg = lk.event_data, lk.par_dic_0, lk.waveform_generator
    drift = np.atleast_1d(lk.asd_drift).astype(float)
    s = pd.read_feather(rd / "samples.feather")
    ext = pd.read_feather(rd / "extrinsic_samples.feather")
    pos = weighted_draws_positions(s, n)
    lookup = LookupTable()
    phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    m_arr = np.asarray(wfg.m_arr)
    fft_f = ed.frequencies[ed.fslice]
    norm = 4 * ed.df * drift**-2  # per detector
    gmst = GreenwichMeanSiderealTime(ed.tgps)
    summ = json.loads((rd / "summary_results.json").read_text())
    print(event, run, rd, "dot_pe from", dot_pe.__file__, "samples", len(pos), flush=True)

    result = {
        "event": event, "run": run, "rundir": str(rd), "dotpe": str(dotpe), **git_commit(dotpe),
        "detectors": list(ed.detector_names), "n_phi": n_phi, "asd_drift": drift.tolist(),
        "f_min_event": float(fft_f[0]), "samples": [],
    }  # fmt: skip
    clps, banks = {}, {}
    for j, p in enumerate(pos):
        row = s.iloc[p]
        bid = str(row["bank_id"])
        if bid not in clps:
            bf = folders[bank_index(bid)]
            cfg = json.loads((bf / "bank_config.json").read_text())
            fbin = np.array(cfg["fbin"])  # the bank's fbin
            lf = LinearFree(ed, waveform_generator_from_config(ed, cfg), par0, fbin)
            # LinearFree's fbin: gridded as Posterior.json's (cf980d7) or the bank's (the fix)
            lf_gridded = np.array_equal(np.asarray(lf.fbin), np.asarray(lk.fbin))
            if not (lf_gridded or np.array_equal(np.asarray(lf.fbin), fbin)):
                raise SystemExit(f"LinearFree fbin is neither the gridded nor the bank's ({bid})")
            result.setdefault("linearfree_fbin", {})[bid] = "gridded" if lf_gridded else "bank"
            result.setdefault("max_abs_bank_minus_gridded_fbin", {})[bid] = float(
                np.max(np.abs(fbin - np.asarray(lk.fbin))))  # fmt: skip
            clp = CoherentLikelihoodProcessor(
                bf / "intrinsic_sample_bank.feather", bf / "waveforms", n_phi,
                np.array(cfg["m_arr"]), lf, size_limit=int(kw["size_limit"]))  # fmt: skip
            if not np.allclose(np.atleast_1d(lf.asd_drift), drift, rtol=1e-6, atol=0):
                raise SystemExit(f"asd_drift differs: {lf.asd_drift} vs {drift}")
            cache_file = rd / "banks" / bid / "intrinsic_sample_processor_cache.json"
            if not cache_file.exists():
                cache_file = rd / "intrinsic_sample_processor_cache.json"
            cache = {int(k): float(v) for k, v in json.loads(cache_file.read_text()).items()}
            isp = clp.intrinsic_sample_processor
            isp.cached_dt_linfree_relative = dict(cache)  # route 5 uses the run's time shifts
            isp.use_cached_dt, isp.update_cached_dt = True, False
            grid15 = np.union1d(fft_f, fbin)
            clps[bid] = (clp, lf, bf, grid15, np.searchsorted(grid15, fft_f), cfg["approximant"],
                         cache, float(summ["per_bank_results"][bid]["N_k"]), fbin)  # fmt: skip
            banks[bid] = pd.read_feather(bf / "intrinsic_sample_bank.feather")
        clp, lf, bf, grid15, at_fft, approximant, cache, N_k, fbin_bank = clps[bid]
        isp = clp.intrinsic_sample_processor
        i, e, o = int(row["i"]), int(row["e"]), int(row["o"])
        par = {k: float(row[k]) for k in WF_PARAMS} | {"d_luminosity": 1.0}
        D = float(row["d_luminosity"])

        # Route 0, by mode: (d|h)_m per detector and (h|h)_mm' per detector, then all phases
        h_mdf = lk._get_h_f(par, by_m=True)
        dh_md = norm * np.sum(ed.blued_strain * np.conj(h_mdf), axis=-1)
        wh = h_mdf * ed.wht_filter
        hh_mmd = norm * np.einsum("mdf,ndf->mnd", wh, np.conj(wh))
        dh0 = float(np.sum(dh_md.real))
        hh0 = float(np.sum(hh_mmd.real))
        h_df = lk._get_h_f(par)
        dh0_direct = float(np.sum(np.real(lk._compute_d_h(h_df))))
        hh0_direct = float(np.sum(lk._compute_h_h(h_df)))
        rot_om = np.exp(1j * np.outer(phis - par["phi_ref"], m_arr))  # h_m(phi_o) / h_m(phi)
        dh_o_exact = np.einsum("md,om->o", dh_md, np.conj(rot_om)).real
        hh_o_exact = np.einsum("mnd,om,on->o", hh_mmd, rot_om, np.conj(rot_om)).real
        o2 = (o + n_phi // 4) % n_phi  # phase check at a second phase (weights design, conf. 1)
        h2 = lk._get_h_f(par | {"phi_ref": float(phis[o2])})
        dh_o2_direct = float(np.sum(np.real(lk._compute_d_h(h2))))
        hh_o2_direct = float(np.sum(lk._compute_h_h(h2)))

        # Route 1: waveform from the bank's first frequency, read at the FFT grid
        h15 = np.zeros_like(h_df)
        h15[..., ed.fslice] = wfg.get_strain_at_detectors(grid15, par)[..., at_fft]
        dh1 = float(np.sum(np.real(lk._compute_d_h(h15))))
        hh1 = float(np.sum(lk._compute_h_h(h15)))

        # Route 2: cogwheel's relative binning of the Posterior.json likelihood
        d2, h2b = lk._get_dh_hh_no_asd_drift(par)
        dh2 = float(np.sum(np.asarray(d2) * drift**-2))
        hh2 = float(np.sum(np.asarray(h2b) * drift**-2))

        # Route 3: dot-PE's arithmetic on a fresh waveform and the standardized parameters
        int_dic = {k: par[k] for k in ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n",
                                       "s2y_n", "iota")}  # fmt: skip
        amp_f, ph_f = get_waveform(lf.waveform_generator, int_dic, lf.fbin)
        std_ext = pd.DataFrame({
            "lat": [par["dec"]], "lon": [float(skyloc_angles.ra_to_lon(par["ra"], gmst))],
            "psi": [par["psi"]], "t_geocenter": [par["t_geocenter"]]})  # fmt: skip
        resp_f, ts_f = clp.extrinsic_sample_processor.get_components(std_ext, lf.fbin, ed.tcoarse)
        dh_f, hh_f = clp.likelihood_calculator.get_dh_hh_ieo(
            clp.dh_weights_dmpb, (amp_f * np.exp(1j * ph_f))[None], resp_f, ts_f,
            clp.hh_weights_dmppb, lf.asd_drift)  # fmt: skip
        dh3, hh3 = float(np.real(dh_f[0, 0, o])), float(np.real(hh_f[0, 0, o]))

        # Route 4: as route 3, with the waveform computed at the bank's fbin
        amp_b, ph_b = get_waveform(lf.waveform_generator, int_dic, fbin_bank)
        dh_b, hh_b = clp.likelihood_calculator.get_dh_hh_ieo(
            clp.dh_weights_dmpb, (amp_b * np.exp(1j * ph_b))[None], resp_f, ts_f,
            clp.hh_weights_dmppb, lf.asd_drift)  # fmt: skip
        dh4, hh4 = float(np.real(dh_b[0, 0, o])), float(np.real(hh_b[0, 0, o]))

        # Route 5: dot-PE's CPU evaluation from (i, e, o), with the run's cached time shift
        amp, ph = isp.load_amp_and_phase(clp.waveform_dir, np.array([i]))
        response_dpe, timeshift_dbe = clp.extrinsic_sample_processor.get_components(
            ext.iloc[[e]], lf.fbin, ed.tcoarse)  # fmt: skip
        dh_ieo, hh_ieo = clp.likelihood_calculator.get_dh_hh_ieo(
            clp.dh_weights_dmpb, amp * np.exp(1j * ph), response_dpe, timeshift_dbe,
            clp.hh_weights_dmppb, lf.asd_drift)  # fmt: skip
        dh_o_dotpe = np.real(dh_ieo[0, 0, :]).astype(float)
        hh_o_dotpe = np.real(hh_ieo[0, 0, :]).astype(float)
        dh5, hh5 = float(dh_o_dotpe[o]), float(hh_o_dotpe[o])

        # Linear-free time shift of template i recomputed now (steps design, confounder 2)
        amp_raw, ph_raw = isp._load_amp_and_phase(clp.waveform_dir, np.array([i]))
        _, dt_now = isp.get_relative_linfree_dt_from_waveform(amp_raw, ph_raw)

        # Route 6: stored
        dh6, hh6 = float(row["d_h_1Mpc"]), float(row["h_h_1Mpc"])

        def lnl(dh: float, hh: float) -> float:
            return dh / D - hh / (2 * D * D)

        def lnl_bar(dh_o, hh_o) -> float:
            return float(logsumexp(lookup.lnlike_marginalized(dh_o, hh_o)))

        lnl_bar_run = (float(row["ln_phase_marginalized_weight"])
                       - (float(row["ln_posterior"]) - float(row["lnl_marginalized"]))
                       + np.log(N_k))  # fmt: skip

        # Parameters of template i and extrinsic sample e against the sample's
        bank = banks[bid]
        bank_cols = [c for c in bank.columns if c != "log_prior_weights" and c in row.index]
        template_rel_diff = {
            c: float(abs(float(bank.iloc[i][c]) - float(row[c])) / max(abs(float(bank.iloc[i][c])), 1e-12))
            for c in bank_cols
        }  # fmt: skip
        ext_map = {c: ("t_geocenter_linfree" if c == "t_geocenter" else c) for c in ext.columns}
        extrinsic_abs_diff = {
            c: float(abs(float(ext.iloc[e][c]) - float(row[ext_map[c]])))
            for c in ext.columns
            if ext_map[c] in row.index and c not in ("weights", "log_prior_weights")
        }

        routes = {k: {"d_h_1Mpc": dh, "h_h_1Mpc": hh, "lnl": lnl(dh, hh)}
                  for k, (dh, hh) in enumerate(((dh0, hh0), (dh1, hh1), (dh2, hh2),
                                                 (dh3, hh3), (dh4, hh4), (dh5, hh5),
                                                 (dh6, hh6)))}  # fmt: skip
        rec = {
            "position": int(p), "bank_id": bid, "i": i, "e": e, "o": o, "d_luminosity": D,
            "mchirp": float(row["mchirp"]), "recorded_lnl": float(row["lnl"]),
            "routes": routes,
            "checks": {
                "route0_by_mode_minus_direct_dh": dh0 - dh0_direct,
                "route0_by_mode_minus_direct_hh": hh0 - hh0_direct,
                "phase_o2": int(o2),
                "rotated_minus_direct_lnl_at_o2": lnl(dh_o_exact[o2], hh_o_exact[o2])
                - lnl(dh_o2_direct, hh_o2_direct),
                "recorded_minus_route6_lnl": float(row["lnl"]) - routes[6]["lnl"],
                "dt_linfree_cached": cache.get(i),
                "dt_linfree_now": float(dt_now[0]),
                "t_linfree_minus_t_geocenter": float(row["t_geocenter_linfree"])
                - float(row["t_geocenter"]),
                "defaults_match": {k: bool(np.isclose(float(row[k]), float(config.DEFAULT_PARAMS_DICT[k])))
                                   for k in ("l1", "l2", "f_ref")},
            },
            "lnl_bar_exact": lnl_bar(dh_o_exact, hh_o_exact),
            "lnl_bar_run": float(lnl_bar_run),
            "lnl_bar_route5": lnl_bar(dh_o_dotpe, hh_o_dotpe),
            "ln_phase_marginalized_weight": float(row["ln_phase_marginalized_weight"]),
            "priority_tau": float(row["priority_tau"]),
            "template_rel_diff": template_rel_diff,
            "extrinsic_abs_diff": extrinsic_abs_diff,
        }  # fmt: skip
        rec["delta_e2"] = rec["lnl_bar_exact"] - rec["lnl_bar_run"]
        result["samples"].append(rec)
        r = routes
        print(f"{j:3d} i {i:7d} e {e:5d} o {o:3d}  lnL route 0..6 "
              + " ".join(f"{r[k]['lnl']:8.3f}" for k in range(7))
              + f"  recorded {rec['recorded_lnl']:8.3f}  delta_e2 {rec['delta_e2']:+.3f}",
              flush=True)  # fmt: skip
        c = rec["checks"]
        if abs(c["rotated_minus_direct_lnl_at_o2"]) > 1e-6:
            raise SystemExit(f"phase rotation check failed: {c}")
        if (abs(c["route0_by_mode_minus_direct_dh"]) > 1e-9 * abs(dh0_direct)
                or abs(c["route0_by_mode_minus_direct_hh"]) > 1e-9 * abs(hh0_direct)):
            raise SystemExit(f"route 0 by mode differs from direct: {c}")
        if abs(c["recorded_minus_route6_lnl"]) > 1e-6:
            raise SystemExit(f"recorded lnl differs from route 6: {c}")
        if not all(c["defaults_match"].values()):
            raise SystemExit(f"l1, l2 or f_ref differ from config defaults: {c}")
        if c["dt_linfree_cached"] is None or abs(
            c["t_linfree_minus_t_geocenter"] - c["dt_linfree_cached"]
        ) > 1e-9:
            raise SystemExit(f"time mapping differs from the cached time shift: {c}")

    result["approximant"] = sorted({v[5] for v in clps.values()})
    ce = Path(str(CROSS_EVAL).format(event=event, run=run))
    if ce.exists():
        prev = json.loads(ce.read_text())["dotpe"]
        result["cross_eval_check"] = {
            "file": str(ce),
            "n_compared": min(len(prev), len(result["samples"])),
            "max_abs_recorded_diff": max(
                abs(a["recorded_lnl"] - b["recorded_lnl"]) for a, b in zip(prev, result["samples"])
            ),
            "max_abs_exact_diff": max(
                abs(a["exact_dotpe"] - b["routes"][0]["lnl"]) for a, b in zip(prev, result["samples"])
            ),
        }  # fmt: skip
        print("cross_eval check", result["cross_eval_check"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"samples_{event}_{run}.json"
    path.write_text(json.dumps(result, indent=1))
    print(path)
    cc = result.get("cross_eval_check")
    if cc and max(cc["max_abs_recorded_diff"], cc["max_abs_exact_diff"]) > 0.01:
        raise SystemExit(f"samples or exact values differ from cross_eval: {cc}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dotpe", type=Path, default=WORKTREE, help="dot-PE checkout to test")
    ap.add_argument("--event", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=N_SAMPLES, help="posterior samples (pilot: fewer)")
    ap.add_argument("--rundir-root", type=Path, default=O4A / "artifacts/pe/dotpe",
                    help="folder holding <event>/<run> (default: o4a-pe-paper production)")
    a = ap.parse_args()
    return main_job(a.dotpe, a.event, a.run, a.out, a.n, a.rundir_root)


if __name__ == "__main__":
    raise SystemExit(main())
