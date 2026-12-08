"""Stage 5 on the GPU: one bank's coherent stage, the device counterpart of the
per-bank body of ``dot_pe.mp_inference._run_coherent_mp``.

Differences from the CPU stage:

1. no ``mp_coherent_setup_<bank>`` directory is written; the summary weights come from
   one ``CoherentLikelihoodProcessor`` built in memory;
2. the linear-free time shifts of the selected templates are fitted on the device (same
   fit, same likelihood as ``precompute_coherent_setup``), from resident waveforms, or
   from waveforms streamed once from disk in i-block-aligned chunks when the residency
   is off or over its cap;
3. the per-bank merge (concatenate, keep ``size_limit`` rows by ``bestfit_lnlike`` or
   ``priority_key``, track the largest dropped key) runs on the device.

The outputs (``banks/<bank>/prob_samples.feather``,
``intrinsic_sample_processor_cache.json`` and the per-bank result dict) are those of
the CPU stage.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .coherent import CoherentGPU
from .incoherent import linfree_dt

if TYPE_CHECKING:
    import cupy as cp
    from cogwheel.data import EventData
    from dot_pe.likelihood_calculating import LinearFree

    from .lookup_table import GPULookupTable

INT_COLS = ("i", "e", "o")


# ── setup ─────────────────────────────────────────────────────────────────


def coherent_setup_in_memory(
    *,
    bank_path: str | Path,
    event_data: EventData,
    par_dic_0: dict,
    fbin: np.ndarray,
    approximant: str,
    m_arr: np.ndarray,
    n_phi: int,
    size_limit: int,
    max_bestfit_lnlike_diff: float,
    n_selected: int,
    blocksize: int,
    rundir: str | Path,
) -> tuple[dict, LinearFree]:
    """
    The dict ``thin_coherent.load_thin_setup`` returns, without writing or reading a
    setup directory.

    Parameters
    ----------
    bank_path
        Bank folder.
    event_data, par_dic_0, fbin, approximant, m_arr, n_phi, size_limit,
    max_bestfit_lnlike_diff
        As in ``thin_coherent.precompute_coherent_setup``.
    n_selected
        Number of selected templates (sets ``max_output_per_block``).
    blocksize
        Templates per i-block.
    rundir
        Run directory, with ``extrinsic_samples.feather``, ``response_dpe.npy`` and
        ``timeshift_dbe.npy``.

    Returns
    -------
    setup
        The setup dict; ``dt_linfree`` is left for the caller to fill.
    likelihood_linfree
        The ``LinearFree`` likelihood the summary weights come from.
    """
    from dot_pe import thin_coherent
    from dot_pe.coherent_processing import CoherentLikelihoodProcessor
    from dot_pe.likelihood_calculating import LinearFree
    from dot_pe.utils import waveform_generator_from_config

    bank_path = Path(bank_path)
    bank_config = json.load(open(bank_path / "bank_config.json"))
    wfg = waveform_generator_from_config(event_data, bank_config)
    lk = LinearFree(event_data, wfg, par_dic_0, fbin)
    clp = CoherentLikelihoodProcessor(
        bank_path / "intrinsic_sample_bank.feather",
        bank_path / "waveforms",
        n_phi,
        m_arr,
        lk,
        size_limit=size_limit,
        max_bestfit_lnlike_diff=max_bestfit_lnlike_diff,
    )
    n_blocks = -(-n_selected // blocksize)
    extrinsic_df = pd.read_feather(Path(rundir) / "extrinsic_samples.feather")
    setup = {
        "dh_weights_dmpb": clp.dh_weights_dmpb,
        "hh_weights_dmppb": clp.hh_weights_dmppb,
        "asd_drift": lk.asd_drift,
        "fbin": np.asarray(fbin),
        "logw_i": clp.full_log_prior_weights_i,
        "response_dpe": np.load(Path(rundir) / "response_dpe.npy"),
        "timeshift_dbe": np.load(Path(rundir) / "timeshift_dbe.npy"),
        "log_prior_weights_e": extrinsic_df["log_prior_weights"].values,
        "n_phi": int(n_phi),
        "m_arr": np.asarray(m_arr),
        "max_bestfit_lnlike_diff": float(max_bestfit_lnlike_diff),
        "size_limit": int(size_limit),
        "max_output_per_block": int(
            max(thin_coherent.MIN_OUTPUT_PER_BLOCK, 2 * size_limit // max(1, n_blocks))
        ),
    }
    return setup, lk


def _top_k(cp, cols, rank, k):
    """Keep the k rows of largest `rank`; return (cols, largest dropped rank or
    -inf)."""
    n = len(rank)
    if n <= k:
        return cols, -np.inf
    order = cp.argsort(-rank)
    dropped = float(rank[order[k]])
    keep = order[:k]
    return {c: v[keep] for c, v in cols.items()}, dropped


# ── stage 5 for one bank ──────────────────────────────────────────────────


def coherent_bank_gpu(
    *,
    bank_id: str,
    bank_index: int,
    bank_path: str | Path,
    event_data: EventData,
    par_dic_0: dict,
    fbin: np.ndarray,
    approximant: str,
    m_arr: np.ndarray,
    n_phi: int,
    n_ext: int,
    n_int_k: int,
    inds: np.ndarray,
    h_raw_scaled: cp.ndarray | None,
    h_scale: float,
    blocksize: int,
    size_limit: int,
    max_bestfit_lnlike_diff: float,
    rundir: str | Path,
    bank_rundir: str | Path,
    row_selection: str,
    selection_seed: int | None,
    selected_lnlikes: np.ndarray | None = None,
    lookup: GPULookupTable | None = None,
    timings: dict | None = None,
    stream_blocks: int = 64,
    reader_threads: int = 32,
) -> dict:
    """
    Coherent stage (stage 5) of one bank on the GPU.

    Parameters
    ----------
    bank_id
        Bank name.
    bank_index
        Position of the bank among the run's banks (seeds its random streams).
    bank_path
        Bank folder.
    event_data, par_dic_0, fbin, approximant, m_arr, n_phi, n_ext, size_limit,
    max_bestfit_lnlike_diff, row_selection
        As in ``mp_inference.run``.
    n_int_k
        Number of templates of the bank (sets N_k = n_phi * n_ext * n_int_k).
    inds
        Selected template indices, sorted.
    h_raw_scaled
        (n_sel, m, p, b) device complex64 of the raw waveforms times ``h_scale``,
        rows aligned with ``inds``. None: stream them from the bank files in chunks
        of ``stream_blocks`` i-blocks.
    h_scale
        Scale of the stored waveforms.
    blocksize
        Templates per i-block, and extrinsic samples per block of the running
        threshold.
    rundir
        Run directory (extrinsic samples, response and time-shift arrays).
    bank_rundir
        Output folder of the bank, ``<rundir>/banks/<bank_id>``.
    selection_seed
        Seed of the phase and priority-sampling draws (None: 0).
    selected_lnlikes
        Incoherent log-likelihoods of the selected templates (aligned with ``inds``),
        for the incoherent bound (``incoherent_bound_mask``); None disables it, as in
        the CPU stage.
    lookup
        Device lookup table (default: a new ``GPULookupTable``).
    timings
        If given, gets the entry ``5_coherent_<bank_id>`` with stage times [s].
    stream_blocks
        i-blocks per chunk when streaming from disk.
    reader_threads
        Reader threads when streaming from disk.

    Returns
    -------
    The per-bank result dict of ``mp_inference._run_coherent_mp``: ``bank_id``,
    ``lnZ_k``, ``lnZ_discarded_k``, ``N_k``, ``n_effective_k``, ``n_effective_i_k``,
    ``n_effective_e_k``, ``n_distance_marginalizations_k``, ``n_inds_used``.
    Writes ``prob_samples.feather`` and ``intrinsic_sample_processor_cache.json`` to
    ``bank_rundir``.
    """
    import cupy as cp
    from dot_pe import priority_sampling
    from dot_pe.base_sampler_free_sampling import get_n_effective_total_i_e
    from cogwheel.utils import exp_normalize

    t0 = time.perf_counter()
    bank_rundir = Path(bank_rundir)
    bank_rundir.mkdir(parents=True, exist_ok=True)
    inds = np.asarray(inds, np.int64)
    n_total = n_phi * n_ext * n_int_k
    if len(inds) == 0:
        from dot_pe.coherent_processing import CoherentLikelihoodProcessor as CLP

        empty = pd.DataFrame(columns=CLP.PROB_SAMPLES_COLS).astype(
            dict(zip(CLP.PROB_SAMPLES_COLS, CLP.PROB_SAMPLES_COLS_DTYPES))
        )
        empty.to_feather(bank_rundir / "prob_samples.feather")
        json.dump({}, open(bank_rundir / "intrinsic_sample_processor_cache.json", "w"))
        return {
            "bank_id": bank_id,
            "lnZ_k": -np.inf,
            "lnZ_discarded_k": -np.inf,
            "N_k": n_total,
            "n_effective_k": 0.0,
            "n_effective_i_k": 0.0,
            "n_effective_e_k": 0.0,
            "n_distance_marginalizations_k": 0,
            "n_inds_used": 0,
        }

    setup, lk = coherent_setup_in_memory(
        bank_path=bank_path,
        event_data=event_data,
        par_dic_0=par_dic_0,
        fbin=fbin,
        approximant=approximant,
        m_arr=m_arr,
        n_phi=n_phi,
        size_limit=size_limit,
        max_bestfit_lnlike_diff=max_bestfit_lnlike_diff,
        n_selected=len(inds),
        blocksize=blocksize,
        rundir=rundir,
    )
    t_setup = time.perf_counter() - t0

    fbin_d = cp.asarray(np.asarray(fbin, float))
    m2 = list(np.asarray(m_arr)).index(2)
    h0 = cp.asarray(np.asarray(lk._h2plus0_fbin, np.complex128))
    pw = cp.asarray(np.asarray(lk._polyfit_weights, float))
    setup.update(
        {
            "dt_linfree": np.zeros(len(setup["logw_i"])),
            "row_selection": row_selection,
            "ln_N_k": float(np.log(n_total)),
            "selection_seed": selection_seed,
            "bank_index": bank_index,
        }
    )
    if selected_lnlikes is not None:
        from dot_pe.likelihood_calculating import incoherent_lookup

        setup["incoherent_lnlike_i"] = incoherent_lookup(
            len(setup["logw_i"]), inds, selected_lnlikes
        )

    # Waveform chunks aligned with the i-blocks: the resident array, or a stream from
    # disk that reads each file once (when the residency is off or over its cap).
    chunk = blocksize * stream_blocks
    if h_raw_scaled is not None:
        chunks = (
            (s0, h_raw_scaled[s0 : s0 + chunk]) for s0 in range(0, len(inds), chunk)
        )
        source = "device-resident"
    else:
        from .bank import iter_selected

        chunks = iter_selected(
            bank_path, inds, chunk, h_scale=h_scale, threads=reader_threads
        )
        source = "disk stream"

    g = CoherentGPU(setup, blocksize_e=blocksize, lookup=lookup)
    use_priority = g.use_priority
    rank_col = priority_sampling.rank_col(g.row_selection)
    acc, tau_bank = None, -np.inf
    n_disc_total, n_dist_marg = 0, 0
    lse_terms, lsse_terms = [], []
    dt_h = np.empty(len(inds))
    t1 = time.perf_counter()
    for s0, hc in chunks:
        n_c = len(hc)
        dtc = linfree_dt(
            cp, hc[:, m2, 0].astype(cp.complex128) / h_scale, h0, pw, fbin_d
        )
        dt_h[s0 : s0 + n_c] = dtc.get()
        for b0 in range(0, n_c, blocksize):
            i_block = inds[s0 + b0 : s0 + min(b0 + blocksize, n_c)]
            n = len(i_block)
            h = (
                hc[b0 : b0 + n].astype(cp.complex128)
                / h_scale
                * cp.exp(
                    2j
                    * np.pi
                    * dtc[b0 : b0 + n, None, None, None]
                    * fbin_d[None, None, None, :]
                )
            )
            cols, n_disc, lse, lsse, n_dm = g.run_iblock(
                i_block, h=h, return_device=True
            )
            n_disc_total += n_disc
            n_dist_marg += n_dm
            lse_terms.append(lse)
            lsse_terms.append(lsse)
            acc = (
                cols
                if acc is None
                else {c: cp.concatenate([acc[c], cols[c]]) for c in acc}
            )
            if len(acc[rank_col]) > 2 * size_limit:
                acc, dropped = _top_k(cp, acc, acc[rank_col], size_limit)
                if use_priority:
                    tau_bank = max(tau_bank, dropped)
        del hc
    acc, dropped = _top_k(cp, acc, acc[rank_col], size_limit)
    if use_priority:
        tau_bank = max(tau_bank, dropped)
    t_blocks = time.perf_counter() - t1

    combined = pd.DataFrame(
        {
            c: (
                v.get().astype(np.int64)
                if c in INT_COLS
                else v.get().astype(np.float64)
            )
            for c, v in acc.items()
        }
    )
    if priority_sampling.has_weight_cols(g.row_selection):
        combined = priority_sampling.raise_tau(combined, tau_bank)
        combined["ln_priority_weight"] = priority_sampling.ln_priority_weight(
            combined, np.log(n_total)
        )
    else:
        combined["ln_priority_weight"] = 0.0
    ln_w = combined["ln_posterior"].values + combined["ln_priority_weight"].values
    combined["weights"] = exp_normalize(ln_w)
    combined.to_feather(bank_rundir / "prob_samples.feather")
    json.dump(
        {int(k): float(v) for k, v in zip(inds, dt_h)},
        open(bank_rundir / "intrinsic_sample_processor_cache.json", "w"),
    )

    from dot_pe.utils import safe_logsumexp

    ln_evidence = safe_logsumexp(ln_w) - np.log(n_total)
    ln_evidence_discarded = safe_logsumexp(lse_terms) - np.log(n_total)
    n_eff, n_eff_i, n_eff_e = get_n_effective_total_i_e(
        combined, assume_normalized=False
    )
    if timings is not None:
        timings[f"5_coherent_{bank_id}"] = {
            "cpu_setup": t_setup,
            "blocks": t_blocks,
            "source": source,
            "write": time.perf_counter() - t1 - t_blocks,
            "n_iblocks": -(-len(inds) // blocksize),
        }
    del g
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "bank_id": bank_id,
        "lnZ_k": ln_evidence,
        "lnZ_discarded_k": ln_evidence_discarded,
        "N_k": n_total,
        "n_effective_k": n_eff,
        "n_effective_i_k": n_eff_i,
        "n_effective_e_k": n_eff_e,
        "n_distance_marginalizations_k": n_dist_marg,
        "n_inds_used": len(inds),
    }
