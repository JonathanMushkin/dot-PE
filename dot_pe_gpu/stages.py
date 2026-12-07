"""GPU stages of a dot-PE run: incoherent selection (stage 2) with waveform residency.

``Residency`` keeps raw waveforms h = amp exp(i phase) (no time shift) on the device,
stored as complex64 of h * H_SCALE (amplitudes near 1e-20 would otherwise reach
float32's subnormal range in products); ``finalize`` returns complex128 h. It keeps two
sets:

1. templates whose incoherent log-likelihood is within ``margin`` of the running maximum
   over all banks seen so far. With ``margin >= max_incoherent_lnlike_drop`` this holds
   every template the relative cross-bank threshold keeps, because the running maximum
   never exceeds the final one;
2. the ``top_n`` templates of largest incoherent log-likelihood over all banks, whatever
   the margin: stage 3 falls back to these when fewer than
   ``min_incoherent_survivors`` pass.

With ``max_bytes`` set, exceeding it drops all stored waveforms (``overflowed``);
``finalize`` then returns None and the coherent stage streams the selected waveforms
from disk.

The coherent stage then reads no waveform files. Non-finite per-detector
log-likelihoods are stored as -inf (the CPU would carry NaN into the sum).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .bank import bank_layout, iter_blocks
from .incoherent import IncoherentGPU

if TYPE_CHECKING:
    from pathlib import Path

    import cupy as cp
    from cogwheel.data import EventData

H_SCALE = 2.0**64  # exact power of two: scaling is lossless


# ── waveform residency ────────────────────────────────────────────────────


class Residency:
    """
    Device store of the waveforms that stage 5 may need, filled during stage 2.

    Parameters
    ----------
    margin
        Keep templates within ``margin`` of the running maximum incoherent
        log-likelihood (at least ``max_incoherent_lnlike_drop``).
    top_n
        Also keep the ``top_n`` templates of largest incoherent log-likelihood
        (``min_incoherent_survivors``).
    xp
        Array module, ``cupy`` (default) or ``numpy`` (CPU tests).
    max_bytes
        Cap on the stored bytes; None: no cap.
    """

    def __init__(
        self,
        margin: float,
        top_n: int = 100,
        xp=None,
        max_bytes: float | None = None,
    ):
        if xp is None:
            import cupy as xp
        self.xp = xp
        self.max_bytes = max_bytes  # None: no cap
        self.overflowed = False  # True once the cap was exceeded: no waveform is kept
        self.margin = float(margin)
        self.top_n = int(top_n)
        self.running_max = -np.inf
        # bank_id -> {"inds": [np arrays], "lnl": [np arrays], "h": [device arrays]}
        self.banks = {}
        self.top = {
            "bank": np.zeros(0, object),
            "inds": np.zeros(0, np.int64),
            "lnl": np.zeros(0),
            "h": None,
        }

    def offer(
        self, bank_id: str, inds: np.ndarray, lnl: np.ndarray, h_raw: cp.ndarray
    ) -> None:
        """
        Offer a batch of templates; keep those that may pass the cross-bank threshold.

        Parameters
        ----------
        bank_id
            Bank of the batch.
        inds
            (n,) template indices, host.
        lnl
            (n,) incoherent log-likelihoods, host.
        h_raw
            (n, m, p, b) raw waveforms, device, unscaled.
        """
        xp = self.xp
        if self.overflowed:
            return
        inds = np.asarray(inds, np.int64)
        lnl = np.where(np.isfinite(lnl), lnl, -np.inf)
        if np.isfinite(lnl).any():
            self.running_max = max(self.running_max, float(lnl.max()))
        hs = (h_raw * H_SCALE).astype(xp.complex64)
        keep = np.flatnonzero(lnl >= self.running_max - self.margin)
        b = self.banks.setdefault(bank_id, {"inds": [], "lnl": [], "h": []})
        if len(keep):
            b["inds"].append(inds[keep])
            b["lnl"].append(lnl[keep])
            b["h"].append(hs[xp.asarray(keep)])
        self._update_top(bank_id, inds, lnl, hs)
        self._prune()
        if self.max_bytes is not None and self.nbytes() > self.max_bytes:
            # Over the cap: drop everything; the coherent stage streams waveforms
            # from disk.
            self.overflowed = True
            self.banks = {}
            self.top = {
                "bank": np.zeros(0, object),
                "inds": np.zeros(0, np.int64),
                "lnl": np.zeros(0),
                "h": None,
            }

    def _update_top(self, bank_id, inds, lnl, hs):
        xp = self.xp
        if self.top_n <= 0:
            return
        n_new = min(self.top_n, len(lnl))
        cand = (
            np.argpartition(-lnl, n_new - 1)[:n_new]
            if n_new < len(lnl)
            else np.arange(len(lnl))
        )
        t = self.top
        bank = np.concatenate([t["bank"], np.full(len(cand), bank_id, object)])
        tinds = np.concatenate([t["inds"], inds[cand]])
        tlnl = np.concatenate([t["lnl"], lnl[cand]])
        th = (
            hs[xp.asarray(cand)]
            if t["h"] is None
            else xp.concatenate([t["h"], hs[xp.asarray(cand)]])
        )
        if len(tlnl) > self.top_n:
            k = np.argpartition(-tlnl, self.top_n - 1)[: self.top_n]
            bank, tinds, tlnl, th = bank[k], tinds[k], tlnl[k], th[xp.asarray(k)]
        self.top = {"bank": bank, "inds": tinds, "lnl": tlnl, "h": th}

    def _prune(self):
        xp = self.xp
        cut = self.running_max - self.margin
        for b in self.banks.values():
            for j in range(len(b["lnl"])):
                k = b["lnl"][j] >= cut
                if not k.all():
                    b["inds"][j], b["lnl"][j] = b["inds"][j][k], b["lnl"][j][k]
                    b["h"][j] = b["h"][j][xp.asarray(np.flatnonzero(k))]

    def finalize(
        self, bank_id: str, selected_inds: np.ndarray, scaled: bool = False
    ) -> cp.ndarray | None:
        """
        Waveforms of the selected templates of one bank; frees the rest of the bank.

        Parameters
        ----------
        bank_id
            Bank.
        selected_inds
            Template indices selected by stage 3.
        scaled
            Return the stored complex64 h * H_SCALE instead of complex128 h.

        Returns
        -------
        (n_sel, m, p, b) device array, rows in the order of ``selected_inds``; None if
        the residency overflowed or nothing is selected.

        Raises
        ------
        RuntimeError
            If a selected template is not stored.
        """
        xp = self.xp
        if self.overflowed:
            return None
        selected_inds = np.asarray(selected_inds, np.int64)
        b = self.banks.get(bank_id, {"inds": [], "lnl": [], "h": []})
        in_top = self.top["bank"] == bank_id
        parts_i = b["inds"] + [self.top["inds"][in_top]]
        parts_h = b["h"] + (
            [self.top["h"][xp.asarray(np.flatnonzero(in_top))]] if in_top.any() else []
        )
        inds = np.concatenate(parts_i) if parts_i else np.zeros(0, np.int64)
        # the top set may repeat margin-set entries
        inds, first = np.unique(inds, return_index=True)
        pos = np.searchsorted(inds, selected_inds)
        if len(selected_inds) and (
            pos.max() >= len(inds) or not np.array_equal(inds[pos], selected_inds)
        ):
            missing = np.setdiff1d(selected_inds, inds)
            raise RuntimeError(
                f"{bank_id}: {len(missing)} selected templates are not resident "
                f"(e.g. {missing[:5].tolist()})"
            )
        if not len(selected_inds):
            out = None
        else:
            h = xp.concatenate(parts_h)
            out = h[xp.asarray(first[pos])]
            if not scaled:
                out = out.astype(xp.complex128) / H_SCALE
        self.banks[bank_id] = {
            "inds": [],
            "lnl": [],
            "h": [],
        }  # free the rest of this bank
        return out

    def nbytes(self) -> int:
        """Bytes of stored waveforms."""
        n = sum(x.nbytes for b in self.banks.values() for x in b["h"])
        return n + (0 if self.top["h"] is None else self.top["h"].nbytes)


# ── stage 2 for one bank ──────────────────────────────────────────────────


def incoherent_bank_gpu(
    *,
    event_data: EventData,
    par_dic_0: dict,
    bank_folder: Path,
    fbin: np.ndarray,
    approximant: str,
    m_arr: np.ndarray,
    n_phi: int,
    n_t: int,
    n_int: int,
    preselected_indices: np.ndarray | None,
    size_limit: int,
    residency: Residency | None,
    bank_id: str,
    batch: int = 2048,
    threads: int = 32,
    timings: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Incoherent selection (stage 2) of one bank on the GPU, as
    ``mp_inference._collect_incoherent_mp``.

    Parameters
    ----------
    event_data, par_dic_0, fbin, approximant, m_arr, n_phi, n_t, size_limit
        As in ``mp_inference.run``.
    bank_folder
        Bank folder.
    n_int
        Number of templates to score (the first ``n_int``), unless
        ``preselected_indices`` is given.
    preselected_indices
        Templates to score instead; sorted and deduplicated here (the CPU keeps the
        given order; per-bank results are re-sorted).
    residency
        Waveform store for stage 5, or None.
    bank_id
        Bank name, for the residency and ``timings``.
    batch
        Templates per GPU batch.
    threads
        Reader threads.
    timings
        If given, gets the entry ``2_incoherent_<bank_id>`` with the setup, total and
        read-wait times [s].

    Returns
    -------
    inds
        (n,) scored template indices, sorted.
    lnlike_di
        (d, n) per-detector incoherent log-likelihoods; -inf where not finite.
    incoherent_lnlikes
        (n,) their sum over detectors.
    """
    import time

    from dot_pe.inference import _create_single_detector_processor

    t0 = time.perf_counter()
    sdps = [
        _create_single_detector_processor(
            event_data,
            det,
            par_dic_0,
            bank_folder,
            fbin,
            approximant,
            n_phi,
            m_arr,
            512,
            size_limit,
        )
        for det in event_data.detector_names
    ]
    g = IncoherentGPU(sdps, par_dic_0, n_t, n_phi, m_arr)
    t1 = time.perf_counter()
    wdir, blocksize, n_files = bank_layout(bank_folder)
    if preselected_indices is not None:
        # sorted, without repeats (the CPU keeps the given order; per-bank results are
        # re-sorted)
        want = np.unique(np.asarray(preselected_indices, int))
    else:
        want = np.arange(int(n_int))
    files = np.unique(want // blocksize)
    lnl_di = np.full((len(sdps), len(want)), -np.inf)
    t_wait = 0.0
    tw = time.perf_counter()
    for k, inds, amp, phase in iter_blocks(
        bank_folder, files, threads=threads, prefetch=threads
    ):
        t_wait += time.perf_counter() - tw
        m = np.isin(inds, want, assume_unique=True)
        if not m.all():
            inds, amp, phase = inds[m], amp[m], phase[m]
        pos = np.searchsorted(want, inds)
        for s in range(0, len(inds), batch):
            out, _, h_raw = g.run_batch(
                amp[s : s + batch],
                phase[s : s + batch],
                return_raw=residency is not None,
            )
            lnl_di[:, pos[s : s + batch]] = out
            if residency is not None:
                residency.offer(bank_id, inds[s : s + batch], out.sum(axis=0), h_raw)
        tw = time.perf_counter()
    if timings is not None:
        timings[f"2_incoherent_{bank_id}"] = {
            "cpu_setup": t1 - t0,
            "gpu_and_read": time.perf_counter() - t1,
            "waiting_for_reads": t_wait,
        }
    lnl_di = np.where(np.isfinite(lnl_di), lnl_di, -np.inf)
    return want, lnl_di, lnl_di.sum(axis=0)
