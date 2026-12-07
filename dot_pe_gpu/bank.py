"""Streaming reads of a dot-PE bank's waveform files, overlapped with GPU work.

A bank folder holds ``waveforms/amplitudes_block_{k}.npy`` and ``phase_block_{k}.npy``,
each (blocksize, n_modes, n_pol, n_fbin) float64 for the templates k*blocksize ...
(k+1)*blocksize-1. ``iter_blocks`` yields (k, template indices, amp, phase) in file
order. A thread pool reads up to ``prefetch`` files ahead; numpy file reads release the
GIL, so reads overlap with the caller's GPU work.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp


def bank_layout(bank_folder: str | Path) -> tuple[Path, int, int]:
    """
    Waveform directory, block size and number of waveform files of a bank.

    Parameters
    ----------
    bank_folder
        Bank folder, with ``bank_config.json`` and ``waveforms/``.

    Returns
    -------
    (waveform directory, templates per file, number of files).
    """
    bank_folder = Path(bank_folder)
    cfg = json.load(open(bank_folder / "bank_config.json"))
    wdir = bank_folder / "waveforms"
    n_files = len(list(wdir.glob("amplitudes_block_*.npy")))
    return wdir, int(cfg["blocksize"]), n_files


def _read(wdir, k):
    amp = np.load(wdir / f"amplitudes_block_{k}.npy")
    phase = np.load(wdir / f"phase_block_{k}.npy")
    return amp, phase


def iter_blocks(
    bank_folder: str | Path,
    files: Iterable[int] | None = None,
    threads: int = 8,
    prefetch: int = 8,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Read waveform files in order, ``prefetch`` files ahead on ``threads`` threads.

    Parameters
    ----------
    bank_folder
        Bank folder.
    files
        File numbers to read (default: all), in the order to yield them.
    threads
        Reader threads.
    prefetch
        Number of files read ahead of the one being yielded.

    Yields
    ------
    (k, inds, amp, phase): file number, its template indices, and its amplitudes
    and phases, (n, n_modes, n_pol, n_fbin) float64.
    """
    wdir, blocksize, n_files = bank_layout(bank_folder)
    files = list(range(n_files)) if files is None else list(files)
    with ThreadPoolExecutor(threads) as pool:
        futs = {}
        nxt = 0
        for j, k in enumerate(files):
            while nxt < len(files) and nxt < j + prefetch:
                futs[nxt] = pool.submit(_read, wdir, files[nxt])
                nxt += 1
            amp, phase = futs.pop(j).result()
            inds = np.arange(k * blocksize, k * blocksize + len(amp))
            yield k, inds, amp, phase


def load_selected(
    bank_folder: str | Path,
    inds: np.ndarray,
    h_scale: float = 2.0**64,
    threads: int = 8,
) -> tuple[cp.ndarray | None, float]:
    """
    Raw waveforms of the selected templates on the device.

    Reads only the files that hold them, through ``iter_blocks``.

    Parameters
    ----------
    bank_folder
        Bank folder.
    inds
        Template indices, sorted.
    h_scale
        Factor applied before the cast to complex64.
    threads
        Reader threads.

    Returns
    -------
    (h, h_scale): device complex64 (n, n_modes, n_pol, n_fbin) of
    amp * exp(i phase) * h_scale, rows in the order of ``inds`` (None if ``inds`` is
    empty), and the scale used.
    """
    import cupy as cp

    inds = np.asarray(inds, np.int64)
    _, blocksize, _ = bank_layout(bank_folder)
    parts = []
    for k, file_inds, amp, phase in iter_blocks(
        bank_folder, np.unique(inds // blocksize), threads=threads
    ):
        m = np.isin(file_inds, inds, assume_unique=True)
        h = cp.asarray(amp[m]) * cp.exp(1j * cp.asarray(phase[m]))
        parts.append((h * h_scale).astype(cp.complex64))
    return (cp.concatenate(parts) if parts else None), h_scale


def iter_selected(
    bank_folder: str | Path,
    inds: np.ndarray,
    chunk: int,
    h_scale: float = 2.0**64,
    threads: int = 32,
    xp=None,
) -> Iterator[tuple[int, cp.ndarray]]:
    """
    Raw waveforms of the selected templates in consecutive chunks; each file is
    read once, in order.

    Parameters
    ----------
    bank_folder
        Bank folder.
    inds
        Template indices, sorted.
    chunk
        Rows per chunk (the last chunk may be shorter).
    h_scale
        Factor applied before the cast to complex64.
    threads
        Reader threads (and files read ahead).
    xp
        Array module, ``cupy`` (default) or ``numpy`` (CPU tests).

    Yields
    ------
    (start, h): h holds the rows inds[start:start + len(h)] as complex64
    amp * exp(i phase) * h_scale, (n, n_modes, n_pol, n_fbin).
    """
    if xp is None:
        import cupy as xp
    inds = np.asarray(inds, np.int64)
    _, blocksize, _ = bank_layout(bank_folder)
    pending, n_pending, start = [], 0, 0
    for k, file_inds, amp, phase in iter_blocks(
        bank_folder, np.unique(inds // blocksize), threads=threads, prefetch=threads
    ):
        m = np.isin(file_inds, inds, assume_unique=True)
        h = xp.asarray(amp[m]) * xp.exp(1j * xp.asarray(phase[m]))
        pending.append((h * h_scale).astype(xp.complex64))
        n_pending += int(m.sum())
        while n_pending >= chunk:
            allh = xp.concatenate(pending) if len(pending) > 1 else pending[0]
            yield start, allh[:chunk]
            start += chunk
            rest = allh[chunk:]
            pending, n_pending = ([rest] if len(rest) else []), len(rest)
    if n_pending:
        yield start, xp.concatenate(pending) if len(pending) > 1 else pending[0]
