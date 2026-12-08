"""
Phase marginalization and priority sampling of the coherent rows.

The default row selection of dot-PE (``row_selection="bestfit"``) keeps the ``size_limit`` rows
of highest ``bestfit_lnlike``; when more rows pass the cut, the posterior is truncated at the
lowest kept value. ``row_selection="phase_marginalized_priority"`` instead

1. phase marginalization (``marginalize_phase``): groups a worker call's accepted rows by
   (intrinsic, extrinsic) pair, sums their weights over the reference phase,
   W = sum_o exp(ln_posterior), on the scale common to all banks
   (``ln_phase_marginalized_weight`` = ln W - ln N_k), and keeps one row per pair, its phase
   drawn with probability w_o / W;
2. priority sampling (Duffield, Lund & Thorup 2007, J. ACM 54, 32): at every drop (per
   i-block, per bank, across banks) keeps the rows of largest
   ``priority_key`` = ln_phase_marginalized_weight - ln u, u ~ U(0, 1] drawn once per pair;
3. records ``priority_tau``, the largest key dropped from any group containing the row, and
   sets ``ln_priority_weight``
   = max(ln_phase_marginalized_weight, priority_tau) - (ln_posterior - ln N_k).

A row's weight is then exp(ln_posterior + ln_priority_weight) up to normalization, and sums of
these weights over kept rows are unbiased for the sums over all accepted rows (in expectation
over the phase draw for functions of phase). ``ln_posterior`` stays the row's own physical
log posterior. Validated offline in ``research/weight-thinning/`` (rule 4 of its report).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROW_SELECTION_MODES = (
    "bestfit",
    "phase_marginalized_bestfit",
    "priority",
    "phase_marginalized_priority",
)
PRIORITY_COLS = ("ln_phase_marginalized_weight", "priority_key", "priority_tau")
PAIR_BESTFIT_COL = "pair_bestfit_lnlike"

# ── Modes ──
# Two research modes (branch row-selection-comparison) separate the two parts of
# "phase_marginalized_priority":
# - "phase_marginalized_bestfit": phase marginalization; the trims keep the pairs of
#   largest pair best fit (the largest bestfit_lnlike over the pair's accepted rows);
#   weights unchanged (priority_tau stays -inf).
# - "priority": no phase marginalization; one sample per accepted row, priority
#   sampling of the rows. ``ln_phase_marginalized_weight`` is then the row's own
#   weight ln_posterior - ln N_k.


def check_mode(mode: str) -> str:
    if mode not in ROW_SELECTION_MODES:
        raise ValueError(f"row_selection must be one of {ROW_SELECTION_MODES}, got {mode!r}")
    return mode


def merges_phase(mode: str) -> bool:
    """True if the mode keeps one sample per (intrinsic, extrinsic) pair."""
    return check_mode(mode).startswith("phase_marginalized")


def is_priority(mode: str) -> bool:
    """True if the trims are priority sampling (random keys, thresholds)."""
    return check_mode(mode).endswith("priority")


def has_weight_cols(mode: str) -> bool:
    """True if the samples carry ``ln_phase_marginalized_weight`` and ``priority_tau``,
    from which ``ln_priority_weight`` is computed."""
    return check_mode(mode) != "bestfit"


def extra_cols(mode: str) -> tuple[str, ...]:
    """Columns a mode adds to the eight of ``bestfit``."""
    mode = check_mode(mode)
    if mode == "bestfit":
        return ()
    if mode == "phase_marginalized_bestfit":
        return ("ln_phase_marginalized_weight", "priority_tau", PAIR_BESTFIT_COL)
    return PRIORITY_COLS


def rank_col(mode: str) -> str:
    """The column the trims rank by (largest kept)."""
    mode = check_mode(mode)
    if mode == "bestfit":
        return "bestfit_lnlike"
    if mode == "phase_marginalized_bestfit":
        return PAIR_BESTFIT_COL
    return "priority_key"


def trim(df: pd.DataFrame, k: int, mode: str) -> tuple[pd.DataFrame, float]:
    """Keep the k samples of largest ``rank_col(mode)``; return them and the largest
    dropped priority (priority modes) or -inf."""
    if len(df) <= k:
        return df, -np.inf
    if is_priority(mode):
        return top_by_key(df, k)
    col = df[rank_col(mode)].to_numpy()
    keep = np.argpartition(col, len(df) - k)[len(df) - k :]
    return df.iloc[keep].reset_index(drop=True), -np.inf


def ln_n_k_of(setup: dict, mode: str) -> float:
    """ln N_k (log of the bank's number of (i, e, o) rows) from a coherent-worker setup.

    Required with ``mode="phase_marginalized_priority"``: the keys of all banks must be on the
    common scale ln W - ln N_k, and a silent default would put each bank on its own scale.
    Unused (0) with ``mode="bestfit"``.
    """
    if check_mode(mode) == "bestfit":
        return 0.0
    if setup.get("ln_N_k") is None:
        raise ValueError(
            'row_selection="phase_marginalized_priority" needs setup["ln_N_k"], the log of the '
            "bank's number of (i, e, o) rows (set by mp_inference._run_coherent_mp)"
        )
    return float(setup["ln_N_k"])


def selection_rng(seed, bank_index: int, i_block_start: int) -> np.random.Generator:
    """Random stream for the phase and priority-sampling draws of one i-block.

    Seeded by the run seed (None -> 0), the bank's position among the run's banks and the
    i-block's first template index. The template index restarts at 0 in every bank, so the bank
    position is needed for the streams of different banks to be independent.
    """
    return np.random.default_rng([int(seed or 0), int(bank_index), int(i_block_start)])


def marginalize_phase(i_k, e_k, ln_post_k, rng, max_of=None):
    """One row per (i, e) pair, its phase drawn with probability w_o / W.

    Returns the positions (into the input arrays) of the chosen rows and ln W per chosen row,
    on the scale of ``ln_post_k``. With ``max_of`` (an array aligned with the input), also
    returns its maximum over each pair's rows, aligned with the chosen rows.
    """
    n = len(i_k)
    if n == 0:
        empty = (np.zeros(0, dtype=np.int64), np.zeros(0))
        return empty + ((np.zeros(0),) if max_of is not None else ())
    key = (np.asarray(i_k, np.int64) << 32) | np.asarray(e_k, np.int64)
    # Gumbel-max: argmax over the pair of ln w + Gumbel draws with probability w / W.
    g = ln_post_k - np.log(-np.log(1.0 - rng.random(n)))
    # Rows from np.where on an (i, e, o) array arrive grouped by pair; sort only otherwise.
    if np.all(key[1:] >= key[:-1]):
        order = np.arange(n)
    else:
        order = np.argsort(key, kind="stable")
    ks, gs, lw = key[order], g[order], ln_post_k[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    sizes = np.diff(np.r_[starts, n])
    gmax = np.maximum.reduceat(gs, starts)
    hit = np.flatnonzero(gs == np.repeat(gmax, sizes))
    group = np.repeat(np.arange(len(starts)), sizes)[hit]
    first = hit[np.r_[True, group[1:] != group[:-1]]]
    if len(first) != len(starts):
        raise ValueError("marginalize_phase: a pair has no finite ln_posterior (NaN in the input)")
    mx = np.maximum.reduceat(lw, starts)
    ln_w_marg = mx + np.log(np.add.reduceat(np.exp(lw - np.repeat(mx, sizes)), starts))
    if max_of is None:
        return order[first], ln_w_marg
    pair_max = np.maximum.reduceat(np.asarray(max_of, float)[order], starts)
    return order[first], ln_w_marg, pair_max


def top_by_key(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, float]:
    """Keep the k rows of largest ``priority_key``; return them and the largest dropped key."""
    if len(df) <= k:
        return df, -np.inf
    key = df["priority_key"].to_numpy()
    part = np.argpartition(key, len(df) - k)
    tau = float(key[part[: len(df) - k]].max())
    return df.iloc[part[len(df) - k:]].reset_index(drop=True), tau


def raise_tau(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    if len(df) and np.isfinite(tau):
        df["priority_tau"] = np.maximum(df["priority_tau"].to_numpy(), tau)
    return df


def ln_priority_weight(df: pd.DataFrame, ln_n_k) -> np.ndarray:
    """max(ln_phase_marginalized_weight, priority_tau) - (ln_posterior - ln N_k).

    0 for rows without the columns (tables from row_selection="bestfit").
    """
    if "ln_phase_marginalized_weight" not in df.columns:
        return np.zeros(len(df))
    ln_n_k = np.broadcast_to(np.asarray(ln_n_k, float), (len(df),))
    ln_hat = np.maximum(
        df["ln_phase_marginalized_weight"].to_numpy(), df["priority_tau"].to_numpy()
    )
    return ln_hat - (df["ln_posterior"].to_numpy() - ln_n_k)
