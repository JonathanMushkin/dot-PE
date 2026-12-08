"""The four row-selection modes of dot-PE's coherent stage on the CPU.

Two of them, "phase_marginalized_bestfit" and "priority", exist on branch
row-selection-comparison only; they separate the two parts of
"phase_marginalized_priority" (`dot_pe.priority_sampling`).

1. Helpers: what each mode merges, ranks by and stores.
2. A tiny injected event (the problem of `tests/gpu/test_gpu.py`), one fresh CPU run in
   "bestfit" mode and three runs in the other modes that reuse its incoherent selection
   and extrinsic samples:
   - with a size limit that does not bind, every mode gives the same ln Z, "priority" the
     same weights as "bestfit", and the two phase-marginalized modes the same weights;
   - with a binding size limit, each mode keeps at most the limit, the phase-marginalized
     best-fit mode keeps the pairs of highest pair best fit with uncorrected weights, and the
     priority modes give ln Z within 0.1 of the non-binding value.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dot_pe import priority_sampling as ps

MODES = ps.ROW_SELECTION_MODES


# ── Helpers ──


def test_mode_properties():
    assert [ps.merges_phase(m) for m in MODES] == [False, True, False, True]
    assert [ps.is_priority(m) for m in MODES] == [False, False, True, True]
    assert [ps.has_weight_cols(m) for m in MODES] == [False, True, True, True]
    assert [ps.rank_col(m) for m in MODES] == [
        "bestfit_lnlike",
        ps.PAIR_BESTFIT_COL,
        "priority_key",
        "priority_key",
    ]
    assert ps.extra_cols("bestfit") == ()
    assert ps.PAIR_BESTFIT_COL in ps.extra_cols("phase_marginalized_bestfit")


def test_trim_by_rank_without_threshold():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({ps.PAIR_BESTFIT_COL: rng.normal(size=100), "x": np.arange(100)})
    kept, tau = ps.trim(df, 10, "phase_marginalized_bestfit")
    assert tau == -np.inf
    assert len(kept) == 10
    assert set(kept[ps.PAIR_BESTFIT_COL]) == set(
        np.sort(df[ps.PAIR_BESTFIT_COL])[-10:]
    )
    same, tau = ps.trim(df, 200, "priority")
    assert same is df and tau == -np.inf


def test_marginalize_phase_pair_max():
    i = np.array([0, 0, 0, 1, 1, 2])
    e = np.array([0, 0, 0, 0, 0, 5])
    lp = np.log(np.array([1.0, 2.0, 3.0, 1.0, 1.0, 4.0]))
    bf = np.array([5.0, 7.0, 6.0, 1.0, 2.0, 3.0])
    pos, lnw, pmax = ps.marginalize_phase(i, e, lp, np.random.default_rng(0), max_of=bf)
    assert np.allclose(np.exp(lnw), [6.0, 2.0, 4.0])
    assert np.array_equal(pmax, [7.0, 2.0, 3.0])
    assert len(pos) == 3


def test_row_priority_estimator_unbiased():
    """Priority sampling of single rows (weight = the row's own weight) keeps sums
    unbiased through two nested trims."""
    rng = np.random.default_rng(5)
    lnw = rng.normal(0, 2, 4000)
    truth = np.exp(lnw).sum()
    est = []
    for s in range(1000):
        r = np.random.default_rng(100 + s)
        d = pd.DataFrame(
            {"ln_phase_marginalized_weight": lnw, "ln_posterior": lnw,
             "priority_tau": -np.inf}
        )  # fmt: skip
        d["priority_key"] = lnw - np.log1p(-r.random(len(lnw)))
        halves = []
        for h in (d.iloc[:2000], d.iloc[2000:]):
            h, t = ps.trim(h.reset_index(drop=True), 400, "priority")
            halves.append(ps.raise_tau(h, t))
        d, t = ps.trim(pd.concat(halves, ignore_index=True), 500, "priority")
        d = ps.raise_tau(d, t)
        est.append(np.exp(d["ln_posterior"] + ps.ln_priority_weight(d, 0.0)).sum())
    est = np.array(est)
    assert abs(est.mean() - truth) < 4 * est.std() / np.sqrt(len(est))


# ── End to end on a tiny event ──


def _summary(rd):
    return json.load(open(Path(rd) / "summary_results.json"))


def _table(rd):
    return pd.read_feather(Path(rd) / "prob_samples.feather")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Event, bank, and runs of every mode at a non-binding and a binding size limit."""
    pytest.importorskip("lalsimulation")
    from cogwheel.data import EventData

    from dot_pe import config, mp_inference
    from tests.gpu.test_gpu import APPROXIMANT, INJECTION, _bank, _kwargs

    tmp = tmp_path_factory.mktemp("modes")
    ed = EventData.gaussian_noise("tiny", **config.EVENT_DATA_KWARGS, seed=1)
    ed.inject_signal(INJECTION, APPROXIMANT)
    event = tmp / "tiny.npz"
    ed.to_npz(filename=event)
    bank = _bank(tmp / "bank")
    first = Path(mp_inference.run(**_kwargs(tmp, event, bank, "bestfit", n_workers=2)))
    recycle = dict(
        load_inds=True,
        inds_path={"bank_0": str(first / "banks/bank_0/intrinsic_samples.npz")},
        extrinsic_samples=str(first / "extrinsic_samples.feather"),
    )
    runs = {("bestfit", "free"): first}
    n_rows = len(_table(first))
    limit = max(50, n_rows // 20)
    for mode in MODES:
        for name, size_limit in (("free", 10**7), ("bound", limit)):
            if (mode, name) in runs:
                continue
            runs[(mode, name)] = Path(
                mp_inference.run(
                    **_kwargs(tmp, event, bank, f"{mode}_{name}", n_workers=2,
                              row_selection=mode, size_limit=size_limit, **recycle)
                )  # fmt: skip
            )
    return {"runs": runs, "limit": limit, "n_rows": n_rows}


def test_non_binding_limit_gives_same_evidence(tiny):
    runs = tiny["runs"]
    lnz = {m: _summary(runs[(m, "free")])["ln_evidence"] for m in MODES}
    for m in MODES:
        assert lnz[m] == pytest.approx(lnz["bestfit"], abs=1e-9), lnz


def test_non_binding_limit_gives_same_weights(tiny):
    runs = tiny["runs"]

    def weights(m):
        t = _table(runs[(m, "free")]).sort_values(["i", "e", "o"])
        return t[["i", "e", "o", "weights"]].reset_index(drop=True)

    a, c = weights("bestfit"), weights("priority")
    pd.testing.assert_frame_equal(a, c, check_exact=False, rtol=1e-10)
    tb, td = (
        _table(runs[(m, "free")]).groupby(["i", "e"])["weights"].sum()
        for m in ("phase_marginalized_bestfit", "phase_marginalized_priority")
    )
    pair_a = a.groupby(["i", "e"])["weights"].sum()
    pd.testing.assert_series_equal(tb, pair_a, check_exact=False, rtol=1e-8)
    pd.testing.assert_series_equal(td, pair_a, check_exact=False, rtol=1e-8)


def test_binding_limit(tiny):
    runs, limit = tiny["runs"], tiny["limit"]
    free = _summary(runs[("bestfit", "free")])["ln_evidence"]
    for m in MODES:
        t = _table(runs[(m, "bound")])
        assert len(t) <= limit, (m, len(t), limit)
    pm = _table(runs[("phase_marginalized_bestfit", "bound")])
    assert np.all(np.isneginf(pm["priority_tau"]))
    full = _table(runs[("phase_marginalized_bestfit", "free")])
    top = np.sort(full[ps.PAIR_BESTFIT_COL].to_numpy())[-len(pm):]
    np.testing.assert_allclose(np.sort(pm[ps.PAIR_BESTFIT_COL]), top)
    for m in ("priority", "phase_marginalized_priority"):
        lnz = _summary(runs[(m, "bound")])["ln_evidence"]
        assert abs(lnz - free) < 0.1, (m, lnz, free)
