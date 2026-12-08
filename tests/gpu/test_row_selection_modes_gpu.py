"""The research row-selection modes on the GPU against the CPU code.

"phase_marginalized_bestfit" and "priority" (branch row-selection-comparison,
``dot_pe.priority_sampling``) on the tiny problem of ``test_gpu.py``. For each mode, a CPU
run (``mp_inference``) and a GPU run (``dot_pe_gpu.run``) on the same incoherent
selection and extrinsic samples:

1. size limit that does not bind: the same ln Z (within 1e-3) and effective sample sizes
   (within 1 %);
2. binding size limit, with the per-block cap lowered to 300 so that the per-block trims
   bind too: "phase_marginalized_bestfit" keeps the same pairs on both (up to 1 % at the
   edge, where float32 and float64 best fits may order differently); the priority modes'
   ln Z is within 0.1 of the non-binding value on both.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .test_gpu import APPROXIMANT, INJECTION, _bank, _kwargs

pytestmark = pytest.mark.gpu

NEW_MODES = ("phase_marginalized_bestfit", "priority")
BOUND_LIMIT = 1000
BLOCK_FLOOR = 300


def _summary(rd):
    return json.load(open(Path(rd) / "summary_results.json"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    pytest.importorskip("lalsimulation")
    from cogwheel.data import EventData

    from dot_pe import config, mp_inference, thin_coherent
    from dot_pe_gpu.run import run as gpu_run

    tmp = tmp_path_factory.mktemp("gpu_modes")
    ed = EventData.gaussian_noise("tiny", **config.EVENT_DATA_KWARGS, seed=1)
    ed.inject_signal(INJECTION, APPROXIMANT)
    event = tmp / "tiny.npz"
    ed.to_npz(filename=event)
    bank = _bank(tmp / "bank")
    first = Path(mp_inference.run(**_kwargs(tmp, event, bank, "first", n_workers=2)))
    recycle = dict(
        load_inds=True,
        inds_path={"bank_0": str(first / "banks/bank_0/intrinsic_samples.npz")},
        extrinsic_samples=str(first / "extrinsic_samples.feather"),
    )
    out = {}
    floor = thin_coherent.MIN_OUTPUT_PER_BLOCK
    for mode in (*NEW_MODES, "phase_marginalized_priority"):
        for name, size_limit in (("free", 10**7), ("bound", BOUND_LIMIT)):
            thin_coherent.MIN_OUTPUT_PER_BLOCK = (
                BLOCK_FLOOR if name == "bound" else floor
            )
            try:
                kw = dict(row_selection=mode, size_limit=size_limit, **recycle)
                out[("cpu", mode, name)] = Path(
                    mp_inference.run(
                        **_kwargs(tmp, event, bank, f"cpu_{mode}_{name}", n_workers=2, **kw)
                    )
                )
                out[("gpu", mode, name)] = Path(
                    gpu_run(**_kwargs(tmp, event, bank, f"gpu_{mode}_{name}", **kw))
                )
            finally:
                thin_coherent.MIN_OUTPUT_PER_BLOCK = floor
    return out


@pytest.mark.parametrize("mode", NEW_MODES)
def test_non_binding_matches_cpu(runs, mode):
    a, b = _summary(runs[("cpu", mode, "free")]), _summary(runs[("gpu", mode, "free")])
    assert abs(a["ln_evidence"] - b["ln_evidence"]) <= 1e-3, (a, b)
    for k in ("n_effective", "n_effective_i", "n_effective_e"):
        assert b[k] == pytest.approx(a[k], rel=1e-2), k


def test_phase_marginalized_bestfit_keeps_same_pairs(runs):
    mode = "phase_marginalized_bestfit"
    cols = ["i", "e"]
    a = pd.read_feather(runs[("cpu", mode, "bound")] / "prob_samples.feather", columns=cols)
    b = pd.read_feather(runs[("gpu", mode, "bound")] / "prob_samples.feather", columns=cols)
    assert len(a) <= BOUND_LIMIT and len(b) <= BOUND_LIMIT
    sa, sb = set(map(tuple, a.to_numpy())), set(map(tuple, b.to_numpy()))
    assert len(sa ^ sb) <= max(2, len(sa) // 100), (len(sa), len(sb), len(sa ^ sb))
    t = pd.read_feather(runs[("gpu", mode, "bound")] / "prob_samples.feather")
    assert np.all(np.isneginf(t["priority_tau"]))


@pytest.mark.parametrize("mode", ("priority", "phase_marginalized_priority"))
@pytest.mark.parametrize("device", ("cpu", "gpu"))
def test_priority_modes_binding_evidence(runs, mode, device):
    free = _summary(runs[(device, mode, "free")])["ln_evidence"]
    bound = _summary(runs[(device, mode, "bound")])["ln_evidence"]
    t = pd.read_feather(runs[(device, mode, "bound")] / "prob_samples.feather")
    assert len(t) <= BOUND_LIMIT
    assert np.isfinite(t["priority_tau"]).any(), "the limit did not bind"
    assert abs(bound - free) < 0.1, (device, mode, bound, free)
