"""GPU runs place the relative-binning reference at each detector's arrival time.

`tests/test_reference_time.py` checks this on the CPU. The GPU code builds no summary
weights of its own: it takes them from dot-PE's `CoherentLikelihoodProcessor` and
`SingleDetectorProcessor`, which call `IntrinsicSampleProcessor.get_summary`. This test
checks the result end to end. A signal is injected 80 ms after the data's reference time
`tcoarse` at the geocenter, and a fresh GPU run (``dot_pe_gpu.run.run``) is made on it twice:

1. as the code stands;
2. with `get_summary` given zero arrival times, i.e. the reference at `tcoarse` as before
   the fix.

For posterior rows drawn by weight, each run's stored log-likelihood (``lnl``) is compared
with cogwheel's exact value (full frequency grid) at the row's parameters. Run 1 must
agree; run 2 must fall short, so that the test detects the error.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .test_gpu import APPROXIMANT, INJECTION, _bank, _kwargs

pytestmark = pytest.mark.gpu

T_OFFSET = 0.080  # s, injection time after tcoarse at the geocenter
N_ROWS = 100


# ── Helpers ──


def _lnl_errors(rundir: Path) -> np.ndarray:
    """Stored minus exact log-likelihood for up to `N_ROWS` distinct posterior rows
    drawn by weight (seed 0)."""
    from cogwheel.utils import read_json

    lk = read_json(rundir / "Posterior.json").likelihood
    s = pd.read_feather(rundir / "samples.feather")
    rng = np.random.default_rng(0)
    p = s["weights"].to_numpy(float)
    rows = np.unique(rng.choice(len(s), N_ROWS, p=p / p.sum()))
    out = []
    for j in rows:
        row = s.iloc[j]
        par = {k: float(row[k]) for k in lk.params}
        h_f = lk._get_h_f(par)
        exact = np.sum(np.real(lk._compute_d_h(h_f))) - 0.5 * np.sum(
            lk._compute_h_h(h_f)
        )
        out.append(float(row["lnl"]) - float(exact))
    return np.array(out)


@pytest.fixture(scope="module")
def late(tmp_path_factory):
    """Event with the injection `T_OFFSET` after `tcoarse`, a bank around it, and the
    stored-minus-exact log-likelihoods of the two GPU runs."""
    pytest.importorskip("lalsimulation")
    from cogwheel.data import EventData
    from dot_pe import config
    from dot_pe.sample_processing import IntrinsicSampleProcessor
    from dot_pe_gpu.run import run

    tmp = tmp_path_factory.mktemp("gpu_reftime")
    ed = EventData.gaussian_noise("late", **config.EVENT_DATA_KWARGS, seed=1)
    ed.inject_signal(INJECTION | {"t_geocenter": T_OFFSET}, APPROXIMANT)
    event = tmp / "late.npz"
    ed.to_npz(filename=event)
    bank = _bank(tmp / "bank")

    fixed = Path(run(**_kwargs(tmp, event, bank, "gpu_fixed")))

    original = IntrinsicSampleProcessor.get_summary

    def at_tcoarse(self, reference_arrival_times_d=None):
        n_det = len(self.likelihood.event_data.detector_names)
        return original(self, np.zeros(n_det))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(IntrinsicSampleProcessor, "get_summary", at_tcoarse)
        old = Path(run(**_kwargs(tmp, event, bank, "gpu_at_tcoarse")))
    out = {"fixed": _lnl_errors(fixed), "at_tcoarse": _lnl_errors(old)}
    for name, err in out.items():
        print(
            f"{name}: {err.size} rows, stored minus exact lnL: median "
            f"{np.median(err):+.3f}, min {err.min():+.3f}, max {err.max():+.3f}"
        )
    return out


# ── Tests ──


def test_gpu_lnl_matches_exact_with_arrival_time(late):
    """With the reference at each detector's arrival time, the GPU run's stored
    log-likelihoods equal the exact ones."""
    err = late["fixed"]
    assert np.median(np.abs(err)) <= 0.1, np.percentile(err, [0, 50, 100])
    assert np.abs(err).max() <= 0.5, np.percentile(err, [0, 50, 100])


def test_gpu_lnl_at_tcoarse_falls_short(late):
    """With the reference at `tcoarse`, the same GPU run falls short of the exact
    log-likelihood: the test detects the error."""
    err = late["at_tcoarse"]
    assert np.median(err) <= -0.5, np.percentile(err, [0, 50, 100])
