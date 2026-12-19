"""One side of the backward-compatibility check (design.md "Backward compatibility").

Runs with whichever `dot_pe` is first on PYTHONPATH (cf980d7 or the branch), so it uses only
the API both have.

    python bc_worker.py spec <case> <seed> <spec.json>     # with cf980d7: fit_zoomer
    python bc_worker.py draw <spec.json> <out.feather>     # the downstream rebuild call
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PRIOR_KWARGS, reference_draws  # noqa: E402

CASES = {"precessing": (False, 1.0), "aligned_spin": (True, 1.0), "q_max_0.5": (False, 0.5)}
N = 5000


def make_spec(case, seed, path):
    from dot_pe.zoom.zoom_iteration import fit_zoomer

    aligned, q_max = CASES[case]
    ref = reference_draws()
    ref = ref[ref["lnq"] <= np.log(q_max) + 1e-12].iloc[:3000].reset_index(drop=True)
    prior_kwargs = {**PRIOR_KWARGS, "q_max": q_max}
    zoomer, _, bounds = fit_zoomer(ref, np.ones(len(ref)), prior_kwargs, seed, None, aligned)
    spec = {"case": case, "seed": seed, "aligned_spin": aligned, "prior_kwargs": prior_kwargs,
            "zoomer": {"jitter": zoomer.jitter, "engine_seed": zoomer.engine_seed,
                       "mean": zoomer.mean.tolist(), "cov": zoomer.cov.tolist(),
                       "bounds": {str(k): list(map(float, v)) for k, v in bounds.items()}}}  # fmt: skip
    Path(path).write_text(json.dumps(spec, indent=2))


def draw(spec_path, out_path):
    """As o4b-pe-paper rerun/src/o4rerun/banks/ad_hoc.py build_ad_hoc_bank."""
    from dot_pe.zoom.conditional_sampling import ConditionalPriorSampler
    from dot_pe.zoom.zoom import Zoomer
    from dot_pe.zoom.zoom_iteration import draw_from_zoomer

    spec = json.loads(Path(spec_path).read_text())
    zspec = spec["zoomer"]
    zoomer = Zoomer(jitter=zspec["jitter"], engine_seed=zspec["engine_seed"])
    zoomer.mean, zoomer.cov = np.array(zspec["mean"]), np.array(zspec["cov"])
    zoomer.distribution = stats.multivariate_normal(mean=zoomer.mean, cov=zoomer.cov,
                                                    allow_singular=True)  # fmt: skip
    bounds = {int(k): tuple(v) for k, v in zspec["bounds"].items()}
    cond = ConditionalPriorSampler(**spec["prior_kwargs"], aligned_spin=spec["aligned_spin"],
                                   seed=spec["seed"])  # fmt: skip
    df = draw_from_zoomer(zoomer=zoomer, cond_sampler=cond, bounds=bounds, n_samples=N,
                          seed=spec["seed"])  # fmt: skip
    df.reset_index(drop=True).to_feather(out_path)
    import dot_pe

    print("dot_pe from", dot_pe.__file__)


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        make_spec(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        draw(sys.argv[2], sys.argv[3])
