"""Sampling efficiency of C3, C7, C9 zoom banks on posteriors P0 and P1 (design.md
"Efficiency"). Writes OUT/efficiency.json."""

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    C3,
    CONFIGS,
    OUT,
    PRIOR_KWARGS,
    ln_likelihood,
    n_eff,  # noqa: E402
    reference_draws,
)

from dot_pe.zoom import draw_from_zoomer, fit_zoomer  # noqa: E402

N0, N1, N2 = 200_000, 200_000, 20_000
POSTERIORS = {"P0": 3, "P1": 9}


def main(seeds=(1, 2, 3, 4, 5)):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        stage0 = reference_draws(N0, seed=s)
        z1, c1, b1 = fit_zoomer(
            stage0,
            np.exp(ln_likelihood(stage0, 3)),
            PRIOR_KWARGS,
            seed=s,
            zoom_params=C3,
        )
        bank1 = draw_from_zoomer(z1, c1, b1, N1, s)
        for post, n_factors in POSTERIORS.items():
            log_w1 = (
                ln_likelihood(bank1, n_factors) + bank1["log_prior_weights"].to_numpy()
            )
            n_eff_1 = n_eff(log_w1)
            w1 = np.exp(log_w1 - log_w1.max())
            for label, params in CONFIGS.items():
                row = {
                    "seed": s,
                    "posterior": post,
                    "config": label,
                    "n_eff_B1": n_eff_1,
                }
                try:
                    z2, c2, b2 = fit_zoomer(
                        bank1, w1, PRIOR_KWARGS, seed=100 + s, zoom_params=params
                    )
                    bank2 = draw_from_zoomer(z2, c2, b2, N2, 100 + s)
                    log_w2 = (
                        ln_likelihood(bank2, n_factors)
                        + bank2["log_prior_weights"].to_numpy()
                    )
                    row["efficiency"] = n_eff(log_w2) / N2
                except Exception:  # failure rule: recorded, no reseeding
                    row["efficiency"] = None
                    row["error"] = traceback.format_exc(limit=2)
                rows.append(row)
                print(row, flush=True)
        print(f"seed {s}: {time.time() - t0:.0f} s", flush=True)
    (OUT / "efficiency.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
