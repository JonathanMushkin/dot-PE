"""Samples, quantile shifts and their bootstrap range, shared by `calibrate_band.py` and
`analyze.py`. The weighted quantile and the bootstrap follow o4b-pe-paper
`dev/priority_sampling/p2_cross_code/analyze.py` (`wquantile`, `Set.boot_w`,
`S_with_range`), restricted to the IAS prior and to the parameters of `design.md`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DOTPE_ROOT = Path("/home/projects/barakz/Collaboration-gw/mushkin/dot-pe")
O4A, O4B = DOTPE_ROOT / "o4a-pe-paper", DOTPE_ROOT / "o4b-pe-paper"
PARAMS = ("d_L", "b")
LEVELS = (0.05, 0.5, 0.95)
N_BOOT = 200


# ── Samples ──


def b_of(s: pd.DataFrame) -> np.ndarray:
    """Best-fit log-likelihood: dot-PE's column, or from cogwheel's lnl and h_h
    (h_h at the sample's distance; dot-PE branch `research`,
    research/row-limit/test_mass_below_floor.py::b_of)."""
    if "bestfit_lnlike" in s:
        return s["bestfit_lnlike"].to_numpy(float)
    lnl, hh = s["lnl"].to_numpy(float), s["h_h"].to_numpy(float)
    dh = lnl + hh / 2
    return np.where(dh > 0, dh**2 / (2 * hh), 0.0)


class Set:
    """Posterior samples of one run: parameters, weights, bootstrap groups (the template
    (bank_id, i) for dot-PE, the sample for cogwheel), as P2's `Set`."""

    def __init__(self, s: pd.DataFrame, groups: np.ndarray | None = None):
        self.d = {"d_L": s["d_luminosity"].to_numpy(float), "b": b_of(s)}
        w = s["weights"].to_numpy(float) if "weights" in s else np.ones(len(s))
        self.w = w
        if groups is None:
            self.g = np.arange(len(w))
        else:
            self.g = pd.MultiIndex.from_arrays([groups[:, 0], groups[:, 1]]).factorize()[0]
        self.ng = int(self.g.max()) + 1

    def boot_w(self, rng: np.random.Generator) -> np.ndarray:
        mult = np.bincount(rng.integers(0, self.ng, self.ng), minlength=self.ng)
        return self.w * mult[self.g]


def dotpe_set(rundir: Path) -> Set:
    s = pd.read_feather(Path(rundir) / "samples.feather")
    return Set(s, s[["bank_id", "i"]].to_numpy())


def cogwheel_set(rundir: Path) -> Set:
    return Set(pd.read_feather(Path(rundir) / "samples.feather"))


def root_of(event: str) -> Path:
    """o4a-pe-paper for events before GW240117, else o4b-pe-paper (as P2)."""
    return O4A if event[:8] < "GW240117" else O4B


def production_rundirs(event: str) -> tuple[Path, Path]:
    """Production dot-PE and cogwheel (IAS prior) rundirs, as P2's `rundirs`."""
    root = root_of(event)
    spec = json.loads((root / "configs/events/pe" / f"{event}.json").read_text())
    dot = root / "artifacts/pe/dotpe" / event / spec["production_run"]
    cog_run = json.loads((root / "configs/events/cogwheel.json").read_text())[event][
        "production_run"
    ]
    cog = next(
        (root / "artifacts/pe/cogwheel" / event).glob(
            f"CartesianIntrinsicIASPrior/*/{cog_run}"
        )
    )
    return dot, cog


# ── Shifts ──


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(np.asarray(q) * c[-1], c, x[o])


def shift_table(x: Set, ref: Set, wx=None, wr=None) -> dict:
    """s per parameter and level, and S (the largest |s|)."""
    wx = x.w if wx is None else wx
    wr = ref.w if wr is None else wr
    out = {}
    for p in PARAMS:
        qa = wquantile(x.d[p], wx, LEVELS)
        qb = wquantile(ref.d[p], wr, LEVELS)
        out[p] = [float((u - v) / (qb[2] - qb[0])) for u, v in zip(qa, qb)]
    out["S"] = float(max(abs(v) for p in PARAMS for v in out[p]))
    return out


def S_with_range(x: Set, ref: Set, seed: int) -> dict:
    """`shift_table` and the bootstrap 16 to 84 % range of S (both samples resampled)."""
    rng = np.random.default_rng(seed)
    t = shift_table(x, ref)
    boots = [shift_table(x, ref, x.boot_w(rng), ref.boot_w(rng))["S"] for _ in range(N_BOOT)]
    t["S_boot_16_84"] = [float(v) for v in np.percentile(boots, [16, 84])]
    return t
