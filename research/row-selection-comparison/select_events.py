#!/usr/bin/env python
"""Event selection of `design.md` ("Events"), with the band B' of `band.json`.

Candidates: the judged events of o4b-pe-paper P3 (`p3_compromised/results.json`,
`summary.judged`) without the bank-edge cause (`summary.bank_envelope_cause` false). For each,
S over (d_L, b), IAS prior, with its bootstrap range (`common.S_with_range`) of the production
run and of P3's priority-sampling rerun, against cogwheel. Eligible: production above B'
(16 % end > B') and the P3 rerun within B' (84 % end <= B'). Chosen: the four eligible events
with the shortest production wall time (`events.csv`, `production_wall_h`); pilot: the eligible
event with the shortest wall time among those not chosen whose n_ext equals the largest n_ext of
the chosen four. Also per chosen event: rows passing the cut per row kept
(`n_distance_marginalizations` / 10^7), and cogwheel's 5 % quantile of b and production's lowest
posterior-sample b, both below the largest b over the two.

Output: `events.json` next to this script.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    O4B,
    S_with_range,
    b_of,
    cogwheel_set,
    dotpe_set,
    wquantile,
)

P3 = O4B / "dev/priority_sampling/p3_compromised"


def main() -> int:
    band = json.loads((HERE / "band.json").read_text())["B_prime"]
    res = json.loads((P3 / "results.json").read_text())["events"]
    meta = {r["event"]: r for r in csv.DictReader(open(P3 / "events.csv"))}
    rows = []
    for n, (ev, e) in enumerate(sorted(res.items())):
        s = e.get("summary", {})
        if not s.get("judged") or s.get("bank_envelope_cause"):
            continue
        prod, prio, cog = (Path(e[k]) for k in ("production_run", "priority_run", "cogwheel_run"))
        c = cogwheel_set(cog)
        tp = S_with_range(dotpe_set(prod), c, seed=2 * n)
        tq = S_with_range(dotpe_set(prio), c, seed=2 * n + 1)
        m = meta[ev]
        rows.append({
            "event": ev, "production_run": str(prod), "priority_run": str(prio),
            "cogwheel_run": str(cog), "repo": m["repo"], "run": m["production_run"],
            "wall_h": float(m["production_wall_h"]), "n_banks": int(m["n_banks"]),
            "n_ext": int(m["n_ext"]),
            "production_S": tp["S"], "production_range": tp["S_boot_16_84"],
            "priority_S": tq["S"], "priority_range": tq["S_boot_16_84"],
            "eligible": tp["S_boot_16_84"][0] > band and tq["S_boot_16_84"][1] <= band,
        })  # fmt: skip
        r = rows[-1]
        print(ev, round(r["production_S"], 3), round(r["priority_S"], 3), r["eligible"],
              flush=True)  # fmt: skip
    elig = sorted((r for r in rows if r["eligible"]), key=lambda r: r["wall_h"])
    chosen = elig[:4]
    n_ext_max = max(r["n_ext"] for r in chosen)
    pilot = next(r for r in elig[4:] if r["n_ext"] == n_ext_max)
    for r in chosen:
        dot = Path(r["production_run"])
        summ = json.loads((dot / "summary_results.json").read_text())
        cs = pd.read_feather(Path(r["cogwheel_run"]) / "samples.feather")
        bc = b_of(cs)
        wc = cs["weights"].to_numpy(float) if "weights" in cs else np.ones(len(cs))
        bd = pd.read_feather(dot / "samples.feather", columns=["bestfit_lnlike"])[
            "bestfit_lnlike"
        ].to_numpy(float)
        best = max(bc.max(), bd.max())
        r["rows_per_kept"] = summ["n_distance_marginalizations"] / 1e7
        r["cog_b05_below_best"] = float(best - wquantile(bc, wc, [0.05])[0])
        r["prod_bmin_below_best"] = float(best - bd.min())
    out = {"B_prime": band, "n_candidates": len(rows), "n_eligible": len(elig),
           "chosen": [r["event"] for r in chosen], "pilot": pilot["event"],
           "chosen_rows": chosen, "pilot_row": pilot, "candidates": rows}  # fmt: skip
    (HERE / "events.json").write_text(json.dumps(out, indent=1))
    print("eligible", len(elig), "of", len(rows))
    for r in chosen:
        print("chosen", r["event"], r["wall_h"], r["n_banks"], r["n_ext"],
              round(r["rows_per_kept"]), round(r["cog_b05_below_best"], 1),
              round(r["prod_bmin_below_best"], 1))  # fmt: skip
    print("pilot", pilot["event"], pilot["wall_h"], pilot["n_banks"], pilot["n_ext"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
