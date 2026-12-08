#!/usr/bin/env python
"""The reference band B' of `design.md`: the largest S over luminosity distance and best-fit
log-likelihood, IAS prior, between production dot-PE and cogwheel on the baseline events of
o4b-pe-paper P2 (`dev/priority_sampling/p2_cross_code/baseline_events.txt`), where the row
limit removes little. Bootstrap seed: the line's position, as P2.

Output: `band.json` next to this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import O4B, S_with_range, cogwheel_set, dotpe_set, production_rundirs  # noqa: E402

BASELINE = O4B / "dev/priority_sampling/p2_cross_code/baseline_events.txt"


def main() -> int:
    rows = []
    for n, line in enumerate(BASELINE.read_text().splitlines()):
        if line.startswith("#") or not line.strip():
            continue
        ev, run = line.split()[:2]
        dot, cog = production_rundirs(ev)
        if dot.name != run:
            raise ValueError(f"{ev}: production run is {dot.name}, baseline list says {run}")
        t = S_with_range(dotpe_set(dot), cogwheel_set(cog), seed=n)
        rows.append({"event": ev, "dotpe": str(dot), "cogwheel": str(cog), **t})
        print(ev, round(t["S"], 3), [round(v, 3) for v in t["S_boot_16_84"]], flush=True)
    srt = sorted(rows, key=lambda r: -r["S"])
    out = {"B_prime": srt[0]["S"], "set_by": srt[0]["event"], "n_events": len(rows),
           "second": {"event": srt[1]["event"], "S": srt[1]["S"]}, "rows": rows}  # fmt: skip
    (HERE / "band.json").write_text(json.dumps(out, indent=1))
    print("B' =", round(out["B_prime"], 3), "set by", out["set_by"], "of", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
