"""Exploration: the 21 GW231102_052214 posterior templates of the reference-time study,
against that run's reference parameters, in synthetic data. Does the error appear without
noise, with noise, and without the ringdown fade?"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness  # noqa: E402

ROWS = Path("/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/"
            "rb-reference-time/e1_solution/rows_GW231102_052214.json")
INTR = ("m1", "m2", "s1z", "s2z", "s1x_n", "s1y_n", "s2x_n", "s2y_n", "iota")
OUT = ROOT / "artifacts/research/rb-heavy-templates/explore"

rows = json.loads(ROWS.read_text())
s = pd.read_feather(Path(rows["rundir"]) / "samples.feather")
post = json.loads((Path(rows["rundir"]) / "Posterior.json").read_text())
par0 = post["init_kwargs"]["likelihood"]["init_kwargs"]["par_dic_0"]
ref = {k: par0[k] for k in ("m1", "m2", "s1z", "s2z", "iota")}
setup = harness.make_setup(ref)
out = {}
for name, x in rows["rows"].items():
    row = s.loc[x["idx"]]
    tmpl = {k: float(row[k]) for k in INTR}
    res = {"production_delta": x["delta"]}
    for label, kw in {"noise_free": {}, "noise": {"with_noise": True},
                      "noise_free_no_fade": {"stall": False},
                      "noise_no_fade": {"with_noise": True, "stall": False}}.items():
        r = harness.evaluate(setup, tmpl, snr=8.0, **kw)
        res[label] = r
    out[name] = res
    print(f"{name:20s} prod {x['delta']:+6.2f} | " + "  ".join(
        f"{k} {v['delta']:+7.3f}" for k, v in res.items() if k != "production_delta")
        + f"  match {res['noise_free']['match']:.3f}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "gw231102_templates.json").write_text(json.dumps(out, indent=1))
