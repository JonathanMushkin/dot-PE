"""Exploration: does the harness give zero error when the template equals the reference?"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import harness  # noqa: E402

cases = {
    "light": {"m1": 30.0, "m2": 25.0, "s1z": 0.0, "s2z": 0.0, "iota": 1.0},
    "heavy": {"m1": 127.07, "m2": 20.60, "s1z": 0.81, "s2z": 0.81, "iota": 2.14},
}
for name, ref in cases.items():
    t0 = time.time()
    s = harness.make_setup(ref)
    print(name, "setup", round(time.time() - t0, 1), "s", flush=True)
    for k in (1.0, 1.4):
        tmpl = ref | {"m1": ref["m1"] * k, "m2": ref["m2"] * k}
        t0 = time.time()
        r = harness.evaluate(s, tmpl, snr=20.0, with_noise=True)
        print(f"{name} k={k}: delta {r['delta']:+.4f}  match {r['match']:.4f}  "
              f"dh {r['dotpe']['d_h_1Mpc'] / r['exact']['d_h_1Mpc'] - 1:+.2e}  "
              f"hh {r['dotpe']['h_h_1Mpc'] / r['exact']['h_h_1Mpc'] - 1:+.2e}  "
              f"eps {r['reconstruction_error']:.2e} dh_hat-dotpe {r['dh_hat_minus_dotpe']:+.2e} "
              f"of {r['dotpe']['d_h_1Mpc']:.3e} dt_rel {r['dt_rel'] * 1e3:+.2f} ms  ({time.time() - t0:.1f} s)", flush=True)
