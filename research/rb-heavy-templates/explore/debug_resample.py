"""Exploration: which XODE settings give an unphysical waveform for the GW231102 drawn_13
template (resampled output at 1e-8 gave a waveform 1000 times too large)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

import numpy as np  # noqa: E402
import test_xode_settings as t  # noqa: E402

from dot_pe import xode_settings  # noqa: E402

for n in (None, 200, 400, 1600):
    xode_settings.set_xode_resample_points(n)
    for tol in (1e-3, 1e-5, 1e-6, 1e-7, 1e-8):
        h = t.waveform(t.LIGHT, t.F15, tol)
        print(n, tol, f"norm {np.sqrt(np.sum(np.abs(h) ** 2 * t.F20 ** (-7 / 3))):.3e}",
              flush=True)
