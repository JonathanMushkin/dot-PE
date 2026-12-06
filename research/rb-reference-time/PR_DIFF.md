# Changes of `fix/rb-reference-time` relative to `size-limit`

Generated on 2026-12-05 with `git diff 2032732..114472d`. Base: `size-limit` at 2032732, which is also the branch point (2032732), so this is exactly what a PR into `size-limit` would merge.

## Commits on the branch

```
b568999 research/rb-reference-time: event selection, E1 and E2 designs, protocol and tooling copied from gpu-v2
3950b09 get_summary: relative-binning reference at each detector's arrival time
ce0e699 rb-reference-time: E1/E2 designs revised after review (fractional deficit, Spearman disproof, row picks, template and drift checks)
8da0516 rb-reference-time: E1/E2 approved; report_figures.py; bank read cached in run_rows
f47a32d rb-reference-time: E3 (time-edge) and E4 (reruns) designs and scripts
276ba58 rb-reference-time: E1 problem report and figures
ca29314 rb-reference-time: E2 script fixed (likelihood fbin, bank waveform call); E3/E4 revised after review
dafb2fc rb-reference-time: E3/E4 approved
f1fceb0 rb-reference-time: E2 problem report and figures
6ec9712 rb-reference-time: problem reports revised after both reviews
25f4e3c rb-reference-time: problem reports, final review fixes
961116b rb-reference-time: E2 problem report, last flag
b0b9971 rb-reference-time: pytest results; solution, E3, E4 submissions
5b6e85d rb-reference-time: E1/E2 solution reports, E3 measurement report
7cd1dab rb-reference-time: reports rewritten in plain prose; coined group names replaced; figure labels say what they show
91cbfb2 rb-reference-time: reports, second readability pass (reviewer findings: leftover coined words, verdict wording, signs and counts, figure names and labels)
1bbeab4 rb-reference-time: problem reports, one redundant verdict sentence
38da61c rb-reference-time: coherent problem report, same sentence
6c6e7ba rb-reference-time: figure titles name the code (before/after the fix); per-sample before-vs-after figure in the solution reports
3355cdf rb-reference-time: ten control runs (seven added at the user's request)
1647749 rb-reference-time: reports and figures with ten control runs
9a673ab rb-reference-time: job ids of the added control runs
3d611ec research/rb-heavy-templates: open question (GW231102_052214 relative-binning error for heavy templates)
48e43bf rb-reference-time: rerun report (GW240531_040326, GW240507_041632) with figures
b76631d rb-reference-time: review fixes (rerun report: GW240531 shift within noise; counts, three failing runs, job ids; figure labels)
d36a2be rb-reference-time: PR description
f5fca92 get_summary: name the reference arrival times total_delays_d, as in compute_extrinsic_timeshift
114472d rb-reference-time: documents use t_ref,d / t_de for arrival times (no tau)
```

## Summary by file

Code: two files. Everything else is new files under `research/` (no existing file there is modified).

```
 dot_pe/sample_processing.py  |  84 +++++++++++++++++++++++++++---------
 tests/test_reference_time.py | 146 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 209 insertions(+), 21 deletions(-)
```

```
 research/lsf_submit.py                                          | 101 +++++++
 research/protocol.md                                            | 227 +++++++++++++++
 research/rb-heavy-templates/README.md                           |  38 +++
 research/rb-reference-time/PR_DESCRIPTION.md                    |  42 +++
 research/rb-reference-time/README.md                            |  25 ++
 research/rb-reference-time/choose_events.py                     | 146 ++++++++++
 research/rb-reference-time/coherent/2026-12-05_problem.md       | 190 +++++++++++++
 research/rb-reference-time/coherent/2026-12-05_solution.md      | 207 ++++++++++++++
 research/rb-reference-time/coherent/design.md                   | 184 ++++++++++++
 .../rb-reference-time/coherent/figs/e1_problem_fig1_control.png | Bin 0 -> 44543 bytes
 .../coherent/figs/e1_problem_fig2_affected.png                  | Bin 0 -> 63667 bytes
 .../coherent/figs/e1_problem_fig3_shortfall.png                 | Bin 0 -> 83287 bytes
 .../coherent/figs/e1_solution_fig1_control.png                  | Bin 0 -> 44674 bytes
 .../coherent/figs/e1_solution_fig2_affected.png                 | Bin 0 -> 66095 bytes
 .../coherent/figs/e1_solution_fig3_shortfall.png                | Bin 0 -> 73540 bytes
 .../coherent/figs/e1_solution_fig4_before_after.png             | Bin 0 -> 76326 bytes
 research/rb-reference-time/coherent/figs/numbers_problem.json   |  87 ++++++
 research/rb-reference-time/coherent/figs/numbers_solution.json  |  95 +++++++
 research/rb-reference-time/coherent/run_rows.py                 | 211 ++++++++++++++
 research/rb-reference-time/events.json                          | 421 ++++++++++++++++++++++++++++
 research/rb-reference-time/events.md                            |  26 ++
 research/rb-reference-time/incoherent/2026-12-05_problem.md     | 170 +++++++++++
 research/rb-reference-time/incoherent/2026-12-05_solution.md    | 186 ++++++++++++
 research/rb-reference-time/incoherent/design.md                 | 159 +++++++++++
 .../incoherent/figs/e2_problem_fig1_control.png                 | Bin 0 -> 47280 bytes
 .../incoherent/figs/e2_problem_fig2_affected.png                | Bin 0 -> 61465 bytes
 .../incoherent/figs/e2_problem_fig3_shortfall.png               | Bin 0 -> 78070 bytes
 .../incoherent/figs/e2_solution_fig1_control.png                | Bin 0 -> 47141 bytes
 .../incoherent/figs/e2_solution_fig2_affected.png               | Bin 0 -> 64954 bytes
 .../incoherent/figs/e2_solution_fig3_shortfall.png              | Bin 0 -> 69684 bytes
 .../incoherent/figs/e2_solution_fig4_before_after.png           | Bin 0 -> 75213 bytes
 research/rb-reference-time/incoherent/figs/numbers_problem.json |  62 ++++
 .../rb-reference-time/incoherent/figs/numbers_solution.json     |  70 +++++
 research/rb-reference-time/incoherent/run_incoherent.py         | 222 +++++++++++++++
 research/rb-reference-time/progress.md                          |  45 +++
 research/rb-reference-time/report_figures.py                    | 249 ++++++++++++++++
 research/rb-reference-time/reruns/2026-12-05_measurement.md     | 161 +++++++++++
 research/rb-reference-time/reruns/compare_runs.py               | 116 ++++++++
 research/rb-reference-time/reruns/design.md                     | 137 +++++++++
 research/rb-reference-time/reruns/figs/e4_fig1_bestfit.png      | Bin 0 -> 57712 bytes
 .../reruns/figs/e4_fig2_marginals_GW240531.png                  | Bin 0 -> 67212 bytes
 .../reruns/figs/e4_fig3_marginals_GW240507.png                  | Bin 0 -> 63744 bytes
 research/rb-reference-time/reruns/figures.py                    | 102 +++++++
 research/rb-reference-time/reruns/run_rerun.py                  |  76 +++++
 research/rb-reference-time/select_events.py                     | 105 +++++++
 research/rb-reference-time/time-edge/2026-12-05_measurement.md  | 110 ++++++++
 research/rb-reference-time/time-edge/design.md                  |  78 ++++++
 research/rb-reference-time/time-edge/figs/e3_edges.md           |   8 +
 research/rb-reference-time/time-edge/figs/e3_fig1_delta.png     | Bin 0 -> 103918 bytes
 research/rb-reference-time/time-edge/figs/e3_fig2_exact.png     | Bin 0 -> 104950 bytes
 research/rb-reference-time/time-edge/figures.py                 |  73 +++++
 research/rb-reference-time/time-edge/run_time_edge.py           | 130 +++++++++
 research/research-notebook.md                                   |  90 ++++++
 53 files changed, 4349 insertions(+)
```

Files that are not new (existing files modified by this branch):

```
M	dot_pe/sample_processing.py
```

## Full diff of the code

### dot_pe/sample_processing.py

```diff
diff --git a/dot_pe/sample_processing.py b/dot_pe/sample_processing.py
index a139002..52f3aac 100644
--- a/dot_pe/sample_processing.py
+++ b/dot_pe/sample_processing.py
@@ -17,7 +17,11 @@ from numpy.typing import NDArray
 from scipy.integrate import cumulative_trapezoid, trapezoid
 from scipy.stats.qmc import Halton
 
-from cogwheel.gw_utils import get_fplus_fcross_0, get_geocenter_delays
+from cogwheel.gw_utils import (
+    get_fplus_fcross_0,
+    get_geocenter_delays,
+    time_delay_from_geocenter,
+)
 
 from . import config
 from .likelihood_calculating import (
@@ -786,7 +790,8 @@ class IntrinsicSampleProcessor:
         Create (n_modes x 2 polarizations x n_frequencies) array.
 
         Uses d_luminosity = 1Mpc and phi_ref = 0, shifted to center for event_data.times,
-        without t_refdet shifts or linear-free time shifts.
+        without t_refdet shifts or linear-free time shifts. The relative-binning reference
+        of `get_summary` adds the arrival time per detector on top of this.
 
         Parameters
         ----------
@@ -840,8 +845,32 @@ class IntrinsicSampleProcessor:
         shift = get_shift(f, self.likelihood.event_data.tcoarse)
         return hplus_hcross_0_mpf * shift
 
+    def get_reference_arrival_times(self) -> NDArray[np.float64]:
+        """
+        Arrival time of the reference waveform in each detector, after `tcoarse`.
+
+        The reference parameters are those `get_summary` uses (`par_dic_0`, updated by
+        `_ref_dic` if present). The arrival time follows cogwheel's convention
+        (`WaveformGenerator._get_shifts`): ``t_geocenter`` plus the delay from the
+        geocenter to the detector at (ra, dec) and `tgps`.
+
+        Returns
+        -------
+        Array of shape (n_detectors,), in seconds.
+        """
+        par_dic = self.likelihood.par_dic_0 | getattr(self.likelihood, "_ref_dic", {})
+        event_data = self.likelihood.event_data
+        delays_d = time_delay_from_geocenter(
+            tuple(event_data.detector_names),
+            par_dic["ra"],
+            par_dic["dec"],
+            event_data.tgps,
+        )
+        return np.ravel(delays_d) + par_dic["t_geocenter"]
+
     def get_summary(
         self,
+        reference_arrival_times_d: Optional[NDArray[np.float64]] = None,
     ) -> Tuple[NDArray[np.complex128], NDArray[np.complex128]]:
         """
         Get the relative-binning summary statistics for likelihood calculations.
@@ -852,6 +881,20 @@ class IntrinsicSampleProcessor:
         all unique combinations of modes, and for the polarizations we calculate the 4 p-p
         combinations.
 
+        The reference waveform of detector d is placed at that detector's arrival time
+        (`get_reference_arrival_times`), as in cogwheel's `RelativeBinningLikelihood`.
+        The ratio of template to reference that relative binning interpolates then carries
+        only the residual time shift between a sample's arrival time and the reference's.
+        The template side is unchanged: `dh_weights_dmpb` multiplies the conjugate of the
+        full template at the bins, including its time shift (`timeshift_dbe`). The arrival
+        time cancels in h0 h0*, so `hh_weights_dmppb` does not depend on it.
+
+        Parameters
+        ----------
+        reference_arrival_times_d
+            Arrival time of the reference per detector after `tcoarse` [s]. None (default)
+            uses `get_reference_arrival_times`. Zeros place the reference at `tcoarse`.
+
         Returns
         -------
         Tuple of (dh_weights_dmpb, hh_weights_dmppb).
@@ -860,25 +903,19 @@ class IntrinsicSampleProcessor:
         """
         # impose zero orbital phase and distance 1Mpc
         par_dic = self.likelihood.par_dic_0 | getattr(self.likelihood, "_ref_dic", {})
+        if reference_arrival_times_d is None:
+            reference_arrival_times_d = self.get_reference_arrival_times()
+        total_delays_d = np.asarray(reference_arrival_times_d, dtype=float)
+        frequencies = self.likelihood.event_data.frequencies
+        fbin = self.likelihood.fbin
 
-        h0_mpf = self.get_hplus_hcross_0(
-            par_dic,
-            f=self.likelihood.event_data.frequencies,
-            force_fslice=True,
-        )
-        h0_mpb = self.get_hplus_hcross_0(par_dic, f=self.likelihood.fbin)
+        h0_mpf = self.get_hplus_hcross_0(par_dic, f=frequencies, force_fslice=True)
+        h0_mpb = self.get_hplus_hcross_0(par_dic, f=fbin)
 
         # Temporarily undo big time shift so waveform is smooth at
         # high frequencies:
-        shift_f = np.exp(
-            -2j
-            * np.pi
-            * self.likelihood.event_data.frequencies
-            * self.likelihood.event_data.tcoarse
-        )
-        shift_fbin = np.exp(
-            -2j * np.pi * self.likelihood.fbin * self.likelihood.event_data.tcoarse
-        )
+        shift_f = np.exp(-2j * np.pi * frequencies * self.likelihood.event_data.tcoarse)
+        shift_fbin = np.exp(-2j * np.pi * fbin * self.likelihood.event_data.tcoarse)
         h0_mpf *= shift_f.conj()
         h0_mpb *= shift_fbin.conj()
         # Ensure reference waveform is smooth and !=0 at high frequency:
@@ -887,13 +924,18 @@ class IntrinsicSampleProcessor:
         h0_mpf *= shift_f
         h0_mpb *= shift_fbin
 
+        # Reference per detector, at that detector's arrival time
+        arrival_df = np.exp(
+            -2j * np.pi * total_delays_d[:, None] * frequencies[None, :]
+        )
+        arrival_db = np.exp(-2j * np.pi * total_delays_d[:, None] * fbin[None, :])
         d_h0_dmpf = (
             self.likelihood.event_data.blued_strain[:, np.newaxis, np.newaxis, :]
-            * h0_mpf.conj()
+            * h0_mpf.conj()[np.newaxis]
+            * arrival_df.conj()[:, np.newaxis, np.newaxis, :]
         )
-
-        dh_weights_dmpb = (
-            self.likelihood._get_summary_weights(d_h0_dmpf) / h0_mpb.conj()
+        dh_weights_dmpb = self.likelihood._get_summary_weights(d_h0_dmpf) / (
+            h0_mpb.conj()[np.newaxis] * arrival_db.conj()[:, np.newaxis, np.newaxis, :]
         )
 
         whitened_h0_dmpf = (
```

### tests/test_reference_time.py (new file)

```diff
diff --git a/tests/test_reference_time.py b/tests/test_reference_time.py
new file mode 100644
index 0000000..363a458
--- /dev/null
+++ b/tests/test_reference_time.py
@@ -0,0 +1,146 @@
+"""The relative-binning reference waveform is placed at each detector's arrival time.
+
+`IntrinsicSampleProcessor.get_summary` used to build the summary weights from a reference at
+`tcoarse`. A signal arriving tens of ms away then loses part of (d|h): the
+template-to-reference ratio carries a linear phase that relative binning does not resolve.
+These tests use an injection 80 ms after `tcoarse` at the geocenter (64 to 71 ms at H, L,
+V) and compare the coherent-stage log-likelihood with cogwheel's FFT-grid value at the
+injection parameters.
+"""
+
+import numpy as np
+import pandas as pd
+import pytest
+from cogwheel import skyloc_angles
+from cogwheel.data import EventData
+from cogwheel.gw_utils import time_delay_from_geocenter
+from lal import GreenwichMeanSiderealTime
+
+from dot_pe import config
+from dot_pe.likelihood_calculating import LikelihoodCalculator, LinearFree
+from dot_pe.sample_processing import ExtrinsicSampleProcessor, IntrinsicSampleProcessor
+from dot_pe.utils import waveform_generator_from_config
+
+M_ARR = [2, 1, 3, 4]
+T_OFFSET = 0.080  # s, injection time after tcoarse at the geocenter
+INJECTION = {
+    "m1": 30.0, "m2": 25.0, "s1z": 0.2, "s2z": -0.1, "s1x_n": 0.0, "s1y_n": 0.0,
+    "s2x_n": 0.0, "s2y_n": 0.0, "iota": 0.8, "l1": 0.0, "l2": 0.0, "f_ref": 50.0,
+    "ra": 1.0, "dec": 0.3, "psi": 0.5, "phi_ref": 0.0, "t_geocenter": T_OFFSET,
+    "d_luminosity": 800.0,
+}  # fmt: skip
+
+
+# ── Fixtures ──
+
+
+@pytest.fixture(scope="module")
+def problem():
+    """Injection in Gaussian noise, a `LinearFree` likelihood with `par_dic_0` at the
+    injection, and its `IntrinsicSampleProcessor`."""
+    event_data = EventData.gaussian_noise("", **config.EVENT_DATA_KWARGS, seed=7)
+    event_data.inject_signal(INJECTION, config.APPROXIMANT)
+    wfg = waveform_generator_from_config(
+        event_data, {"approximant": config.APPROXIMANT, "m_arr": M_ARR}
+    )
+    like = LinearFree(event_data, wfg, INJECTION, config.DEFAULT_FBIN)
+    return like, IntrinsicSampleProcessor(like)
+
+
+def _binned_lnl(like, isp, weights):
+    """Coherent-stage log-likelihood at the injection, with the given summary weights."""
+    dh_weights_dmpb, hh_weights_dmppb = weights
+    ed = like.event_data
+    fbin = like.fbin
+    # template at the bins without the tcoarse factor, as the bank stores it
+    h_impb = (
+        isp.get_hplus_hcross_0(INJECTION, f=fbin)
+        * np.exp(2j * np.pi * fbin * ed.tcoarse)
+    )[None]
+    gmst = GreenwichMeanSiderealTime(ed.tgps)
+    ext = pd.DataFrame(
+        {
+            "lat": [INJECTION["dec"]],
+            "lon": [skyloc_angles.ra_to_lon(INJECTION["ra"], gmst)],
+            "psi": [INJECTION["psi"]],
+            "t_geocenter": [INJECTION["t_geocenter"]],
+        }
+    )
+    response_dpe, timeshift_dbe = ExtrinsicSampleProcessor(
+        ed.detector_names
+    ).get_components(ext, fbin, ed.tcoarse)
+    calc = LikelihoodCalculator(n_phi=8, m_arr=np.array(like.waveform_generator.m_arr))
+    dh_ieo, hh_ieo = calc.get_dh_hh_ieo(
+        dh_weights_dmpb, h_impb, response_dpe, timeshift_dbe, hh_weights_dmppb,
+        like.asd_drift,
+    )  # fmt: skip
+    d = INJECTION["d_luminosity"]
+    return float(np.real(dh_ieo[0, 0, 0])) / d - float(np.real(hh_ieo[0, 0, 0])) / (
+        2 * d**2
+    )
+
+
+def _exact_lnl(like):
+    """cogwheel's FFT-grid log-likelihood at the injection."""
+    h_f = like._get_h_f(INJECTION)
+    return float(
+        np.sum(np.real(like._compute_d_h(h_f))) - 0.5 * np.sum(like._compute_h_h(h_f))
+    )
+
+
+# ── Tests ──
+
+
+def test_reference_arrival_times_follow_cogwheel(problem):
+    """The reference arrival time is t_geocenter plus cogwheel's geocentric delay."""
+    like, isp = problem
+    ed = like.event_data
+    expected = T_OFFSET + np.ravel(
+        time_delay_from_geocenter(
+            tuple(ed.detector_names), INJECTION["ra"], INJECTION["dec"], ed.tgps
+        )
+    )
+    np.testing.assert_allclose(isp.get_reference_arrival_times(), expected, atol=0)
+
+
+def test_hh_weights_do_not_depend_on_arrival_time(problem):
+    """The arrival time cancels in h0 h0*: the (h|h) weights are unchanged."""
+    _, isp = problem
+    n_det = len(isp.likelihood.event_data.detector_names)
+    hh_shifted = isp.get_summary()[1]
+    hh_tcoarse = isp.get_summary(np.zeros(n_det))[1]
+    np.testing.assert_array_equal(hh_shifted, hh_tcoarse)
+
+
+def test_zero_arrival_time_gives_reference_at_tcoarse(problem):
+    """Zero arrival times reproduce the weights of a reference at `tcoarse`."""
+    like, isp = problem
+    ed = like.event_data
+    n_det = len(ed.detector_names)
+    h0_mpf = isp.get_hplus_hcross_0(like.par_dic_0, f=ed.frequencies, force_fslice=True)
+    h0_mpb = isp.get_hplus_hcross_0(like.par_dic_0, f=like.fbin)
+    s_f = np.exp(-2j * np.pi * ed.frequencies * ed.tcoarse)
+    s_b = np.exp(-2j * np.pi * like.fbin * ed.tcoarse)
+    h0_mpf, h0_mpb = h0_mpf * s_f.conj(), h0_mpb * s_b.conj()
+    like._stall_ringdown(h0_mpf, h0_mpb)
+    h0_mpf, h0_mpb = h0_mpf * s_f, h0_mpb * s_b
+    expected = (
+        like._get_summary_weights(ed.blued_strain[:, None, None, :] * h0_mpf.conj())
+        / h0_mpb.conj()
+    )
+    np.testing.assert_allclose(
+        isp.get_summary(np.zeros(n_det))[0], expected, rtol=1e-12, atol=0
+    )
+
+
+def test_binned_lnl_matches_exact_with_arrival_time(problem):
+    """With the reference at the arrival time, the binned log-likelihood of a signal 80 ms
+    after `tcoarse` equals the exact one; with the reference at `tcoarse`, it does not."""
+    like, isp = problem
+    n_det = len(like.event_data.detector_names)
+    exact = _exact_lnl(like)
+    assert exact > 50  # a loud enough injection for the loss to show
+    fixed = _binned_lnl(like, isp, isp.get_summary())
+    at_tcoarse = _binned_lnl(like, isp, isp.get_summary(np.zeros(n_det)))
+    assert abs(fixed - exact) < 0.1, (fixed, exact)
+    assert exact - at_tcoarse > 0.5, (at_tcoarse, exact)
```

## Research files

All are new; none affects the package. To see one in full: `git show HEAD:<path>`, or browse `research/rb-reference-time/` on the branch. Figures (PNG) are listed in the summary above as binary.
