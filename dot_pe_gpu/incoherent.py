"""Incoherent (single-detector) stage of dot-PE on the GPU.

Device counterpart of ``dot_pe.inference.run_for_single_detector`` over all detectors,
plus the linear-free time shift of
``IntrinsicSampleProcessor.get_relative_linfree_dt_from_waveform``:

1. h = amp exp(i phase); the time shift dt_i is the slope of a weighted linear fit of
   the unwrapped phase of h(2, 2, +) / h_ref against frequency, dt = -slope / (2 pi),
   with numpy ``Polynomial.fit`` weights w = polyfit_weights sqrt(|ratio|) (least
   squares in w * residual); the phase gets + 2 pi dt f.
2. Per detector: <d|h> on a grid of n_t arrival times (above the detector), and <h|h>
   per polarization pair, on the phase grid, all in float64; per (phase, time) the 2x2
   polarization solve r = <h|h>^-1 <d|h>, lnl = r . <d|h> / 2, masked where
   det <h|h> <= 0 or |r| > 1 (best-fit distance below 1 Mpc); the template's lnlike is
   the maximum over (phase, time).

The CPU setup objects (one ``SingleDetectorProcessor`` per detector, built once) supply
the relative-binning weights; nothing per template runs on the CPU.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp
    from dot_pe.single_detector import SingleDetectorProcessor


# ── CUDA kernel ───────────────────────────────────────────────────────────


def mode_defines(n_modes: int) -> tuple[str, str]:
    """
    Compiler options that set the kernels' mode counts.

    The kernels keep per-mode values in fixed-size arrays, so the counts are
    compile-time constants: NM, the number of harmonic modes, and NMM = NM (NM + 1) / 2,
    the number of mode pairs (m, m') with m <= m'.

    Parameters
    ----------
    n_modes
        Number of harmonic modes of the bank, ``len(m_arr)``.

    Returns
    -------
    ("-DNM=...", "-DNMM=...") for ``cupy.RawModule(options=...)``.
    """
    return f"-DNM={n_modes}", f"-DNMM={n_modes * (n_modes + 1) // 2}"


# NM and NMM come from mode_defines.
_KERNEL_SRC = r"""
#define INF_F __int_as_float(0x7f800000)

// One thread per (template i, phase o): max over the time grid of the polarization-solved lnlike.
// All in double (<d|h> from a complex128 matmul, <h|h>, the inverse and the quadratic form): for
// templates whose two polarizations are nearly degenerate, the solve depends on the difference of
// the two polarizations' <d|h>, which float32 loses (P5, GW240923_204006 bank 2 template 692874:
// 117.7 instead of 14.6 in L; design note research/acceptance/2026-11-27_incoherent_precision.md).
extern "C" __global__ void k_single_det(
        const double2* __restrict__ dh,   // (i, m, p, t)
        const double2* __restrict__ hh,   // (i, M, p, P)
        const double2* __restrict__ dph,  // (m, o)
        const double2* __restrict__ hph,  // (M, o)
        int n_i, int nphi, int nt, float* __restrict__ out_io) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)n_i * nphi) return;
    int i = (int)(k / nphi), o = (int)(k % nphi);
    double h[2][2] = {{0., 0.}, {0., 0.}};
    #pragma unroll
    for (int M = 0; M < NMM; ++M) {
        double2 f = hph[M * nphi + o];
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            #pragma unroll
            for (int P = 0; P < 2; ++P) {
                double2 v = hh[((long long)(i * NMM + M) * 2 + p) * 2 + P];
                h[p][P] += v.x * f.x - v.y * f.y;
            }
    }
    double det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    float best = -INF_F;
    if (det > 0.0) {
        double inv00 = h[1][1] / det, inv01 = -h[0][1] / det;
        double inv10 = -h[1][0] / det, inv11 = h[0][0] / det;
        double2 f[NM];
        #pragma unroll
        for (int m = 0; m < NM; ++m) f[m] = dph[m * nphi + o];
        const double2* d0 = dh + (long long)i * NM * 2 * nt;
        double bestd = -1.0 / 0.0;
        for (int t = 0; t < nt; ++t) {
            double a0 = 0., a1 = 0.;
            #pragma unroll
            for (int m = 0; m < NM; ++m) {
                double2 v0 = d0[(m * 2 + 0) * nt + t], v1 = d0[(m * 2 + 1) * nt + t];
                a0 += v0.x * f[m].x - v0.y * f[m].y;
                a1 += v1.x * f[m].x - v1.y * f[m].y;
            }
            double r0 = inv00 * a0 + inv01 * a1, r1 = inv10 * a0 + inv11 * a1;
            double lnl = 0.5 * (r0 * a0 + r1 * a1);
            if (r0 * r0 + r1 * r1 <= 1.0 && lnl > bestd) bestd = lnl;  // d_best = 1/|r| >= 1 Mpc
        }
        best = (float)bestd;
    }
    out_io[k] = best;
}
"""


# ── linear-free time shift and detector time grid ─────────────────────────


def linfree_dt(
    xp,
    h2plus: np.ndarray,
    h2plus0: np.ndarray,
    polyfit_w: np.ndarray,
    fbin: np.ndarray,
) -> np.ndarray:
    """
    Linear-free time shift per template, as
    ``IntrinsicSampleProcessor.get_relative_linfree_dt_from_waveform``.

    The time shift is -slope / (2 pi) of numpy ``Polynomial.fit(fbin, dphase, 1, w)``,
    with dphase the unwrapped phase of h2plus / h2plus0 and
    w = polyfit_w sqrt(|ratio|). ``fit`` minimizes sum (w residual)^2, hence the
    weights w^2 below.

    Parameters
    ----------
    xp
        Array module, ``numpy`` or ``cupy``.
    h2plus
        (i, b) complex: the templates' (2, 2) mode, plus polarization.
    h2plus0
        (b,) complex: the same for the reference waveform.
    polyfit_w
        (b,) fit weights of the likelihood (``_polyfit_weights``).
    fbin
        (b,) frequencies [Hz].

    Returns
    -------
    (i,) time shifts [s].
    """
    ratio = h2plus / h2plus0[None]
    dphase = xp.unwrap(xp.angle(ratio), axis=-1)
    w2 = (polyfit_w[None] * xp.sqrt(xp.abs(ratio))) ** 2
    x = fbin[None]
    sw = w2.sum(axis=1, keepdims=True)
    xm = (w2 * x).sum(axis=1, keepdims=True) / sw
    ym = (w2 * dphase).sum(axis=1, keepdims=True) / sw
    slope = (w2 * (x - xm) * (dphase - ym)).sum(axis=1) / (w2 * (x - xm) ** 2).sum(
        axis=1
    )
    return -slope / (2 * np.pi)


def single_detector_timeshifts(
    sdp: SingleDetectorProcessor, par_dic_0: dict, n_t: int
) -> np.ndarray:
    """
    Time-shift phasors of ``run_for_single_detector`` (sky position above the
    detector).

    Parameters
    ----------
    sdp
        Single-detector processor of one detector.
    par_dic_0
        Reference parameters.
    n_t
        Number of arrival times on the grid, spaced by the data's time step.

    Returns
    -------
    timeshifts_dbt, (1, b, t) complex128: exp(-2 pi i f t).
    """
    from cogwheel import skyloc_angles
    from cogwheel.gw_utils import DETECTORS, get_geocenter_delays

    det_name = sdp.likelihood.event_data.detector_names[0]
    tgps = sdp.likelihood.event_data.tgps
    lat, lon = skyloc_angles.cart3d_to_latlon(
        skyloc_angles.normalize(DETECTORS[det_name].location)
    )
    par_dic = sdp.transform_par_dic_by_sky_poisition(
        det_name, par_dic_0, lon, lat, tgps
    )
    delay = get_geocenter_delays(det_name, par_dic["lat"], par_dic["lon"])[0]
    tcoarse = sdp.likelihood.event_data.tcoarse
    t_grid = (np.arange(n_t) - n_t // 2) * (sdp.likelihood.event_data.times[1])
    t_grid += par_dic["t_geocenter"] + tcoarse + delay
    return np.exp(
        -2j * np.pi * t_grid[None, None, :] * sdp.likelihood.fbin[None, :, None]
    )


# ── device stage ──────────────────────────────────────────────────────────


class IncoherentGPU:
    """
    Per-detector device constants of the incoherent stage; ``run_batch`` scores a
    batch of templates on all detectors.

    Parameters
    ----------
    sdps
        One ``SingleDetectorProcessor`` per detector, in the event's detector order
        (``dot_pe.inference._create_single_detector_processor``).
    par_dic_0
        Reference parameters.
    n_t, n_phi
        Sizes of the time and phase grids, as in ``run_for_single_detector``.
    m_arr
        m of the bank's harmonic modes (any number; must include 2).
    dt_likelihood
        Likelihood whose ``_h2plus0_fbin`` and ``_polyfit_weights`` define the
        linear-free time shift (default: the first detector's, as the CPU incoherent
        stage).
    """

    THREADS = 256

    def __init__(
        self,
        sdps: list[SingleDetectorProcessor],
        par_dic_0: dict,
        n_t: int,
        n_phi: int,
        m_arr: np.ndarray,
        dt_likelihood=None,
    ):
        import cupy as cp

        self.cp = cp
        self.m_arr = np.asarray(m_arr)
        if 2 not in self.m_arr:
            raise ValueError(
                f"m_arr {self.m_arr.tolist()} has no m = 2 "
                "(the linear-free time shift is fitted on the (2, 2) mode)"
            )
        self.n_modes = len(self.m_arr)
        self.n_t, self.n_phi = int(n_t), int(n_phi)
        lk = dt_likelihood or sdps[0].likelihood
        self.fbin_h = np.asarray(lk.fbin, float)
        self.fbin = cp.asarray(self.fbin_h)
        self.h2plus0 = cp.asarray(np.asarray(lk._h2plus0_fbin, np.complex128))
        self.polyfit_w = cp.asarray(np.asarray(lk._polyfit_weights, float))
        self.m2 = list(self.m_arr).index(2)
        self.m_inds, self.mprime_inds = map(
            list,
            zip(*itertools.combinations_with_replacement(range(self.n_modes), 2)),
        )
        phi = np.linspace(0, 2 * np.pi, self.n_phi, endpoint=False)
        # complex128 phasors of <d|h> (m, o) and <h|h> (M, o)
        self.dph = cp.asarray(np.exp(-1j * np.outer(self.m_arr, phi)))
        self.hph = cp.asarray(
            np.exp(
                1j
                * np.outer(self.m_arr[self.m_inds] - self.m_arr[self.mprime_inds], phi)
            ).astype(np.complex128)
        )
        self.dets = []
        for sdp in sdps:
            drift_inv2 = float(sdp.likelihood.asd_drift[0]) ** -2
            ts = single_detector_timeshifts(sdp, par_dic_0, self.n_t)[0]  # (b, t)
            self.dets.append(
                {
                    # (m, p, b) complex128
                    "dh_w": cp.asarray(np.asarray(sdp.dh_weights_dmpb[0]) * drift_inv2),
                    # (M, p, P, b) complex128
                    "hh_w": cp.asarray(
                        np.asarray(sdp.hh_weights_dmppb[0]) * drift_inv2
                    ),
                    # (b, t) complex128
                    "tsc": cp.asarray(np.conj(ts)),
                }
            )
        self.kernel = cp.RawModule(
            code=_KERNEL_SRC,
            options=("--use_fast_math", *mode_defines(self.n_modes)),
        ).get_function("k_single_det")

    def linfree_dt(self, h: cp.ndarray) -> cp.ndarray:
        """
        Linear-free time shift of each template (``linfree_dt``).

        Parameters
        ----------
        h
            (i, m, p, b) complex128 raw waveforms, without time shift.

        Returns
        -------
        (i,) time shifts [s], device.
        """
        return linfree_dt(
            self.cp, h[:, self.m2, 0], self.h2plus0, self.polyfit_w, self.fbin
        )

    def run_batch(
        self,
        amp: np.ndarray,
        phase: np.ndarray,
        dt: np.ndarray | None = None,
        return_raw: bool = False,
    ) -> tuple[np.ndarray, cp.ndarray, cp.ndarray]:
        """
        Incoherent log-likelihood of a batch of templates on every detector.

        Parameters
        ----------
        amp, phase
            (i, m, p, b) float64 amplitudes and phases, host or device.
        dt
            (i,) time shifts [s] to apply (default: fitted, ``linfree_dt``).
        return_raw
            Return the waveforms without the time shift, in complex128.

        Returns
        -------
        lnlike_di
            (d, i) host float64: maximum over (phase, time) per detector.
        dt
            (i,) device time shifts [s].
        h
            (i, m, p, b) device waveforms: complex64 with dt applied, or (with
            ``return_raw``) complex128 without it.
        """
        cp = self.cp
        h = cp.asarray(amp) * cp.exp(1j * cp.asarray(phase))
        h_raw = (
            h if return_raw else None
        )  # complex128; the caller scales before any cast
        if dt is None:
            dt = self.linfree_dt(h)
        else:
            dt = cp.asarray(dt)
        h = h * cp.exp(
            2j * np.pi * dt[:, None, None, None] * self.fbin[None, None, None, :]
        )
        n_i = h.shape[0]
        hc = cp.conj(h)
        out = np.empty((len(self.dets), n_i))
        res = cp.empty(n_i * self.n_phi, cp.float32)
        grid = ((n_i * self.n_phi + self.THREADS - 1) // self.THREADS,)
        for d, det in enumerate(self.dets):
            # (i m p, b) complex128
            x = (det["dh_w"][None] * hc).reshape(n_i * self.n_modes * 2, -1)
            dh = cp.ascontiguousarray(cp.matmul(x, det["tsc"]))  # (i m p, t)
            hh = cp.einsum(
                "MpPb, iMpb, iMPb -> iMpP",
                det["hh_w"],
                h[:, self.m_inds],
                hc[:, self.mprime_inds],
            )  # complex128
            hh = cp.ascontiguousarray(hh)
            self.kernel(
                grid,
                (self.THREADS,),
                (
                    dh,
                    hh,
                    self.dph,
                    self.hph,
                    np.int32(n_i),
                    np.int32(self.n_phi),
                    np.int32(self.n_t),
                    res,
                ),
            )
            out[d] = res.reshape(n_i, self.n_phi).max(axis=1).get()
        return out, dt, (h_raw if return_raw else h.astype(cp.complex64))


# ── numpy mirror (CPU tests) ──────────────────────────────────────────────


def single_det_lnlike_numpy(
    dh_w: np.ndarray,
    hh_w: np.ndarray,
    h: np.ndarray,
    tsc: np.ndarray,
    n_phi: int,
    m_arr: np.ndarray,
    dtype=np.float64,
) -> np.ndarray:
    """
    Numpy mirror of ``k_single_det`` and the maximum over phase, for CPU tests.

    Parameters
    ----------
    dh_w, hh_w
        (m, p, b) and (M, p, P, b) relative-binning weights with the ASD drift
        applied.
    h
        (i, m, p, b) complex128 waveforms with the time shift applied.
    tsc
        (b, t) conjugate time-shift phasors.
    n_phi
        Size of the phase grid.
    m_arr
        Harmonic modes.
    dtype
        ``np.float64`` (the device's precision, default) or ``np.float32``, which
        casts <d|h> to complex64 as an earlier device version did, to show the
        precision loss on nearly degenerate polarizations. <h|h>, its inverse and the
        quadratic form are float64 in both.

    Returns
    -------
    (i,) maximum log-likelihood over (phase, time); -inf where no point is valid.
    """
    m_arr = np.asarray(m_arr)
    ctype = np.complex64 if dtype == np.float32 else np.complex128
    m_inds, mp_inds = map(
        list, zip(*itertools.combinations_with_replacement(range(len(m_arr)), 2))
    )
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    dph = np.exp(-1j * np.outer(m_arr, phi)).astype(ctype)
    hph = np.exp(1j * np.outer(m_arr[m_inds] - m_arr[mp_inds], phi))
    n_i = h.shape[0]
    x = (dh_w[None] * np.conj(h)).reshape(n_i * len(m_arr) * 2, -1).astype(ctype)
    dh = (x @ tsc.astype(ctype)).reshape(n_i, len(m_arr), 2, -1)  # (i, m, p, t)
    hh = np.einsum(
        "MpPb, iMpb, iMPb -> iMpP", hh_w, h[:, m_inds], np.conj(h[:, mp_inds])
    )
    a = (
        np.einsum("impt, mo -> iotp", dh, dph).real.astype(dtype).astype(float)
    )  # (i, o, t, p)
    H = np.einsum("iMpP, Mo -> iopP", hh, hph).real  # (i, o, p, P)
    det = H[..., 0, 0] * H[..., 1, 1] - H[..., 0, 1] * H[..., 1, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.stack(
            [
                np.stack([H[..., 1, 1] / det, -H[..., 0, 1] / det], -1),
                np.stack([-H[..., 1, 0] / det, H[..., 0, 0] / det], -1),
            ],
            -2,
        )
        r = np.einsum("iopP, iotP -> iotp", inv, a)
        lnl = 0.5 * (r * a).sum(-1)
    ok = ((r**2).sum(-1) <= 1) & (det[..., None] > 0)
    return np.where(ok, lnl, -np.inf).max(axis=(1, 2))
