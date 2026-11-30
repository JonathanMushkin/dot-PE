"""GPU tests of dot_pe_gpu against the CPU code (need CuPy, a CUDA device and
lalsimulation).

One tiny problem is built once per module: a 512-template bank around a signal injected
into Gaussian noise (H, L, V), and a CPU run of ``dot_pe.mp_inference.run`` on it
(bestfit). The GPU runs are compared with it:

1. the lookup table against cogwheel's;
2. a GPU run on the CPU run's intrinsic selection and extrinsic samples (bestfit): same
   reference waveform, ln Z and effective sample sizes, and the same kept rows;
3. a fresh GPU run: the same incoherent selection as the CPU run, up to templates at the
   threshold;
4. the fresh run with the waveforms streamed from disk instead of kept on the device:
   identical;
5. priority sampling: the evidence estimate is unbiased over selection seeds, against
   the exact value (no thinning);
6. banks with other mode sets (m = 2 only; m = 2, 3): checks 2 and 3 on their own CPU
   runs.

These replace the research gate scripts (research/coherent-kernel/gpu_check.py,
research/incoherent-gpu/gpu_check.py) as the permanent checks; tolerances are theirs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.gpu

APPROXIMANT = "IMRPhenomXODE"
BANK_SIZE = 512
BLOCKSIZE = 64
N_EXT = 64
N_PHI = 16
N_T = 32
SEED = 20261129
INJECTION = dict(
    m1=30.0,
    m2=25.0,
    s1x_n=0.0,
    s1y_n=0.0,
    s1z=0.05,
    s2x_n=0.0,
    s2y_n=0.0,
    s2z=-0.05,
    iota=np.pi / 3,
    ra=1.0,
    dec=0.3,
    psi=0.4,
    phi_ref=0.7,
    d_luminosity=900.0,
    t_geocenter=0.0,
    l1=0.0,
    l2=0.0,
    f_ref=50.0,
)


def _bank(path, m_arr=(2, 1, 3, 4)):
    """Build a 512-template bank around the injection in `path`, with the harmonic
    modes of ``APPROXIMANT`` whose m is in `m_arr`."""
    from dot_pe import config, waveform_banks

    rng = np.random.default_rng(0)
    n = BANK_SIZE
    samples = pd.DataFrame(
        {
            "m1": INJECTION["m1"] + 1.5 * rng.normal(size=n),
            "m2": INJECTION["m2"] + 1.5 * rng.normal(size=n),
            "s1z": 0.1 * rng.normal(size=n),
            "s1x_n": np.zeros(n),
            "s1y_n": np.zeros(n),
            "s2z": 0.1 * rng.normal(size=n),
            "s2x_n": np.zeros(n),
            "s2y_n": np.zeros(n),
            "iota": rng.uniform(0, np.pi, n),
            "log_prior_weights": np.zeros(n),
        }
    )
    path.mkdir()
    samples.to_feather(path / "intrinsic_sample_bank.feather")
    cfg = {
        "bank_size": n,
        "fbin": config.DEFAULT_FBIN.tolist(),
        "f_ref": 50.0,
        "approximant": APPROXIMANT,
        "blocksize": BLOCKSIZE,
        "m_arr": list(m_arr),
    }
    json.dump(cfg, open(path / "bank_config.json", "w"))
    waveform_banks.create_waveform_bank_from_samples(
        samples_path=path / "intrinsic_sample_bank.feather",
        bank_config_path=path / "bank_config.json",
        waveform_dir=path / "waveforms",
        n_pool=1,
        blocksize=BLOCKSIZE,
        approximant=APPROXIMANT,
    )
    return path


def _kwargs(tmp, event, bank, name, **kw):
    """Keyword arguments of ``mp_inference.run`` / ``dot_pe_gpu.run.run`` for the tiny
    problem."""
    m1, m2 = INJECTION["m1"], INJECTION["m2"]
    return (
        dict(
            event=str(event),
            bank_folder=[str(bank)],
            n_ext=N_EXT,
            n_phi=N_PHI,
            n_t=N_T,
            blocksize=BLOCKSIZE,
            single_detector_blocksize=BLOCKSIZE,
            seed=SEED,
            draw_subset=False,
            event_dir=str(tmp),
            rundir=str(tmp / name),
            mchirp_guess=(m1 * m2) ** 0.6 / (m1 + m2) ** 0.2,
        )
        | kw
    )


def _problem(tmp, m_arr=(2, 1, 3, 4)):
    """The injected event, a bank with modes `m_arr` and a CPU run on them
    (bestfit)."""
    pytest.importorskip("lalsimulation")
    from cogwheel.data import EventData
    from dot_pe import config, mp_inference

    ed = EventData.gaussian_noise("tiny", **config.EVENT_DATA_KWARGS, seed=1)
    ed.inject_signal(INJECTION, APPROXIMANT)
    event = tmp / "tiny.npz"
    ed.to_npz(filename=event)
    bank = _bank(tmp / "bank", m_arr)
    cpu = mp_inference.run(**_kwargs(tmp, event, bank, "cpu", n_workers=2))
    return {"tmp": tmp, "event": event, "bank": bank, "cpu": Path(cpu)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny problem with the four modes m = 2, 1, 3, 4."""
    return _problem(tmp_path_factory.mktemp("gpu"))


def _summary(rd):
    """``summary_results.json`` of a run directory."""
    return json.load(open(Path(rd) / "summary_results.json"))


def _posterior(rd):
    """The ``Posterior`` saved in a run directory."""
    from cogwheel.utils import read_json

    return read_json(Path(rd) / "Posterior.json")


def _par_dic_0(rd):
    """Reference parameters of a run directory."""
    return _posterior(rd).likelihood.par_dic_0


def test_lookup_table_matches_cogwheel():
    """The device lookup table equals cogwheel's within 2e-3."""
    import cupy as cp
    from cogwheel.likelihood import LookupTable
    from dot_pe_gpu.lookup_table import GPULookupTable

    rng = np.random.default_rng(0)
    norm_h = 10 ** rng.uniform(0.5, 7.5, 200_000)
    dh, hh = rng.uniform(-40, 120, norm_h.size) * norm_h, norm_h**2
    got = (
        GPULookupTable()
        .lnlike_marginalized(cp.asarray(dh, cp.float32), cp.asarray(hh, cp.float32))
        .get()
    )
    assert np.abs(got - LookupTable().lnlike_marginalized(dh, hh)).max() <= 2e-3


def _run_recycled(problem):
    """GPU run on the CPU run's intrinsic selection and extrinsic samples (bestfit)."""
    from dot_pe_gpu.run import run

    cpu = problem["cpu"]
    rd = run(
        **_kwargs(
            problem["tmp"],
            problem["event"],
            problem["bank"],
            "gpu_recycled",
            load_inds=True,
            inds_path={"bank_0": str(cpu / "banks/bank_0/intrinsic_samples.npz")},
            extrinsic_samples=str(cpu / "extrinsic_samples.feather"),
        )
    )
    return Path(rd)


def _check_recycled(cpu, recycled):
    """Same reference waveform, ln Z, effective sample sizes and kept rows."""
    assert _par_dic_0(recycled) == _par_dic_0(cpu), (
        "different reference waveform: results not comparable"
    )
    a, b = _summary(cpu), _summary(recycled)
    assert abs(a["ln_evidence"] - b["ln_evidence"]) <= 1e-3
    for k in ("n_effective_i", "n_effective_e"):
        assert b[k] == pytest.approx(a[k], rel=1e-2)
    cols = ["i", "e", "o", "bestfit_lnlike", "lnl_marginalized"]
    pa = pd.read_feather(cpu / "banks/bank_0/prob_samples.feather", columns=cols)
    pb = pd.read_feather(recycled / "banks/bank_0/prob_samples.feather", columns=cols)
    m = pa.merge(pb, on=["i", "e", "o"], suffixes=("_c", "_g"))
    assert len(m) >= 0.999 * max(len(pa), len(pb))
    assert np.abs(m.bestfit_lnlike_c - m.bestfit_lnlike_g).max() <= 1e-3
    assert np.abs(m.lnl_marginalized_c - m.lnl_marginalized_g).max() <= 2e-3


def _check_selection(cpu, gpu):
    """The GPU run selects the CPU run's templates, up to 1% at the threshold, with
    the same incoherent log-likelihoods."""
    za = np.load(cpu / "banks/bank_0/intrinsic_samples.npz")
    zb = np.load(gpu / "banks/bank_0/intrinsic_samples.npz")
    a, b = set(za["inds"].tolist()), set(zb["inds"].tolist())
    assert len(a ^ b) <= max(1, len(a) // 100), (len(a), len(b), len(a ^ b))
    common = sorted(a & b)
    la = dict(zip(za["inds"].tolist(), za["incoherent_lnlikes"]))
    lb = dict(zip(zb["inds"].tolist(), zb["incoherent_lnlikes"]))
    assert max(abs(la[i] - lb[i]) for i in common) <= 1e-4


@pytest.fixture(scope="module")
def recycled(tiny):
    """GPU run on the tiny problem's CPU selection and extrinsic samples."""
    return _run_recycled(tiny)


def test_recycled_bestfit_matches_cpu(tiny, recycled):
    """Same reference waveform, ln Z, effective sample sizes and kept rows as the CPU
    run."""
    _check_recycled(tiny["cpu"], recycled)


@pytest.fixture(scope="module")
def fresh(tiny):
    """Fresh GPU runs with the waveforms kept on the device and streamed from disk."""
    from dot_pe_gpu.run import run

    out = {}
    for name, resident in (("gpu_fresh", True), ("gpu_fresh_stream", False)):
        out[name] = Path(
            run(
                **_kwargs(
                    tiny["tmp"], tiny["event"], tiny["bank"], name, residency=resident
                )
            )
        )
    return out


def test_fresh_selection_matches_cpu(tiny, fresh):
    """The fresh run selects the CPU run's templates, up to 1% at the threshold."""
    _check_selection(tiny["cpu"], fresh["gpu_fresh"])


@pytest.mark.parametrize("m_arr", [(2,), (2, 3)], ids=["m2", "m23"])
def test_other_mode_sets_match_cpu(tmp_path_factory, m_arr):
    """Banks with other mode sets (one mode, and two modes with three mode pairs):
    the recycled run matches the CPU run, and a fresh run selects its templates."""
    from dot_pe_gpu.run import run

    problem = _problem(tmp_path_factory.mktemp(f"gpu_modes_{len(m_arr)}"), m_arr)
    amp = np.load(problem["bank"] / "waveforms/amplitudes_block_0.npy")
    assert amp.shape[1] == len(m_arr), amp.shape  # (n, n_modes, n_pol, n_fbin)
    cpu = problem["cpu"]
    _check_recycled(cpu, _run_recycled(problem))
    fresh = Path(
        run(**_kwargs(problem["tmp"], problem["event"], problem["bank"], "gpu_fresh"))
    )
    _check_selection(cpu, fresh)


def test_memory_monitor_device_peak():
    """The device peak of a stage counts an array allocated and freed inside it."""
    import cupy as cp
    from dot_pe_gpu.memory import MemoryMonitor

    mon = MemoryMonitor(interval=0.05).start()
    mon.begin("alloc")
    x = cp.ones(int(0.5e9 / 8))
    del x
    mon.end("alloc")
    mon.stop()
    s = mon.summary()["stages"]["alloc"]
    assert 0.5 <= s["device_used_peak_gb"] <= 0.6
    assert s["device_total_peak_gb"] >= s["device_used_peak_gb"]


def test_gpu_timing_has_memory(fresh):
    """``gpu_timing.json`` has a memory entry per stage and for the run."""
    t = json.load(open(fresh["gpu_fresh"] / "gpu_timing.json"))
    stages = t["memory"]["stages"]
    assert set(stages) == set(t["stages_seconds"]) | {"run"}
    assert stages["2_incoherent"]["device_used_peak_gb"] > 0
    assert stages["run"]["device_used_peak_gb"] >= max(
        s["device_used_peak_gb"] for s in stages.values()
    )
    assert stages["run"]["host_peak_gb"] > 0


def test_streaming_equals_resident(fresh):
    """Streaming the waveforms from disk gives the resident run's results."""
    a, b = _summary(fresh["gpu_fresh"]), _summary(fresh["gpu_fresh_stream"])
    for k in ("ln_evidence", "n_effective_i", "n_effective_e"):
        assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-9)


def test_priority_sampling_unbiased(tiny):
    """Bank-level ln Z from coherent_bank_gpu: thinned to `size_limit` rows by priority
    sampling over 20 seeds, against the exact value (size_limit above the number of
    rows).
    """
    from cogwheel.data import EventData
    from dot_pe.utils import resolve_bank_modes
    from dot_pe_gpu.coherent_stage import coherent_bank_gpu
    from dot_pe_gpu.lookup_table import GPULookupTable
    from dot_pe_gpu.stages import H_SCALE

    cpu, tmp = tiny["cpu"], tiny["tmp"]
    post = _posterior(cpu)
    cfg = json.load(open(tiny["bank"] / "bank_config.json"))
    z = np.load(cpu / "banks/bank_0/intrinsic_samples.npz")
    order = np.argsort(z["inds"])
    common = dict(
        bank_id="bank_0",
        bank_index=0,
        bank_path=tiny["bank"],
        event_data=EventData.from_npz(filename=tiny["event"]),
        par_dic_0=post.likelihood.par_dic_0,
        fbin=np.asarray(cfg["fbin"]),
        approximant=cfg["approximant"],
        m_arr=resolve_bank_modes(cfg)[1],
        n_phi=N_PHI,
        n_ext=N_EXT,
        n_int_k=BANK_SIZE,
        inds=z["inds"][order],
        h_raw_scaled=None,
        h_scale=H_SCALE,
        blocksize=BLOCKSIZE,
        max_bestfit_lnlike_diff=20,
        rundir=cpu,
        row_selection="phase_marginalized_priority",
        selected_lnlikes=z["incoherent_lnlikes"][order],
        lookup=GPULookupTable(),
    )
    exact = coherent_bank_gpu(
        **common, size_limit=10**9, selection_seed=0, bank_rundir=tmp / "prio_exact"
    )
    n_rows = len(
        pd.read_feather(tmp / "prio_exact/prob_samples.feather", columns=["i"])
    )
    k = max(10, n_rows // 10)
    assert n_rows > 2 * k, n_rows
    est = np.array(
        [
            coherent_bank_gpu(
                **common, size_limit=k, selection_seed=s, bank_rundir=tmp / f"prio_{s}"
            )["lnZ_k"]
            for s in range(1, 21)
        ]
    )
    ratio = np.exp(est - exact["lnZ_k"])  # unbiased for 1
    zscore = (ratio.mean() - 1) / (ratio.std(ddof=1) / np.sqrt(len(ratio)))
    assert abs(zscore) < 3.29, (ratio.mean(), ratio.std(ddof=1), zscore)
