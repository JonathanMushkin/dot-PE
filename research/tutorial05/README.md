# Tutorial 5 on the GPU (2026-11-30)

Question: does `dot_pe_gpu.run` run a tutorial-style problem as it is, outside the o4a/o4b
setups, and on a GPU model other than the L40S used so far?

## Setup

1. **Event and bank:** those of `notebooks/05_run_inference_mp`, read in place:
   - an IMRPhenomXPHM injection in Gaussian noise (HLV, O3 ASDs, chirp mass 20 M_sun);
   - a bank of 2^16 IMRPhenomXPHM templates (chirp mass 15 to 30 M_sun).
2. **Settings:** those of the tutorial's `mp_inference.run` cell: n_ext 1024, n_phi 50, n_t 128,
   blocksize 512, seed 42, `draw_subset=True`, bestfit row selection.
3. **The two runs:**
   - CPU: `mp_inference.run` on 8 cores (job 939518);
   - GPU: `dot_pe_gpu.run.run` on one NVIDIA A40, shared, 4 cores. The event is passed as a
     cogwheel `EventData` object.
4. **Scripts:**
   - `run_tutorial05.py` runs either path;
   - `gpu_job.py` runs `pytest tests/gpu` and then the GPU path in one job;
   - the comparison is `research/acceptance/compare.py MP_RUNDIR GPU_RUNDIR`.

## Results

| Job | What | Outcome |
|---|---|---|
| 939512 | GPU path, setup stage only, on a CPU node (dry run) | stage 1 in 31 s; the `EventData` input works |
| 939576 | `pytest tests/gpu` on the A40 | 40 passed in 715 s (L40S: 474 s) |
| 939576 | tutorial, GPU, own extrinsic draw | ran to completion |
| 940044 | tutorial, GPU, with the MP run's `extrinsic_samples.feather` | matches MP (regime 1, all checks pass) |

| | MP, 8 cores | GPU, own draw | GPU, MP's extrinsic samples |
|---|---|---|---|
| wall time [s] | 407 | 182 | 116 |
| stage 2 incoherent [s] | 88.4 | 23.6 | — |
| stage 4 extrinsic draw [s] | 139.2 | 110.9 | not run (reused) |
| stage 5 coherent [s] | 107.4 | 10.3 | — |
| ln Z | −0.9663 | −1.0026 | −0.9663 (Δ 1.5e-5) |
| n_eff_i | 259.1 | 401.4 | 259.1 |
| n_eff_e | 14.0 | 56.8 | 14.0 |

1. **Same extrinsic samples (job 940044):** the GPU run equals the MP run to float32 precision:
   - |Δ ln Z| = 1.5e-5;
   - the n_eff ratios are 1.0001;
   - every marginal's Jensen–Shannon divergence is at its bootstrap floor (0.018 to 0.024 bits).
2. **Own extrinsic draw:** with the same seed, the GPU run drew different extrinsic samples from
   MP (`same_extrinsic: false`). This is the regime 2 of `research/acceptance/design.md`:
   - |Δ ln Z| = 0.036;
   - the n_eff differences come from the different extrinsic sample sets.

   Judging this regime needs seed scatter, which was not run here.
3. **Memory:**
   - device arrays peaked at 2.4 GB, and the CuPy pool at 3.6 GB;
   - the host peaked at 6.7 GB, in postprocessing.

   The A40 was shared, and its whole-device figure (13 to 17 GB) includes another job.
4. **Not covered:**
   - a machine outside this cluster;
   - the pip-wheel CUDA install (`cupy-cuda12x[ctk]`);
   - a bank with a mode set other than [2, 1, 3, 4] (added later the same day:
     `tests/gpu/test_gpu.py::test_other_mode_sets_match_cpu`).
