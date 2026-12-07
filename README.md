![dot-pe logo](dot-pe-logo-white-bg.png)

## Purpose

DOT-PE is a Python package for parameter estimation and evidence integration using data from the gravitational wave interferometer observatories LIGO, Virgo, and KAGRA. Unlike traditional approaches that rely on stochastic samplers, DOT-PE performs parameter estimation and evidence integration using matrix multiplications for fast likelihood evaluation. All interfacing with gravitational wave data, waveform generation, and sampling tools is handled through the [`cogwheel`](https://github.com/jroulet/cogwheel) package.

## Installation

Clone the repository:
```bash
git clone https://github.com/JonathanMushkin/dot-PE.git
cd dot-PE
```

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate dot-pe
```

## Usage

See the notebooks in the `notebooks/` directory for examples.

## GPU version (`dot_pe_gpu`)

`dot_pe_gpu.run.run` is a drop-in for `dot_pe.mp_inference.run` on one NVIDIA GPU: same
keyword arguments, same run-directory outputs (`summary_results.json`, `samples.feather`,
`Posterior.json`, ...), plus `gpu_timing.json` with the wall time and the peak host and
device memory of each stage. The incoherent and coherent stages run on the GPU; setup,
the extrinsic-sample draw and postprocessing run on the CPU through `dot_pe` and
`cogwheel`.

### Requirements

1. An NVIDIA GPU with a driver that supports CUDA 12. The kernels are compiled at run
   time for the GPU present, so no GPU model is assumed.
2. The CUDA 12 runtime libraries, including NVRTC, from either
   1. a CUDA 12 toolkit on the machine (e.g. `module load CUDA/12.x` on a cluster;
      CuPy finds it through `CUDA_PATH`), or
   2. pip wheels: `pip install "cupy-cuda12x[ctk]"` installs them into the environment.
3. Linux. The per-stage host-memory report reads `/proc`; elsewhere it is left empty.

### Installation

In the conda environment above:
```bash
pip install -e ".[gpu]"
```
This installs `cupy-cuda12x` and `psutil`. Check from a directory outside the
repository:
```bash
python -c "import cupy, dot_pe_gpu; print(cupy.cuda.runtime.getDeviceCount())"
```

### Running

```python
from dot_pe_gpu.run import run

rundir = run(event=event_path, bank_folder=bank_dir, n_ext=1024, n_phi=50, n_t=128,
             event_dir=event_dir, mchirp_guess=20.0)
```
or `python -m dot_pe_gpu.run --help` for the command line. `run(...,
stop_after_setup=True)` runs the CPU setup stage only, which is a quick check of the
inputs on a machine without a GPU.

### Differences from `mp_inference.run`

1. Any set of harmonic modes is supported (the kernels are compiled for the bank's number
   of modes), as long as it includes m = 2.
2. `n_phi` must be below 511, and (number of modes + number of mode pairs) × `n_phi` × 8
   bytes must fit in 48 KB: `n_phi` <= 438 with the four modes `m_arr = [2, 1, 3, 4]`.
3. `bank_logw_override` is not supported. `n_workers` and `profile` are accepted and
   ignored.
4. GPU memory: by default, the waveforms selected in the incoherent stage stay on the GPU
   for the coherent stage, up to (free GPU memory - 12 GB); past that cap they are read
   from disk again. `residency_max_gb` sets the cap.

### Tests

`pytest tests/gpu` compares the GPU path with the CPU code on a small injection; on a
machine without a GPU, the GPU tests are skipped.

## Reference

- dot-PE: Sampler-free gravitational wave inference using matrix multiplication. [https://journals.aps.org/prd/abstract/10.1103/vqj2-7qpz](https://journals.aps.org/prd/abstract/10.1103/vqj2-7qpz). [https://arxiv.org/abs/2507.16022](https://arxiv.org/abs/2507.16022).

## License

This project is licensed under the GNU General Public License v3.0 – see the [LICENSE](LICENSE) file for details. 

