"""dot-PE on one GPU: a drop-in for ``dot_pe.mp_inference.run``.

Modules:

1. ``run``: the end-to-end runner (``run.run``, and ``python -m dot_pe_gpu.run``);
2. ``stages``: the incoherent selection (stage 2) and the waveform residency;
3. ``incoherent``: the single-detector likelihood on the device;
4. ``coherent_stage``: the coherent stage of one bank (stage 5);
5. ``coherent``: the coherent likelihood of one intrinsic block on the device;
6. ``lookup_table``: the distance-marginalization lookup table on the device;
7. ``bank``: streaming reads of the waveform files;
8. ``memory``: peak and mean memory per stage.

Needs CuPy and a CUDA device (``pip install -e .[gpu]``); ``bank``, ``incoherent`` and
``stages`` import without them.
"""

__all__ = ["coherent", "lookup_table"]
