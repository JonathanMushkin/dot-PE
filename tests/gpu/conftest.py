"""Tests of dot_pe_gpu. Tests marked `gpu` need CuPy and a CUDA device; they are skipped
otherwise, so `pytest tests/` passes on CPU nodes. The unmarked tests run on the CPU.
"""

import pytest


def _have_gpu():
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs CuPy and a CUDA device")


def pytest_collection_modifyitems(config, items):
    if _have_gpu():
        return
    skip = pytest.mark.skip(reason="no CuPy or no CUDA device")
    for item in items:
        if (
            item.get_closest_marker("gpu") is not None
        ):  # not `in item.keywords`: that also matches the folder name
            item.add_marker(skip)
