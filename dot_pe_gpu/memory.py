"""Peak and typical memory use per stage of a run, written to ``gpu_timing.json``
("memory").

All values are in GB (1e9 bytes). Per stage:

1. ``host_peak_gb``: peak resident memory of the main process (Linux VmHWM, reset at
   the stage start through /proc/self/clear_refs). Exact.
2. ``host_tree_peak_gb``, ``host_tree_mean_gb``: resident memory of the main process
   plus all its child processes (stage 4 with ``n_ext_workers > 1``), sampled every
   ``interval`` seconds. Pages shared between a forked child and its parent count
   twice, so this is an upper bound.
3. ``device_used_peak_gb``: peak of the device memory held by live CuPy arrays (a CuPy
   memory hook on the main thread, where all device allocations of dot_pe_gpu
   happen). Exact.
4. ``device_pool_peak_gb``: peak of the device memory reserved by the CuPy memory pool
   (live arrays plus cached free blocks), sampled.
5. ``device_total_peak_gb``, ``device_total_mean_gb``: device memory in use on the
   whole GPU (cudaMemGetInfo), sampled. It adds the CUDA context and cuBLAS workspaces
   (a few hundred MB), and, on a shared GPU, other users' processes.

"Mean" is the average over the samples of the stage, i.e. a time average. The
run-level entry ``"run"`` covers the whole run. Without CuPy (CPU dry runs) the device
fields are None.
"""

from __future__ import annotations

import threading

GB = 1e9


# ── host and device probes ────────────────────────────────────────────────


def _read_vmhwm():
    """Peak resident memory of this process [bytes] since the last reset; None if
    unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _reset_vmhwm():
    """Reset VmHWM to the current resident memory; False if not permitted."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _cupy():
    """The cupy module if a CUDA device is usable, else None."""
    try:
        import cupy as cp

        cp.cuda.runtime.getDeviceCount()
        return cp
    except Exception:
        return None


def _used_bytes_hook():
    """A CuPy memory hook counting the bytes held by live arrays on this thread, and
    their peak since ``reset_peak``."""
    from cupy.cuda import memory_hook

    class Hook(memory_hook.MemoryHook):
        name = "DotPEMemoryMonitor"

        def __init__(self):
            self.used = 0
            self.peak = 0

        def malloc_postprocess(self, **kw):
            self.used += kw["mem_size"]
            if self.used > self.peak:
                self.peak = self.used

        def free_postprocess(self, **kw):
            self.used -= kw["mem_size"]

        def reset_peak(self):
            self.peak = self.used

    return Hook()


# ── monitor ───────────────────────────────────────────────────────────────


class MemoryMonitor:
    """
    Peak and mean memory per stage of a run.

    Usage: ``mon = MemoryMonitor().start()``; around each stage ``mon.begin(name)`` ...
    ``mon.end(name)``; then ``mon.stop()``; ``mon.summary()`` is a JSON-ready dict.
    Start it before the first device allocation of the run.

    Parameters
    ----------
    interval
        Sampling interval [s] of the sampled fields.
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._cp = _cupy()
        self._samples = []  # (host_tree, pool_reserved, device_total_used) bytes
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._hook = None
        self._first = {}  # stage name -> index of its first sample
        # max VmHWM over the run (VmHWM is reset at each stage start)
        self._host_peak_run = 0
        self._device_peak_run = 0
        self._reset_ok = False
        self.stages = {}
        try:
            import psutil

            self._proc = psutil.Process()
        except ImportError:
            self._proc = None

    # ── sampling ──────────────────────────────────────────────────────────
    def _host_tree(self):
        if self._proc is None:
            return None
        try:
            rss = self._proc.memory_info().rss
            for c in self._proc.children(recursive=True):
                try:
                    rss += c.memory_info().rss
                except Exception:
                    pass
            return rss
        except Exception:
            return None

    def _device(self):
        cp = self._cp
        if cp is None:
            return None, None
        try:
            free, total = cp.cuda.runtime.memGetInfo()
            return cp.get_default_memory_pool().total_bytes(), total - free
        except Exception:
            return None, None

    def _sample(self):
        s = (self._host_tree(), *self._device())
        with self._lock:
            self._samples.append(s)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    # ── run and stages ────────────────────────────────────────────────────
    def start(self) -> MemoryMonitor:
        """Install the device memory hook and start the sampler thread; returns
        self."""
        if self._cp is not None:
            self._hook = _used_bytes_hook()
            self._hook.__enter__()
        self._sample()
        self._first["run"] = 0
        self._thread = threading.Thread(
            target=self._loop, name="memory-monitor", daemon=True
        )
        self._thread.start()
        return self

    def _note_host_peak(self):
        cur = _read_vmhwm()
        if cur is not None:
            self._host_peak_run = max(self._host_peak_run, cur)
        return cur

    def stop(self) -> None:
        """Stop the sampler and record the run-level entry ``"run"``."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._sample()
        self._note_host_peak()
        if self._hook is not None:
            self._device_peak_run = max(self._device_peak_run, self._hook.peak)
            self._hook.__exit__(None, None, None)
            self._hook = None
        self.stages["run"] = self._stats(
            self._first.pop("run"),
            self._host_peak_run or None,
            self._device_peak_run if self._cp is not None else None,
        )

    def begin(self, name: str) -> None:
        """
        Mark the start of a stage: reset the host and device peaks.

        Parameters
        ----------
        name
            Stage name, the key of its entry in ``stages``.
        """
        self._sample()
        self._note_host_peak()
        self._reset_ok = _reset_vmhwm()
        if self._hook is not None:
            self._device_peak_run = max(self._device_peak_run, self._hook.peak)
            self._hook.reset_peak()
        with self._lock:
            self._first[name] = len(self._samples) - 1

    def end(self, name: str) -> None:
        """
        Mark the end of a stage and record its entry in ``stages``.

        Parameters
        ----------
        name
            Stage name, as passed to ``begin``.
        """
        self._sample()
        cur = self._note_host_peak()
        dev = None
        if self._hook is not None:
            dev = self._hook.peak
            self._device_peak_run = max(self._device_peak_run, dev)
        self.stages[name] = self._stats(
            self._first.pop(name), cur if self._reset_ok else None, dev
        )

    def _stats(self, i0, host_peak, device_used_peak):
        """Entry of one stage from its samples (from index i0) and its exact peaks."""
        with self._lock:
            rows = self._samples[i0:]

        def col(j, fn):
            v = [r[j] for r in rows if r[j] is not None]
            return round(fn(v) / GB, 3) if v else None

        mean = lambda v: sum(v) / len(v)  # noqa: E731
        return {
            "host_peak_gb": None if host_peak is None else round(host_peak / GB, 3),
            "host_tree_peak_gb": col(0, max),
            "host_tree_mean_gb": col(0, mean),
            "device_used_peak_gb": None
            if device_used_peak is None
            else round(device_used_peak / GB, 3),
            "device_pool_peak_gb": col(1, max),
            "device_total_peak_gb": col(2, max),
            "device_total_mean_gb": col(2, mean),
            "n_samples": len(rows),
        }

    # ── output ────────────────────────────────────────────────────────────
    def summary(self) -> dict:
        """
        JSON-ready summary.

        Returns
        -------
        ``{"interval_seconds", "stages": {name: entry}, "device_total_gb"}``; each entry
        has the fields of the module docstring and ``n_samples``.
        """
        out = {"interval_seconds": self.interval, "stages": dict(self.stages)}
        if self._cp is not None:
            try:
                out["device_total_gb"] = round(
                    self._cp.cuda.runtime.memGetInfo()[1] / GB, 3
                )
            except Exception:
                pass
        return out

    def print_summary(self) -> None:
        """Print the peaks of each stage as a table."""
        print(
            "\nMemory per stage [GB] (host peak / host+children peak / "
            "device arrays peak / device total peak):"
        )
        fmt = lambda x: "  -  " if x is None else f"{x:5.1f}"  # noqa: E731
        for name, s in self.stages.items():
            print(
                f"  {name:<16} {fmt(s['host_peak_gb'])} {fmt(s['host_tree_peak_gb'])} "
                f"{fmt(s['device_used_peak_gb'])} {fmt(s['device_total_peak_gb'])}"
            )
