"""One GPU job: ``pytest tests/gpu``, then tutorial 5's inference on the GPU.

Usage: python research/tutorial05/gpu_job.py OUT_DIR
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    out = Path(sys.argv[1])
    py = sys.executable
    tests = subprocess.run(
        [py, "-m", "pytest", str(REPO / "tests" / "gpu"), "-q", "--rootdir", str(REPO)]
    )
    run = subprocess.run(
        [
            py,
            str(REPO / "research" / "tutorial05" / "run_tutorial05.py"),
            "--mode",
            "gpu",
            "--out",
            str(out),
        ]
    )
    print(f"pytest exit code {tests.returncode}; tutorial exit code {run.returncode}")
    sys.exit(tests.returncode or run.returncode)


if __name__ == "__main__":
    main()
