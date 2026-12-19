"""Backward compatibility of the downstream rebuild call (design.md): cf980d7 against
the branch, three cases x seeds 1-3. Writes OUT/backward_compat.json."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT, REPO  # noqa: E402
from bc_worker import CASES  # noqa: E402

BASE = "cf980d7"
PY = sys.executable


def run(pythonpath, *args):
    env = {**os.environ, "PYTHONPATH": str(pythonpath)}
    subprocess.run(
        [PY, "-u", str(HERE / "bc_worker.py"), *args], env=env, check=True, cwd="/tmp"
    )


def main():
    work = OUT / "backward_compat"
    base_root = work / "base_code"
    if not (base_root / "dot_pe").exists():
        base_root.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", BASE, "dot_pe"],
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(base_root)], input=archive, check=True)
    rows = []
    for case in CASES:
        for seed in (1, 2, 3):
            tag = f"{case}_seed{seed}"
            spec = work / f"{tag}_spec.json"
            run(base_root, "spec", case, str(seed), str(spec))
            run(base_root, "draw", str(spec), str(work / f"{tag}_base.feather"))
            run(REPO, "draw", str(spec), str(work / f"{tag}_branch.feather"))
            a = pd.read_feather(work / f"{tag}_base.feather")
            b = pd.read_feather(work / f"{tag}_branch.feather")
            same_columns = list(a.columns) == list(b.columns)
            params = [c for c in a.columns if c != "log_prior_weights"]
            max_diff = float(
                np.max(np.abs(a[params].to_numpy(float) - b[params].to_numpy(float)))
            )
            dlw = b["log_prior_weights"].to_numpy() - a["log_prior_weights"].to_numpy()
            row = {
                "case": case,
                "seed": seed,
                "same_columns": same_columns,
                "n_rows": [len(a), len(b)],
                "max_abs_diff_params": max_diff,
                "dlogw_spread": float(dlw.max() - dlw.min()),
                "dlogw_value": float(np.median(dlw)),
            }
            row["pass"] = bool(
                same_columns
                and max_diff == 0.0
                and row["dlogw_spread"] < 1e-10
                and abs(row["dlogw_value"]) < 1e-4
            )
            rows.append(row)
            print(row, flush=True)
    (OUT / "backward_compat.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
