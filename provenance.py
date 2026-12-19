#!/usr/bin/env python
"""
Record the software and hardware that a pipeline run used.

Run inside the pg_gpu pixi env with the GPU the run will use visible
(``make provenance`` does both). Writes ``provenance.json`` at the repo
root, or the path given as the first argument, which is committed with
the regenerated figures and tables so each set of results names the
pg_gpu release, GPU, driver and CUDA versions that made it. The host's
load average is recorded too: CPU baselines such as scikit-allel and
PLINK slow down on a busy host, which changes every reported speedup.
"""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cupy as cp
import numpy as np
import pg_gpu


def git(*args, cwd):
    """Return a git command's stdout, or None outside a checkout."""
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def cuda_version(code):
    """Format a CUDA version integer such as 12040 as '12.4'."""
    return f"{code // 1000}.{(code % 1000) // 10}"


def main():
    pg_root = Path(pg_gpu.__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parent
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)

    record = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "load_average_1_5_15min": [round(x, 1) for x in os.getloadavg()],
        "cpu_count": os.cpu_count(),
        "pg_gpu": {
            "version": pg_gpu.__version__,
            "commit": git("rev-parse", "HEAD", cwd=pg_root),
            "tag": git("describe", "--tags", "--exact-match", cwd=pg_root),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no", cwd=pg_root)),
            "path": str(pg_root),
        },
        "analysis_commit": git("rev-parse", "HEAD", cwd=repo_root),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "cuda_runtime": cuda_version(cp.cuda.runtime.runtimeGetVersion()),
        "cuda_driver": cuda_version(cp.cuda.runtime.driverGetVersion()),
        "nvidia_driver": subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
             "-i", device.pci_bus_id],
            capture_output=True, text=True).stdout.strip() or None,
        "gpu": {
            "name": props["name"].decode(),
            "memory_gib": round(props["totalGlobalMem"] / 2**30, 1),
            "pci_bus_id": device.pci_bus_id,
        },
    }
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root / "provenance.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
