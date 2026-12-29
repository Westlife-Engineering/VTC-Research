"""Background GPU occupancy sampler. Runs until <run>/logs/gpu-sample.stop exists."""
from __future__ import annotations

import json
import os
import time

from .config import run_dir
from .runlog import gpu_sample


def main(interval: float = 10.0) -> None:
    run = run_dir()
    run.joinpath("logs").mkdir(exist_ok=True)
    stop = run / "logs" / "gpu-sample.stop"
    target = run / "logs" / "gpu-samples.jsonl"
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"
    with target.open("a") as stream:
        while not stop.exists():
            start = time.time()
            try:
                row = gpu_sample()
            except Exception as error:  # nvidia-smi can fail transiently; keep sampling
                row = {"t": start, "error": repr(error)[:200]}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            time.sleep(max(1.0, interval - (time.time() - start)))
    stop.unlink(missing_ok=True)


if __name__ == "__main__":
    main(float(os.environ.get("E002_SAMPLE_SECONDS", "10")))
