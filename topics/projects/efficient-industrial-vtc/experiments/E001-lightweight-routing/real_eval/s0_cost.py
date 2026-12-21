"""Use the Real-IAD single-card launcher for E003's isolated S0 forward diagnostic."""
import argparse
import fcntl
import os
from pathlib import Path

from ivt.spec import E1, RUNS, read
from real_eval import job


EXPERIMENT = "E003/score-cost"
MODULE = "real_eval.s0_cost"
TAG = "design-epoch4"
JOBS = RUNS/EXPERIMENT/"real-jobs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "measure"))
    parser.add_argument("--gpu", type=int, choices=range(8))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if args.action == "launch":
        if args.gpu is None:
            parser.error("Expected --gpu")
        with (RUNS/f"gpu-{args.gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return job.launch(args.gpu, EXPERIMENT, TAG, MODULE, ["measure"])
    import score_cost
    dest = Path(os.environ["REAL_OUTPUT"]).resolve(strict=True)
    request = read(dest.parent/"request.json")
    if not (args.gpu is None and dest.parent.parent == JOBS.resolve()
            and dest.name == "output" and not any(dest.iterdir())
            and Path(score_cost.__file__).resolve() == E1.parent/"E003-real-iad-scorer"/"score_cost.py"
            and request["run_id"] == dest.parent.name and request["experiment"] == EXPERIMENT
            and request["tag"] == TAG and request["module"] == MODULE
            and request["cmd"][-3:] == ["-m", MODULE, "measure"]
            and request["device"] == os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["IVT_GPU"]):
        raise RuntimeError("Expected a new E003 score-cost job")
    score_cost.run(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
