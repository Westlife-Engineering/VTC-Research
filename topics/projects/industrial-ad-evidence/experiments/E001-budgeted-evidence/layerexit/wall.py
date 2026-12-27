"""PC03b. Serialized timing with no activation or kernel probes."""
import json
import os
import subprocess
import time

import torch

from common import OUT, expired, save
from engine import Engine
from layerexit.grade import review
from layerexit.service import PLAN, lock_plan, request, stages
from multitask.panel import panel, rgb
from scaleclock.service import oom, peak
from scorecard import parents, read
from timing import observe


def setup(ids):
    lock_plan()
    q = read(ids[3])
    grade = read(ids[4])
    assert grade["inputs"] == ids[:4] and grade["plan"] == PLAN
    here = json.loads((OUT/"source.json").read_bytes())
    frozen = read(ids[3], "source.json")
    for key in ("engine.py", "scaleclock/service.py", "scaleclock/overflow.py", "multitask/precision.py",
                "multitask/vqa.py", "multitask/panel.py", "multitask/release.py", "layerexit/service.py"):
        assert frozen[key] == here[key]
    jobs = panel(ids[0], "pilot")
    gallery = [rgb(r) for r in jobs]
    expected, _ = review(ids)
    e = Engine()
    assert e.lock == q["lock"] and "2080 Ti" in torch.cuda.get_device_name()
    return e, jobs, gallery, expected


@torch.inference_mode()
def main():
    ids = parents()
    e, jobs, images, expected = setup(ids)
    (OUT/"topology.txt").write_text(subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True))
    with observe() as obs, (OUT/"latency.jsonl").open("x") as f:
        for j, (p, i, a) in enumerate(stages()):
            expired()
            ref = expected[i, a]
            image = images[i]
            prompts = [q["prompt"] for q in jobs[i]["questions"]]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                start = time.perf_counter_ns()
                result = request(e, image, a, prompts)
                torch.cuda.synchronize()
                elapsed = time.perf_counter_ns()-start
            except torch.cuda.OutOfMemoryError:
                oom(i, a, "all")
                raise
            ok = result == ref["output"]
            row = dict(j=j, phase=p, i=i, id=ref["id"], qid=ref["qid"], arm=a, ns=elapsed,
                       output=result, ok=ok, **peak())
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            assert ok, (i, a)
            if j % 40 == 39:
                print(j+1, p, len(obs), flush=True)
    save("summary.json", dict(inputs=ids, plan=PLAN, total=j+1, observations=len(obs),
                              card=os.environ["CUDA_VISIBLE_DEVICES"], lock=e.lock))


if __name__ == "__main__":
    main()
