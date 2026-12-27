"""PU01. Interleave B1 requests. No profiler in this process."""
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import torch
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine, tensor_hash
from latecost.service import ARRAY, PLAN, lock_array, blind, form, lock_plan, request, stages
from multitask.panel import rgb
from prefixreuse.kvcore import fingerprint
from scaleclock.service import peak, oom
from scorecard import parents, read
from timing import observe
from unprompted.lock import jobs


def setup(ids):
    lock_plan()
    amendment = (Path(os.environ["IED_EXP"])/"results/latecost/CHECK.md").read_bytes()
    assert sha(amendment) == "43b2727025164fab57d56bc7aee8a64f18a628661026f4b461917de6bf635314"
    (OUT/"check.md").write_bytes(amendment)
    q, g = map(read, ids[:2])
    assert q["plan"] == g["plan"] == PLAN
    if "array" in q:
        lock_array()
        assert q["array"] == ARRAY and q["inputs"][3] == ids[1] and q["matched"] == 72
    else:
        assert g["inputs"][0] == ids[0]
    frozen = read(ids[0], "source.json")
    here = json.loads((OUT/"source.json").read_bytes())
    for key in ("engine.py","scaleclock/service.py","batchcode/recheck.py","prefixreuse/kvcore.py",
                "reportbank/bank.py","multitask/panel.py","phrasebox/generate.py"):
        assert frozen[key] == here[key]
    raw = Path(__file__).with_name("service.py").read_text()
    raw = raw.replace(", checkpoints=None):", "):").replace(
        "        if j == 15 and checkpoints is not None:\n            checkpoints.append(perf_counter_ns())\n","")
    # New quality runs already include the optional checkpoint in their snapshot.
    assert frozen["latecost/service.py"] in (here["latecost/service.py"], sha(raw.encode()))
    rows = read_jsonl(parent_file(ids[0], "reports.jsonl"))
    images = []
    for r, item in zip(jobs(q["inputs"][0]), rows, strict=True):
        assert r["sha256"] == item["image"] and r["ticket"] == item["ticket"]
        images.append(rgb(r))
    assert len(images) == 24
    e = Engine()
    assert e.lock == q["lock"] and "2080 Ti" in torch.cuda.get_device_name()
    return e, q, images, rows


def prepare(e, q):
    costs = []
    for i in range(21):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        t = form(e, "array" in q)
        torch.cuda.synchronize()
        mid = perf_counter_ns()
        reusable = blind(e, t)
        torch.cuda.synchronize()
        end = perf_counter_ns()
        costs.append(dict(trial=i, form_ns=mid-start, blind_ns=end-mid))
        if i != 20:
            del t, reusable
    assert q["template"] == t["template"] and q["pos"] == tensor_hash(t["pos"])
    assert q["fingerprint"] == fingerprint(reusable[0])
    return t, reusable, costs


@torch.inference_mode()
def main():
    ids = parents()
    e, q, images, rows = setup(ids)
    (OUT/"topology.txt").write_text(subprocess.check_output(["nvidia-smi","topo","-m"], text=True))
    with observe() as obs, (OUT/"latency.jsonl").open("x") as f:
        t, reusable, costs = prepare(e, q)
        for j, (phase, i, arm) in enumerate(stages()):
            expired()
            ref = rows[i]["arms"][arm]
            checkpoints = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                start = perf_counter_ns()
                ans, joined = request(e, images[i], arm, t, reusable, checkpoints=checkpoints)
                torch.cuda.synchronize()
                stop = perf_counter_ns()
            except torch.cuda.OutOfMemoryError:
                oom(i, arm, phase)
                raise
            row = dict(j=j, phase=phase, i=i, arm=arm, ticket=rows[i]["ticket"], output=ans,
                       join_ns=joined-start, ns=stop-start, ok=ans == ref, **peak(),
                       sixteen_ns=checkpoints[0]-start if checkpoints else None)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            assert ans == ref and len(checkpoints) == int(len(ans["tokens"]) >= 16)
            if j % 12 == 11:
                print(j+1, phase, len(obs), flush=True)
        assert fingerprint(reusable[0]) == q["fingerprint"]
    save("summary.json", dict(inputs=ids, plan=PLAN, costs=costs, n=j+1, obs=len(obs),
                              uuid=os.environ["CUDA_VISIBLE_DEVICES"], lock=e.lock))


if __name__ == "__main__":
    main()
