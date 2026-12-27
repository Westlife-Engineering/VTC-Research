"""PC03b. Check SDPA operator dispatch separately, after all timing has stopped."""
import torch
from torch.profiler import ProfilerActivity, profile

from common import expired, save
from layerexit.service import ARMS, PLAN, request
from layerexit.wall import setup
from scorecard import parents, read


@torch.inference_mode()
def main():
    ids = parents()
    t = read(ids[5])
    assert t["inputs"] == ids[:5] and t["plan"] == PLAN
    e, jobs, images, expected = setup(ids)
    ops = []
    for b in (4, 5):
        i = next(k for k, r in enumerate(jobs) if len(r["questions"]) == b)
        prompts = [q["prompt"] for q in jobs[i]["questions"]]
        for a in ARMS:
            expired()
            with profile(activities=[ProfilerActivity.CPU]) as probe:
                result = request(e, images[i], a, prompts)
                torch.cuda.synchronize()
            assert result == expected[i, a]["output"]
            counts = {z.key:z.count for z in probe.key_averages()
                      if "scaled_dot_product" in z.key or "efficient_attention" in z.key}
            assert counts["aten::scaled_dot_product_attention"] == 32+36*result["calls"]
            ops.append(dict(i=i, batch=b, arm=a, calls=result["calls"], **counts))
            print(ops[-1], flush=True)
            del probe
    save("summary.json", dict(inputs=ids, plan=PLAN, ops=ops))


if __name__ == "__main__":
    main()
