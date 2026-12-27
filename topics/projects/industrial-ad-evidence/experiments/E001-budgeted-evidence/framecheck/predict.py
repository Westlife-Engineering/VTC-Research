"""PT00. Query each view independently, grouping the four prompts for generation."""
import json
import sys
import time
import torch

from common import OUT, expired, save, sha
from contrast.language import Sharded
from engine import tensor_hash
from framecheck.frames import ARMS, VIEWS, frames
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.vqa import Answer
from pointqa.box_read import PROMPT, CAP
from scorecard import parents, read


@torch.inference_mode()
def main():
    group, = sys.argv[1:]
    assert group in ("01", "23")
    ids = parents()
    jobs = [r for r in panel(ids[0], "all", group) if r["status"] == "abnormal"]
    assert len(jobs) == 48
    e = Sharded(read(ids[1])["source"])
    reader = Answer(e)
    begin = time.monotonic()
    ix = torch.arange(196, device=e.device)
    blocks = ix.reshape(7, 2, 7, 2).transpose(1, 2).reshape(49, 4)
    with (OUT / "pred.jsonl").open("x") as f:
        for i, r in enumerate(jobs):
            expired()
            sample = dict(id=r["id"], image=r["sha256"], source=r["source"], views={})
            ts = []
            for name, frame in frames(rgb(r), i):
                t = e.prepare(frame, 392, taps=(16,), prompt=PROMPT)
                t["template"] = sha(t["prompt_text"].encode())
                repair = recover(e, t)
                ts.append(t)
                sample["views"][name] = dict(frame=sha(frame.tobytes()), repair=repair,
                    visual=tensor_hash(t["visual"]), text=t["text"], template=t["template"])
            v = torch.stack([t["visual"] for t in ts])
            check = (0,) if i in (0, 24) and not sample["views"]["pad"]["repair"] else ()
            for arm in ARMS:
                u, index = (v, ix) if arm == "full" else (v[:, blocks].float().mean(2).half(), blocks[:, 0])
                answers = reader.run(ts[0], ts, u, index, arm, check, cap=CAP)
                for j, key in enumerate(VIEWS):
                    sample["views"][key][arm] = dict(content=tensor_hash(u[j]), answer=answers[j])
            print(json.dumps(sample, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            print(i+1, len(jobs), reader.calls, round(time.monotonic()-begin, 2))
    save("summary.json", dict(inputs=ids, panel=ids[0], model="7B", lock=e.lock, sources=group,
        n=len(jobs), prompt=PROMPT, cap=CAP, arms=ARMS, views=VIEWS, calls=reader.calls,
        checks=reader.checks, side=392, selected=dict(full=ix.tolist(), mean=blocks[:, 0].tolist()),
        peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
