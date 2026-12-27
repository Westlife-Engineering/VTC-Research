"""OY02. One fixed three-image prefix per batch across all nine questions."""
from collections import defaultdict
import sys
import torch

from batchlogic.design import prompts
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read
from slotqa.read import spatial, METHODS
from temporalqa.freeze import image, restore, COLORS
from temporalqa.reader import prepare, language, assemble, run_batch, check, WORDS, CAP


def observe(e, rd, group, audit, digests):
    frames = [image(r) for r in group["frames"]]
    verify = not audit
    p = prepare(e, frames, "images", verify)
    ts = {k: language(e, p, v, verify) for k, v in prompts().items()}
    first = next(iter(ts.values()))
    prefix = int(first["loc"][-1]) + 2
    for t in ts.values():
        assert torch.equal(t["ids"][:, :prefix], first["ids"][:, :prefix])
        assert torch.equal(t["pos"][:, :, :prefix], first["pos"][:, :, :prefix])
    lengths = {k: t["ids"].shape[1]-588 for k, t in ts.items()}
    result = {}
    for arm in METHODS:
        expired()
        rows, indices = [], []
        for i, frame in enumerate(p["visual"].reshape(3, 196, -1)):
            v, ix = spatial(frame, arm)
            assert len(ix) == (196 if arm == "full" else 49)
            ticket = group["frames"][i]["ticket"]
            ds = digests.setdefault(ticket, {})
            assert ds.setdefault(arm, tensor_hash(v)) == tensor_hash(v)
            rows.append(v)
            indices.append(ix + i*196)
        v, ix = torch.cat(rows), torch.cat(indices)
        packed = {k: assemble(e, t, p, v, ix, False) for k, t in ts.items()}
        by_length = defaultdict(list)
        for k, b in packed.items():
            assert b["text"] == lengths[k]+len(ix)
            by_length[b["text"]].append(k)
        answers = {}
        for keys in by_length.values():
            for i in range(0, len(keys), 2):
                pair = keys[i:i+2]
                ans = run_batch(rd, [packed[k] for k in pair])
                answers.update(zip(pair, ans, strict=True))
                if verify and i == 0:
                    k = pair[0]
                    audit.setdefault(arm, {})[k] = check(e, rd, p, ts[k], packed[k], ans[0], arm == "full")
        result[arm] = dict(answers=answers, visual=len(ix), content=tensor_hash(v))
    return dict(key=group["key"], text=lengths, arms=result)


@torch.inference_mode()
def main():
    ids = parents()
    phase, = sys.argv[1:]
    assert phase in ("Y", "WR") and read(ids[0])["prompts"] == prompts()
    jobs = [g for g in restore(ids[0], "queries") if g["color"] in phase]
    assert len(jobs) == 8*len(phase) and set(phase) <= set(COLORS)
    e, rd = setup("7B", ids, WORDS)
    audit, digests, rows = {}, {}, []
    for group in jobs:
        rows.append(observe(e, rd, group, audit, digests))
        print(len(rows), len(jobs), rd.calls, flush=True)
    assert len(digests) == 6*len(phase)
    save("summary.json", dict(inputs=ids, phase=phase, n=len(jobs), methods=METHODS, digests=digests,
         checks=audit, calls=rd.calls, cap=CAP, outputs=dump("outputs", rows),
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
