"""PR01. Hold prompt and row coordinates fixed in each compressed read."""
import json
import time

import torch

from attentionqa.mass import group_indices
from batchcode.read import WORDS
from codifference.design import ARMS, CONTEXTS, panel
from common import OUT, expired, parent_file, read_jsonl, save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.vqa import Answer
from pairingqa.run_pair import check, compress, decode
from scorecard import parents, read
from specqa.design import QUESTIONS
from specqa.read import templates

BATCH = (("F",), ("M", "C", "I"), ("A", "X", "P"))


def select(a, b):
    """Output is indexed by arm and image in reference, test order."""
    assert a.shape == b.shape and len(a) == 196
    g = group_indices(a.device)
    slot = g[:, 0]
    x = torch.stack((a, b))
    blocks = x[:, g].float()
    mu = blocks.mean(2, keepdim=True)
    saliency = (blocks - mu).square().sum(-1)
    score = (blocks[0] - blocks[1]).square().sum(-1)
    assert torch.isfinite(score).all() and torch.isfinite(saliency).all()
    p = score.argmax(-1)
    shared = lambda z: z.expand(2, -1)
    picks = dict(C=shared(torch.zeros_like(p)), I=saliency.argmax(-1),
                 A=shared(saliency.sum(0).argmax(-1)), X=shared(p.roll(14)), P=shared(p))
    out = dict(F=[(u, torch.arange(196, device=u.device)) for u in x],
               M=[(u, slot) for u in mu.squeeze(2).to(x.dtype)])
    for arm, choices in picks.items():
        out[arm] = [(u[g.gather(1, j[:, None]).flatten()], slot)
                    for u, j in zip(x, choices, strict=True)]
    assert tuple(out) == ARMS
    return out, {k: v.tolist() for k, v in picks.items()}, score.tolist()


def run_pair(rd, pair, ts, groups, previous, checks):
    out, picks, score = select(*(u["visual"] for u in pair))
    all_answers = {k: [None]*len(ts) for k in ARMS}
    for subset in BATCH:
        packed = {}
        for a in subset:
            scenes = [dict(use=v) for v in out[a]]
            batch = [compress(t, scenes, "use") for t in ts]
            sig = "FF" if a == "F" else "MM"
            assert [tensor_hash(b["pos"]) for b in batch] == previous["positions"][sig]
            assert all(b["text"] == t["text"] + (392 if a == "F" else 98)
                       for b, t in zip(batch, ts, strict=True))
            packed[a] = batch
        for group in groups:
            tasks = [(a, q) for a in subset for q in group]
            decoded = decode(rd, [packed[a][q] for a, q in tasks])
            for (a, q), y in zip(tasks, decoded, strict=True):
                all_answers[a][q] = y
                if checks is not None and q in (0, 5):
                    t = dict(ts[q], pixels=torch.cat([z["pixels"] for z in pair]))
                    control = check(rd.e, rd, t, packed[a][q], y, a == "F" and q == 0)
                    assert control["err"] < .2
                    checks.append(dict(arm=a, q=q, **control))
    return dict(arms=all_answers, picks=picks, score=score,
                hashes={a: [tensor_hash(x) for x, _ in v] for a, v in out.items()})


@torch.inference_mode()
def main():
    ids = parents()
    design, asset, prior = ids[:3]
    h = read(prior)
    assert h["model"] == "7B" and h["inputs"][:2] == [read(design)["inputs"][0], asset]
    original = {r["image"]: r["visual"] for r in read_jsonl(parent_file(h["inputs"][2], "runs.jsonl"))
                if r["size"] == 24}
    e = Sharded(read(asset)["source"])
    rd = Answer(e)
    rd.ids = h["tokens"]
    assert [[u] for u in rd.ids] == [e.tokenizer.encode(a, add_special_tokens=False) for a in WORDS]
    rd.letter = torch.tensor(rd.ids, device=rd.head)
    checks, n = [], 0
    start = time.monotonic()
    with (OUT / "qa.jsonl").open("x") as f:
        for d, images in panel(design):
            views = {}
            for k, im in images.items():
                v = e.prepare(im, 392)
                views[k] = dict(grid=v["grid"], pixels=v["pixels"], visual=v["visual"], im=im)
            ref = views["same", d["i"]]
            ts, groups = templates(e, [ref, views["other", 0]])
            assert groups == h["groups"]
            assert h["templates"] == [dict(prompt=t["text_hash"], ids=tensor_hash(t["ids"]), length=t["text"])
                                       for t in ts]
            for entry in d["cards"]:
                expired()
                c, j = entry["context"], entry["j"]
                query = views[c, j]
                if c == "same":
                    assert tensor_hash(query["visual"]) == original[entry["sha"]]
                result = run_pair(rd, [ref, query], ts, groups, h, checks if not n else None)
                record = dict(ref=d["ref"], product=d["product"], i=d["i"], **entry, **result)
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f, flush=True)
                n += 1
                if n % 4 == 0:
                    print(n, rd.calls, round(time.monotonic()-start, 2), flush=True)
    assert n == 72 and len(checks) == 14
    save("summary.json", dict(inputs=ids, model="7B", lock=e.lock, mapping=e.mapping, n=n, encodes=72,
         checks=checks, arms=ARMS, contexts=CONTEXTS, groups=groups, batch=BATCH, tokens=rd.ids,
         calls=rd.calls, cap=8, words=WORDS, prompts=QUESTIONS, templates=h["templates"],
         positions={k:h["positions"][k] for k in ("FF", "MM")},
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
