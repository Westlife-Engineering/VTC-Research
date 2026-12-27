"""OY04. Keep the original tower values fixed while exchanging two image blocks."""
from collections import defaultdict
import torch

from batchlogic.design import parse, prompts
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read, table
from slotqa.read import spatial
from temporalqa.freeze import image, restore
from temporalqa.reader import prepare, language, assemble, run_batch, WORDS

ORDERS = ("123", "213", "132")
ARMS = ("full", "mean")


def work(e, rd, group, orig):
    p = prepare(e, [image(r) for r in group["frames"]], "images", False)
    ts = [language(e, p, prompts()[i], False) for i in "123"]
    outputs = {}
    for a in ARMS:
        expired()
        parts = [spatial(v, a) for v in p["visual"].reshape(3, 196, -1)]
        assert all(torch.equal(ix, parts[0][1]) for v, ix in parts)
        ix = torch.cat([part[1] + i*196 for i, part in enumerate(parts)])
        outputs[a] = {}
        for order in ORDERS:
            v = torch.cat([parts[int(i)-1][0] for i in order])
            if order == "123":
                assert tensor_hash(v) == orig[a]["content"]
            xx = [assemble(e, t, p, v, ix, False) for t in ts]
            answers = run_batch(rd, xx[:2]) + run_batch(rd, xx[2:])
            if order == "123":
                assert all(x == orig[a]["answers"][i] for i, x in zip("123", answers, strict=True))
            outputs[a][order] = answers
    return dict(key=group["key"], outputs=outputs)


def evaluate(rows, targets):
    stats = defaultdict(list)
    for row, t in zip(rows, targets, strict=True):
        assert row["key"] == t["key"]
        for a, answers in row["outputs"].items():
            old = [parse(z, digit=True) for z in answers["123"]]
            for swap in ORDERS[1:]:
                new = [parse(z, digit=True) for z in answers[swap]]
                for i, k in enumerate(swap):
                    j = int(k)-1
                    role = "stay" if i == j else ("enter" if i == 1 else "leave")
                    stats[a, swap, role, t["record"][j]].append((old[j], new[i]))
    table("swaps.csv", [dict(arm=a, order=s, move=r, stickers=n, events=len(vs),
        valid=sum(None not in pair for pair in vs), before=sum(x == n for x, y in vs),
        after=sum(y == n for x, y in vs), gain=sum(x != n == y for x, y in vs),
        loss=sum(x == n != y for x, y in vs), change=sum(x != y for x, y in vs),
        two_after=sum(y == "2" for x, y in vs)) for (a, s, r, n), vs in sorted(stats.items())])


@torch.inference_mode()
def main():
    ids = parents()
    freeze, weights, yellow, rest, score = ids
    assert read(score)["inputs"][-2:] == [yellow, rest]
    original = {r["key"]: r["arms"] for u in [yellow, rest] for r in restore(u, "outputs")}
    q = restore(freeze, "queries")
    assert len(q) == len(original) == 24 and read(freeze)["prompts"] == prompts()
    e, rd = setup("7B", ids, WORDS)
    rows = []
    for x in q:
        rows.append(work(e, rd, x, original[x["key"]]))
        print(len(rows), rd.calls, flush=True)
    evaluate(rows, restore(freeze, "targets"))
    save("summary.json", dict(inputs=ids, n=len(rows), replay=len(q)*6, calls=rd.calls, outputs=dump("outputs", rows),
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
