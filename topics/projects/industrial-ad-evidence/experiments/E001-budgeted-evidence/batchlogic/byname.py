"""PB01. Append the roster after the three original image blocks; keep both questions equally long."""
import sys
import torch
from batchlogic.names import MAPS, MODES, question, inventory
from batchlogic.design import parse
from batchlogic.swap import ARMS
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read
from slotqa.read import spatial
from temporalqa.freeze import image, restore
from temporalqa.reader import prepare, language, assemble, run_batch, check, WORDS, CAP


def post(e, rd, group, original, checks, costs):
    p = prepare(e, [image(r) for r in group["frames"]], "images", False)
    out = {a: {} for a in ARMS}
    templates = {}
    for s in MAPS:
        for m in MODES:
            for j in range(3):
                t = language(e, p, question(s, m, j), not checks and s == MAPS[0])
                length = t["ids"].shape[1] - 588
                assert costs.setdefault(m, length) == length
                if templates:
                    u = next(iter(templates.values()))
                    assert torch.equal(t["loc"], u["loc"]) and torch.equal(t["pos"], u["pos"])
                templates[s, m, j] = t
    for a in ARMS:
        vv, ii = zip(*(spatial(x, a) for x in p["visual"].reshape(3, 196, -1)))
        v = torch.cat(vv)
        assert tensor_hash(v) == original[a]["content"]
        ix = torch.cat([x+196*i for i, x in enumerate(ii)])
        for s in MAPS:
            out[a][s] = {m: [] for m in MODES}
            for j in range(3):
                ts = [templates[s, m, j] for m in MODES]
                pair = [assemble(e, t, p, v, ix, False) for t in ts]
                prefix = int(ts[0]["loc"][-1]) + 2 - 588 + len(ix)
                assert torch.equal(pair[0]["bare"][:, :prefix], pair[1]["bare"][:, :prefix])
                ans = run_batch(rd, pair)
                if a not in checks:
                    checks[a] = [check(e, rd, p, t, b, z, a == "full") for t, b, z in zip(ts, pair, ans, strict=True)]
                for m, z in zip(MODES, ans, strict=True):
                    out[a][s][m].append(z)
    return out


@torch.inference_mode()
def main():
    ids = parents()
    phase, = sys.argv[1:]
    cfg = read(ids[0])
    assert cfg["prompts"] == inventory() and phase in ("Y", "WR")
    frozen = cfg["inputs"][0]
    previous = read(ids[2])
    assert previous["phase"] == phase and previous["inputs"][0] == frozen
    jobs = [r for r in restore(frozen, "queries") if r["color"] in phase]
    original = restore(ids[2], "outputs")
    e, rd = setup("7B", ids, WORDS)
    checks, costs, rows = {}, {}, []
    for x, z in zip(jobs, original, strict=True):
        expired()
        assert x["key"] == z["key"]
        rows.append(dict(key=x["key"], answers=post(e, rd, x, z["arms"], checks, costs)))
        print(len(rows), rd.calls, flush=True)
    save("summary.json", dict(inputs=ids, phase=phase, n=len(rows), cap=CAP, layout="post", costs=costs,
         outputs=dump("outputs", rows), checks=checks, calls=rd.calls,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
