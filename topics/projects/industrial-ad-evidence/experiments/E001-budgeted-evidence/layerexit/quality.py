"""PC03a. Verify generated sequences, layer traces, and the fixed pilot before timing."""
import json
from pathlib import Path
import runpy

import torch
from common import OUT, expired, parent_file, read_jsonl, save
from engine import Engine, tensor_hash
from layerexit.service import PLAN, ARMS, generate, lock_plan
from multitask.panel import panel, rgb
from multitask.vqa import template
from scaleclock.service import encode, oom
from scorecard import parents, read


def verify(e, image, questions, anchor, arm):
    config, depth = ARMS[arm]
    p, x, g, ts, im = encode(e, image, config, [q["prompt"] for q in questions])
    ref = anchor["arms"][arm.removesuffix("27")]
    assert tensor_hash(p["visual"]) == anchor["visual"] and p["repair"] is None
    assert tensor_hash(x) == ref["content"] and g.tolist() == ref["selected"]
    assert [template(e, p, im, q["prompt"])["template"] for q in questions] == anchor["template"]
    audit = {}
    result = generate(e, x, g, ts, depth, audit)
    assert result["text"] == anchor["text"]
    assert len(audit["trace"]) == result["calls"]*36
    if depth == 36:
        for i, a in enumerate(ref["answers"]):
            assert all(result[t][i] == a[t] for t in ("raw", "tokens"))
            assert audit["scores"][i] == a["scores"]
        oracle = None
    else:
        check = {}
        oracle = generate(e, x, g, ts, depth, check, True)
        oracle["scores"] = check["scores"]
        err = (torch.tensor(audit["scores"])-torch.tensor(check["scores"])).abs().max().item()
        assert err < .5, err
    return dict(output=result, oracle=oracle, **audit)


@torch.inference_mode()
def main():
    lock_plan()
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_layerexit.py"))
    names = [n for n in tests if n.startswith("test_")]
    for n in names:
        tests[n]()
    ids = parents()
    jobs = panel(ids[0], "pilot")
    h = read(ids[1])
    assert h["model"] == "3B" and h["part"] == "pilot" and h["panel"] == ids[0]
    assert h["tokens"] == list(range(32, 37)) and h["cap"] == 8
    assert len(jobs) == 24 and len({q["id"] for r in jobs for q in r["questions"]}) == 119
    old = read_jsonl(parent_file(ids[1], "answers.jsonl"))
    e = Engine()
    assert e.lock == h["lock"]
    with (OUT/"answers.jsonl").open("x") as f:
        for i, (r, d) in enumerate(zip(jobs, old, strict=True)):
            assert r["id"] == d["id"] and r["sha256"] == d["image"]
            qs = r["questions"]
            assert d["questions"] == [q["id"] for q in qs]
            image = rgb(r)
            for arm in ARMS:
                expired()
                try:
                    v = verify(e, image, qs, d, arm)
                except torch.cuda.OutOfMemoryError:
                    oom(i, arm, "all")
                    raise
                record = dict(i=i, id=r["id"], qid=d["questions"], arm=arm, **v)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
            print(i+1, flush=True)
    save("summary.json", dict(inputs=ids, plan=PLAN, tests=names, lock=e.lock,
                              tokens=h["tokens"], arms=list(ARMS), images=len(jobs)))


if __name__ == "__main__":
    main()
