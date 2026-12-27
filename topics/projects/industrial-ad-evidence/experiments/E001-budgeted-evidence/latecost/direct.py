"""PU03. The form supplies the first answer token, skipping the initial output head."""
import json
import torch
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine, tensor_hash
from latecost.service import ARMS, ARRAY, PLAN, blind, form, lock_array, lock_plan, request
from multitask.panel import rgb
from prefixreuse.kvcore import fingerprint
from scorecard import parents, read
from unprompted.lock import jobs


@torch.inference_mode()
def main():
    lock_plan()
    lock_array()
    ids = parents()
    q, variant, grade = map(read, ids[1:4])
    assert q["inputs"][0] == ids[0] and variant["inputs"][0] == grade["inputs"][0] == ids[1]
    assert grade["inputs"][3] == ids[2] and q["plan"] == grade["plan"] == PLAN
    source = parent_file(ids[2],"opening.jsonl")
    assert sha(source.read_bytes()) == variant["digest"]
    refs = read_jsonl(source)
    assert len(refs) == 24
    e = Engine()
    t = form(e, True)
    reuse = blind(e, t)
    assert e.lock == q["lock"] and q["pos"] == tensor_hash(t["pos"]) and q["template"] == t["template"]
    assert q["fingerprint"] == fingerprint(reuse[0]) and reuse[2] == 58
    path = OUT/"reports.jsonl"
    with path.open("x") as file:
        for i, (r, ref) in enumerate(zip(jobs(ids[0]), refs, strict=True)):
            expired()
            assert r["ticket"] == ref["ticket"] and r["sha256"] == ref["image"]
            im = rgb(r)
            arms = {a:request(e, im, a, t, reuse, audit=True)[0] for a in ARMS}
            print(json.dumps(dict(ticket=r["ticket"], image=r["sha256"], arms=arms)),
                  file=file, flush=True)
            for a, item in arms.items():
                assert item["tokens"][0] == 58 and item == ref["arms"][a+"_array"]
            print(i+1, flush=True)
    assert q["fingerprint"] == fingerprint(reuse[0])
    save("summary.json", dict(inputs=ids, plan=PLAN, array=ARRAY, lock=e.lock, pos=q["pos"],
        template=t["template"], fingerprint=q["fingerprint"], digest=sha(path.read_bytes()),
        matched=72, peak=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
