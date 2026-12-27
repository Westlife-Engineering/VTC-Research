"""PU00. Generate all reports before opening the labels."""
import json
import torch

from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine, tensor_hash
from latecost.service import ARMS, CAP, PLAN, PROMPT, blind, form, lock_plan, request
from multitask.panel import rgb
from prefixreuse.kvcore import fingerprint, footprint
from scorecard import parents, read
from unprompted.lock import jobs


@torch.inference_mode()
def main():
    lock_plan()
    ids = parents()
    data = jobs(ids[0])
    ref = read(ids[1])
    assert ref["inputs"][0] == ids[0] and ref["prompt"] == PROMPT and ref["cap"] == CAP
    previous = read_jsonl(parent_file(ids[1], "phrases.jsonl"))
    assert len(data) == len({r["sha256"] for r in data}) == len({r["ticket"] for r in data}) == 24
    e = Engine()
    t = form(e)
    reusable = blind(e, t)
    digest = fingerprint(reusable[0])
    path = OUT/"reports.jsonl"
    with path.open("x") as f:
        for i, (r, old) in enumerate(zip(data, previous, strict=True)):
            expired()
            assert old["ticket"] == r["ticket"] and old["image"] == r["sha256"] and old["template"] == t["template"]
            im = rgb(r)
            arms = {a:request(e, im, a, t, reusable, audit=True)[0] for a in ARMS}
            if not i:
                packet = e.inputs(im, 392, PROMPT)
                seq = e.model.generate(input_ids=packet["ids"], attention_mask=packet["mask"], pixel_values=packet["pixels"],
                    image_grid_thw=packet["grid"], max_new_tokens=CAP, repetition_penalty=1., do_sample=False, use_cache=True)
                native = seq[0, packet["ids"].size(1):].tolist()
                assert native == arms["full"]["tokens"]
                again = blind(e, form(e))
                assert request(e, im, "late", t, again)[0] == arms["late"]
                assert digest == fingerprint(again[0])
            assert digest == fingerprint(reusable[0])
            print(json.dumps(dict(ticket=r["ticket"], image=r["sha256"], arms=arms)),
                  file=f, flush=True)
            print(i, [len(x["tokens"]) for x in arms.values()], flush=True)
    save("summary.json", dict(inputs=ids, plan=PLAN, prompt=PROMPT, cap=CAP, lock=e.lock,
         template=t["template"], pos=tensor_hash(t["pos"]), digest=sha(path.read_bytes()),
         text_kv=footprint(reusable[0]), fingerprint=digest, native=True, recomputed=True,
         first=e.tokenizer.decode([reusable[2]]), peak=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
