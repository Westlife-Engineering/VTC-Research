"""PU02. Change a single emitted token. Reuse the original generation when it already matches."""
import json
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import DynamicCache

from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine
from latecost.service import ARMS, CAP, EOS, PLAN, blind, form, lock_plan, token
from multitask.panel import rgb
from prefixreuse.kvcore import complete, fingerprint, prefill
from reportbank.bank import replace
from scaleclock.service import compress
from scorecard import parents, read
from unprompted.lock import jobs


OPEN = dict(array=58, fence=73594)


def replay(e, t, cache, first):
    # Override only the first argmax. The emitted token goes through the unmodified LM next.
    rd = SimpleNamespace(e=e, letter=[first], stops=EOS)
    z = torch.zeros(1, e.model.lm_head.out_features, device=e.device)
    z[0, first] = 1
    mask = t["mask"].new_ones((1, cache.get_seq_length()))
    kv = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    ans = complete(rd, (z, kv, mask, t["pos"][:, :, -1:]), cap=CAP)
    return {k:ans[k] for k in ("tokens","raw","stop")}


@torch.inference_mode()
def main():
    lock_plan()
    ids = parents()
    q = read(ids[0])
    assert read(ids[1])["inputs"][0] == ids[0] and q["plan"] == PLAN
    items = read_jsonl(parent_file(ids[0], "reports.jsonl"))
    e = Engine()
    t = form(e)
    text, _, initial = blind(e, t)
    assert q["lock"] == e.lock and q["fingerprint"] == fingerprint(text)
    assert [e.tokenizer.decode([v]) for v in OPEN.values()] == ["[", "`"*3]
    path = OUT/"opening.jsonl"
    with path.open("x") as f:
        for i, (row, old) in enumerate(zip(jobs(q["inputs"][0]), items, strict=True)):
            expired()
            assert row["ticket"] == old["ticket"] and row["sha256"] == old["image"]
            im = rgb(row).resize((392,392), Image.Resampling.BICUBIC)
            batch = e.processor.image_processor(images=[im], return_tensors="pt")
            v = e.vi(batch["pixel_values"].to(e.device, torch.float16),
                     grid_thw=batch["image_grid_thw"].to(e.device))
            assert torch.isfinite(v).all()
            arms = {}
            for a, k in ARMS.items():
                x, ix = compress(v,392,k)
                if a == "late":
                    first = initial
                    cache = replace(DynamicCache.from_legacy_cache(text), prefill(e,t,x,ix), 15,0,k,False)
                else:
                    feed = e.assemble(t,x,ix)
                    feed["use_cache"] = True
                    out = e.lm(**feed)
                    cache = out.past_key_values
                    _, first = token(e,out)
                ref = old["arms"][a]
                assert first == ref["tokens"][0] and first in OPEN.values()
                if not i:
                    assert ref == replay(e,t,cache,first)
                for label, forced in OPEN.items():
                    arms[a+"_"+label] = ref if forced == first else replay(e,t,cache,forced)
            print(json.dumps(dict(ticket=row["ticket"], image=row["sha256"], arms=arms)), file=f, flush=True)
            print(i, flush=True)
    save("summary.json", dict(plan=PLAN, inputs=ids, forced=OPEN, digest=sha(path.read_bytes()),
                              lock=e.lock, peak=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
