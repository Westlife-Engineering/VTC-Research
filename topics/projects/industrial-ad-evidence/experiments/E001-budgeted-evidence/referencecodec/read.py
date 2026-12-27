"""PA01. Read every decoded grid at the original positions with the MF reader."""
import json

import torch
from PIL import Image

from common import OUT, expired, parent_file, read_jsonl, save, sha
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.vqa import Answer, template
from rankwidth.codec import distortion
from referencecodec.bank import product, registry
from referencecodec.codec import ARMS, REST, pooled, solo19, library, pack, shared, unpack
from scorecard import parents, read


def prepare(e, r, ref):
    im = rgb(r, ref).resize((392, 392), Image.Resampling.BICUBIC)
    p = e.prepare(im, 392, taps=(16,))
    repair = recover(e, p)
    return im, p, repair


@torch.inference_mode()
def main():
    ids = parents()
    pid, bank, anchor = ids[:3]
    h = read(anchor)
    assert h["panel"] == pid and h["side"] == 392 and h["cap"] == 8
    jobs = panel(pid, h["part"], h["sources"])
    norms, wrong = registry(pid)
    info = read(bank)
    assert info["wrong"] == wrong and {k:r["reference_sha256"] for k,r in norms.items()} == info["refs"]
    old = read_jsonl(parent_file(anchor, "answers.jsonl"))
    e = Engine() if h["model"] == "3B" else Sharded(read(ids[3])["source"])
    reader = Answer(e)
    assert (e.lock, e.width, reader.ids) == (h["lock"], h["width"], h["tokens"])
    cache, catalog = {}, {}
    active = REST if h["part"] == "rest" else ARMS
    if active == REST:
        def images():
            for key, ref in norms.items():
                expired()
                _, normal, repair = prepare(e, ref, True)
                x = normal["visual"].cpu().numpy()
                cache[key] = library(x)
                catalog[key] = dict(repair=repair, visual=tensor_hash(normal["visual"]),
                                    library=[sha(t.tobytes()) for t in cache[key]])
                yield x
        universal = pooled(images())
        catalog["global_basis"] = sha(universal[0].tobytes())
    ix = torch.arange(196, device=e.device)
    with (OUT / "answers.jsonl").open("x") as f:
        for i, (r, prev) in enumerate(zip(jobs, old, strict=True)):
            expired()
            assert r["id"] == prev["id"] and r["sha256"] == prev["image"]
            assert [q["id"] for q in r["questions"]] == prev["questions"]
            k = product(r)
            for key in (k, wrong[k]):
                if key not in cache:
                    _, normal, repair = prepare(e, norms[key], True)
                    cache[key] = library(normal["visual"].cpu().numpy())
                    catalog[key] = dict(repair=repair, visual=tensor_hash(normal["visual"]),
                                        library=[sha(t.tobytes()) for t in cache[key]])
            im, p, repair = prepare(e, r, False)
            ts = [template(e, p, im, q["prompt"], i == 0) for q in r["questions"]]
            assert [t["template"] for t in ts] == prev["template"]
            x = p["visual"].cpu().numpy()
            arms = {}
            for arm in active:
                if arm == "full":
                    z, raw, n, ref = x, x.tobytes(), x.nbytes, ()
                elif arm == "solo19":
                    raw, z = solo19(x)
                    n, ref = len(raw), ()
                else:
                    ref = universal if arm == "global_basis" else shared(arm, cache[k], cache[wrong[k]])
                    raw, n = pack(x, ref)
                    z = unpack(raw, ref, e.width)
                rows = torch.from_numpy(z).to(e.device)
                digest = tensor_hash(rows)
                reuse = arm == "full" and i > 0
                if arm == "full":
                    assert digest == prev["arms"]["full"]["content"]
                if reuse:
                    answers = prev["arms"][arm]["answers"]
                else:
                    answers = reader.run(p, ts, rows, ix, arm, (0,) if not i else ())
                    if arm == "full":
                        assert answers == prev["arms"][arm]["answers"]
                arms[arm] = dict(content=digest, code=sha(raw), bytes=len(raw), used=n,
                    shared=sum(t.nbytes for t in ref), k=len(rows), scalars=len(raw)//2,
                    error=distortion(x,z), answers=answers, reuse=reuse)
            rec = dict(id=r["id"], product=k, image=r["sha256"], questions=prev["questions"],
                       template=prev["template"], repair=repair, arms=arms)
            print(json.dumps(rec,allow_nan=False,separators=(",",":")), file=f, flush=True)
            print(i+1,len(jobs),[round(t["error"],4) for t in arms.values()])
    assert len(set(c["pos"] for c in reader.checks)) == 1
    meta = {k:h[k] for k in ("model","width","part","sources","panel","lock","tokens","cap","side","questions")}
    save("summary.json", dict(**meta, inputs=ids, bank=bank, anchor=anchor, catalog=catalog,
            checks=reader.checks, arms=active, n=len(jobs), calls=reader.calls,
            mapping=getattr(e,"mapping",{"":0}), peak=[torch.cuda.max_memory_allocated(i)
            for i in range(torch.cuda.device_count())]))


if __name__ == "__main__":
    main()
