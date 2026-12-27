"""B01. Post-encoder search vs matched references on the two E001 dev products."""
import argparse
import hashlib
import json
import time
from io import BytesIO
from PIL import Image
import os
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from torch.nn.functional import normalize

from reference.regions import GLOBAL, descriptors, replace_center, retrieve, rows, windows
from reference.scores import summarize


def inputs(path, product, limit):
    records = [r for r in map(json.loads,path.read_text().splitlines())
               if r["role"] in {"ref","dev"}]
    refs = [r for r in records if r["product"]==product and r["role"]=="ref"]
    dev = [r for r in records if r["product"]==product and r["role"]=="dev"]
    rank = lambda r: hashlib.sha256(("B01|"+str(r["id"])).encode()).hexdigest()
    if limit:
        dev = [r for l in [0,1] for r in sorted([a for a in dev if a["label"]==l],key=rank)[:limit]]
    if len(refs)<2 or len(dev)<2 or any(r["label"] for r in refs):
        raise ValueError("missing or invalid comparison groups")
    for key in ["id","rgb_sha256","group"]:
        if len(set(r[key] for r in refs+dev)) != len(refs)+len(dev):
            raise ValueError(f"identity collision {key}")
    return sorted(refs,key=rank), sorted(dev,key=rank)


def means(z):
    *dims, n, d = z.shape
    return z.view(*dims,12,2,12,2,d).float().mean((-4,-2)).reshape(*dims,144,d)


def fields(p):
    return {"m":p["visual"], "b":p["blocks"][16].float().mean(1)}


def heatmap(z, bank, side=24):
    # Per-cell best cosine over normal patches within one grid step.
    n = side*side
    ids = torch.arange(n, device=z.device)
    xy = torch.stack([ids//side, ids%side], -1)
    far = (xy[:,None]-xy).abs().amax(-1)>1
    sim = normalize(z.float()) @ normalize(bank.float(),dim=-1).transpose(-2,-1)
    return 1 - sim.amax(0).masked_fill(far,-torch.inf).amax(-1)


def peak(d):
    return float(d.topk(2).values.mean())


def visual(q, bank, d, a, b, matches, matched):
    def residual(ref):
        return peak(1 - (normalize(q[a].float())*normalize(ref.float())).sum(-1))
    score = {"global":peak(heatmap(means(q),means(bank),12)),
             "dense":peak(d), "stop":peak(d[a]), "search":peak(d[np.r_[a,b]])}
    for name, m in matches.items():
        score[name] = residual(bank[m.rid,m.indices])
    score["consensus"] = float(np.median([residual(bank[m.rid,m.indices]) for m in matched]))
    return score


def sync_time():
    torch.cuda.synchronize()
    return clock()


def coverage(records, expected):
    # Pixel-center projection on the native raster, after all predictions were frozen.
    hits = []
    for rec, row in zip(records,expected):
        if not row["label"]:
            continue
        data = Path(row["mask_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row["mask_sha256"]
        with Image.open(BytesIO(data)) as im:
            assert im.size==(row["width"],row["height"])
            y,x = np.nonzero(np.asarray(im))
        assert len(y)==row["mask_pixels"]>0
        grid = ((2*y+1)*24//(2*row["height"]))*24+(2*x+1)*24//(2*row["width"])
        a,b = (int(np.isin(grid,rows(w)).sum()) for w in rec["windows"])
        hits.append(dict(id=row["id"], tiny=row["tiny"], first=a, second=b, total=len(y)))
    return hits


@torch.inference_mode()
def main():
    from engine import Engine
    from roles.data import load_rgb
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=["bottle_cap","usb_adaptor"])
    parser.add_argument("--limit", type=int, default=0, help="per label, zero uses full dev")
    parser.add_argument("--proposal", choices=["m","b"], default="m")
    args = parser.parse_args()
    root, out = Path(os.environ["IED_ROOT"]), Path(os.environ["IED_OUT"])
    path = root/"roles"/"manifest.jsonl"
    refs, dev = inputs(path,args.product,args.limit)
    print(args, len(refs), len(dev), flush=True)
    t0 = clock()
    engine = Engine()
    t1 = sync_time()
    images = [load_rgb(r) for r in refs]
    bank_rgb = np.stack([descriptors(np.asarray(x)) for x in images])
    support = [fields(engine.prepare(x,side=672,taps=(16,))) for x in images]
    bank = {k:torch.stack([s[k] for s in support]) for k in ("m","b")}
    t2 = sync_time()
    records = []
    prev = first = None

    def finish(payload, donor, f):
        p, q, d, a, b, matches, ranked, rec = payload
        matches["shuffle"] = donor[1]
        rec["donor"] = donor[0]
        rec["matches"] = {k:vars(m) for k,m in matches.items()}
        rec["ranked"] = [vars(m) for m in ranked]
        scores = rec["scores"]
        for layer in q:
            start = sync_time()
            vis = visual(q[layer],bank[layer],d[layer],a,b,matches,ranked)
            scores.update({layer+"_"+k:v for k,v in vis.items()})
            rec["time"]["vis_"+layer] = sync_time()-start

        z = q["m"]
        for name in ["global","stop","search",*matches]:
            start = sync_time()
            feats, pos = [means(z).to(z.dtype)], [GLOBAL]
            if name != "global":
                feats.append(z[a])
                pos.append(a)
            if name=="search":
                feats.append(z[b])
                pos.append(b)
            if name in matches:
                m = matches[name]
                feats.append(bank["m"][m.rid,m.indices])
                pos.append(a)
            result = engine.read(p, torch.cat(feats), np.concatenate(pos))
            assert result["k"] == {"global":144,"stop":168}.get(name,192)
            rec["time"]["lm_"+name] = sync_time()-start
            scores["lm_"+name] = float(result["score"])
            rec["read"][name] = result
        f.write(json.dumps(rec,allow_nan=False)+"\n")
        f.flush()
        records.append(rec)
        if len(records)%10==0 or len(records)==1:
            print(len(records), round(clock()-t2,3), flush=True)

    with (out/"predictions.jsonl").open("x") as f:
        for r in dev:
            if time.monotonic() >= float(os.environ["IED_STOP_AT"]):
                raise SystemExit(75)
            image = load_rgb(r)
            start = sync_time()
            p = engine.prepare(image,side=672,taps=(16,))
            after = sync_time()
            q = fields(p)
            d = {k:heatmap(q[k],bank[k]) for k in q}
            one,two = windows(d[args.proposal].cpu().numpy())
            a,b = rows(one),rows(two)
            proposed = sync_time()
            rgb = np.asarray(image)
            desc = descriptors(rgb)
            ranked = retrieve(desc,bank_rgb,one)
            retrieved = clock()
            matches = {"ring":ranked[0],
                       "same":retrieve(desc,bank_rgb,one,radius=0)[0],
                       "center":retrieve(desc,bank_rgb,one,use_center=True)[0]}
            changed = descriptors(replace_center(rgb,one))
            if retrieve(changed,bank_rgb,one)!=ranked:
                raise ValueError("center affects matching")
            rec = {key:r[key] for key in ["id","label","tiny","width","height"]}
            rec.update(windows=[one,two], read={}, scores={},
                       time=dict(encode=after-start, proposal_both=proposed-after,
                                 ring=retrieved-proposed), N=576, ring_check=True)
            item = (p,q,d,a,b,matches,ranked,rec)
            if prev is None:
                first = item
            else:
                finish(item,prev,f)
            prev = (r["id"],ranked[0])
        finish(first,prev,f)
    ordered = dev[1:]+dev[:1]
    summary = summarize(records,ordered)
    hits = coverage(records,ordered)
    (out/"coverage.json").write_text(json.dumps(hits))
    summary["coverage"] = {}
    for name, subset in [("all",hits), ("tiny",[h for h in hits if h["tiny"]])]:
        summary["coverage"][name] = dict(
            n=len(subset), first=sum(h["first"]>0 for h in subset),
            extra=sum(h["first"]==0 and h["second"]>0 for h in subset))
    assert sorted(r["donor"] for r in records)==sorted(r["id"] for r in records)
    assert all(r["donor"]!=r["id"] for r in records)
    summary.update(config=vars(args),manifest=hashlib.sha256(path.read_bytes()).hexdigest(),
                   references=[r["id"] for r in refs], ring_checks=len(records),
                   seconds=dict(load=t1-t0,bank=t2-t1,queries=clock()-t2),
                   allocated=torch.cuda.max_memory_allocated(),
                   stage_ms={k:float(1000*np.mean([r["time"][k] for r in records]))
                             for k in records[0]["time"]})
    (out/"summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2)+"\n")
    print("complete",summary["n"])


if __name__=="__main__":
    main()
