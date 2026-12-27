"""C03. A same-hidden-state fp32 Yes/No contrast against the native fp16 LM head."""
import argparse
import json
import os
import numpy as np
import torch

from common import OUT, PRODUCTS, expired, parent_file, product_rows, paired, read_jsonl, save, metrics
from engine import Engine, TOKENS, tensor_hash
from layout.pilot import uniform
from roles.data import load_rgb


def probe(e, p, rows, ix, w):
    hidden = []
    def capture(mod, args):
        hidden.append(args[0][0, -1].clone())
    handle = e.model.lm_head.register_forward_pre_hook(capture)
    try:
        ans = e.read(p, rows, ix)
    finally:
        handle.remove()
    assert len(hidden) == 1 and hidden[0].shape == (2048,)
    logits32 = w @ hidden[0].float()
    # s=lp(Yes)-lp(No)=logit(Yes)-logit(No). Last projection precision only.
    return [ans["score"], float(logits32[0]-logits32[1])]


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS)
    a=ap.parse_args()
    run = json.loads((OUT/"config.json").read_text())["parent_run_ids"][0]
    control = json.loads(parent_file(run, "protocol.json").read_text())
    assert control["arms"]["source"]=="b16" and control["arms"]["product"]==a.product
    original = read_jsonl(parent_file(run, "predictions.jsonl"))
    split = product_rows(a.product, seed="C01/42")
    queries = [q for role in ("fit","dev") for q in split[role][1:] + split[role][:1]]
    paired(original, queries)
    assert [r["id"] for r in split["ref"]] == control["reference_ids"]
    e = Engine()
    w = e.model.lm_head.weight[list(TOKENS)].float()
    refs = [e.prepare(load_rgb(r)) for r in split["ref"]]
    assert all(torch.equal(p["pos"],refs[0]["pos"]) for p in refs)
    grids = {}
    records = []
    for k in (72,192):
        u, groups = uniform(k, e.device)
        zs = [(f"r{j}",p["visual"][u]) for j,p in enumerate(refs)]
        zs.extend([("pool",refs[0]["visual"][groups].float().mean(1).half()),
                   ("repeat",refs[0]["visual"].float().mean(0,keepdim=True).half().expand(k,-1)),
                   ("reverse",refs[0]["visual"][u.flip(0)])])
        assert zs[0][0] == "r0" and tensor_hash(zs[0][1]) == control["fixed"][str(k)]["vector"]
        grids[k] = zs
    with (OUT/"predictions.jsonl").open("x") as f:
        for row in original:
            expired()
            scores = {}
            for k,zs in grids.items():
                coords=row["indices"][str(k)]
                for key,z in zs:
                    pair = probe(e, refs[0], z, coords, w)
                    assert np.isfinite(pair).all()
                    if key=="r0":
                        assert pair[0]==row["results"]["fixed"+str(k)]["score"]
                    scores[f"{key}@{k}"]=pair
            records.append(dict(id=row["id"], scores=scores))
            f.write(json.dumps(records[-1]) + "\n")
            f.flush()
            if len(records)%10==1:
                print(len(records))
    paired(records,queries)
    n=len(split["fit"])
    y=np.array([q["label"] for q in queries[n:]])
    micro=np.array([q["tiny"] for q in queries[n:]])
    summary={}
    for key in records[0]["scores"]:
        v=np.asarray([r["scores"][key] for r in records])
        for i,kind in enumerate(("fp16","fp32")):
            s=v[:, i]
            result,_=metrics(s[n:],y,micro,s[:n])
            result.update(sd=float(s[n:].std()), unique=len(np.unique(s[n:])),
                          corr_native=float(np.corrcoef(v[n:].T)[0,1]) if v[n:].std(0).min()>0 else None)
            summary[f"{key}.{kind}"]=result
    save("summary.json",dict(product=a.product, n=len(records), arms=summary,
                             max_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
