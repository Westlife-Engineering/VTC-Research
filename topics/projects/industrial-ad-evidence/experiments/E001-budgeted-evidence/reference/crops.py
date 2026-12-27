"""B05. Scale, context, local registration and multiple normal templates."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn.functional import normalize

import common
from reference.pilot import fields, heatmap, peak, sync_time
from reference.regions import descriptors, retrieve, rows, windows
from reference.scores import summarize
from roles.data import load_rgb


def square(image,win):
    y,x = win
    top = max(0,min(y-1,18))
    left = round(x*image.width/24)
    upper = round(top*image.height/24)
    return image.crop((left,upper,left+image.width//4,upper+image.height//4)),y-top


def distance(q,bank,scale):
    n = 24*scale**2
    ids = torch.arange(n,device=q.device)
    xy = torch.stack((ids//(6*scale),ids%(6*scale)),-1)
    far = (xy[:,None]-xy).abs().amax(-1)>scale
    sim = normalize(q.float()) @ normalize(bank.float(),dim=-1).transpose(-1,-2)
    return 1-sim.masked_fill(far,-torch.inf).amax(-1)


def readings(query,matches,same,scale,encode,images,win):
    q = encode(query,win,scale)
    bank = torch.stack([encode(image,win,scale) for image in images])
    d = distance(q,bank,scale)
    shifted = matches[0]
    adjusted = encode(images[shifted.rid],(shifted.y,shifted.x),scale)
    close = distance(q,adjusted[None],scale)[0]
    scores = dict(first=d[0],same=d[same.rid],ring=close,
                  multi=d.amin(0),median=d.quantile(.5,dim=0))
    return scores


@torch.inference_mode()
def main():
    from engine import Engine
    parser = argparse.ArgumentParser()
    parser.add_argument("product",choices=common.PRODUCTS+common.EXPAND)
    args = parser.parse_args()
    p = args.product
    domain = "manifest" if p in common.PRODUCTS else "extension"
    groups = common.product_rows(p,domain)
    t0 = sync_time()
    model = Engine()
    images = [load_rgb(r) for r in groups["ref"]]
    bank = np.stack([descriptors(np.asarray(im)) for im in images])
    ref = [fields(model.prepare(im,672,(16,))) for im in images]
    support = {k:torch.stack([s[k] for s in ref]) for k in ["m","b"]}
    t1 = sync_time()
    records = []
    targets = groups["fit"]+groups["dev"]
    with (common.OUT/"predictions.jsonl").open("x") as dest:
        for r in targets:
            common.expired()
            image = load_rgb(r)
            desc = descriptors(np.asarray(image))
            q = fields(model.prepare(image,672,(16,)))
            b,m = [heatmap(q[k],support[k]) for k in ["b","m"]]
            one,two = windows(b.cpu().numpy(),m.cpu().numpy())
            rec = {k:r[k] for k in ["id","product","role","label","tiny"]}
            rec.update(windows=[one,two], matches=[],scores=dict(
                b_stop=peak(b[rows(one)]), b_dense=peak(b),
                b_search=peak(b[np.r_[rows(one),rows(two)]])))
            seen = {}
            def encode(src,win,scale):
                key = (id(src),win,scale)
                if key not in seen:
                    patch,start = square(src,win)
                    z = fields(model.prepare(patch,168*scale,(16,)))["b"]
                    seen[key] = z.reshape(6*scale,6*scale,-1)[start*scale:(start+4)*scale].flatten(0,1)
                return seen[key]
            values = {}
            for win in (one,two):
                matches = retrieve(desc,bank,win)
                same = retrieve(desc,bank,win,radius=0)[0]
                rec["matches"].append(dict(ring=vars(matches[0]),same=vars(same)))
                for s in [1,2]:
                    result = readings(image,matches,same,s,encode,images,win)
                    for k,v in result.items():
                        name = f"{s}_{k}"
                        if win==one:
                            values[name] = v
                        else:
                            pool = torch.cat([values[name],v])
                            for step,d in [("first",values[name]),("both",pool)]:
                                rec["scores"][f"b_{name}_{step}"] = peak(d)
                                rec["scores"][f"b_{name}_{step}_area"] = float(d.topk(2*s*s).values.mean())
            rec["encodes"] = {str(s):sum(k[-1]==s for k in seen) for s in [1,2]}
            dest.write(json.dumps(rec,allow_nan=False)+"\n")
            dest.flush()
            records.append(rec)
            if len(records)%10==1:
                print(p,len(records),time.perf_counter()-t1,flush=True)
    t2 = sync_time()
    common.paired(records,targets)
    n = len(groups["fit"])
    summary = summarize(records[n:],groups["dev"],records[:n])
    summary.update(product=p,references=[r["id"] for r in groups["ref"]],n_fit=n,
                   setup=t1-t0,batch=t2-t1,peak_bytes=torch.cuda.max_memory_allocated())
    common.save("summary.json",summary)


if __name__=="__main__":
    main()
