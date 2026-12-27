"""B07. Center and partner support under re-encoded square contexts."""
import argparse
import json

import torch

import common
from reference.pilot import fields, heatmap, peak, sync_time
from reference.crops import distance
from reference.scores import summarize
from roles.data import load_rgb


def bounds(win,side):
    y,x = win
    top = min(max(0,y-(side-4)//2),24-side)
    left = min(max(0,x-(side-6)//2),24-side)
    return top,left,y-top,x-left


def core(z,dy,dx,side,scale):
    n=side*scale
    y,x = dy*scale,dx*scale
    return z.unflatten(-2,(n,n))[...,y:y+4*scale,x:x+6*scale,:].flatten(-3,-2)


def test(q, ref, win, side, scale):
    _,_,dy,dx = bounds(win,side)
    query,templates = (core(v,dy,dx,side,scale) for v in (q,ref))
    center = distance(query,templates,scale).amin(0)
    # A single coarse cell matches up to one original cell away. Keep the
    # same physical radius at doubled sampling, including cells outside center.
    n=side*scale
    ids = torch.arange(n*n,device=q.device)
    pos = torch.stack((ids//n,ids%n),-1).reshape(n,n,2)
    xy = pos[dy*scale:(dy+4)*scale,dx*scale:(dx+6)*scale].reshape(-1,2)
    far = (xy[:,None]-pos.reshape(-1,2)).abs().amax(-1)>scale
    sim = torch.nn.functional.normalize(query)@torch.nn.functional.normalize(ref,dim=-1).transpose(-1,-2)
    padded = 1-sim.amax(0).masked_fill(far,-torch.inf).amax(-1)
    assert torch.all(padded<=center+1.e-5)
    return {"center":center,"pad":padded}


@torch.inference_mode()
def main():
    from engine import Engine
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=common.PRODUCTS)
    p=ap.parse_args().product
    parent, = json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"]
    previous = common.read_jsonl(common.parent_file(parent,"predictions.jsonl"))
    groups = common.product_rows(p)
    targets=groups["fit"]+groups["dev"]
    common.paired(previous,targets)
    t0=sync_time()
    model=Engine()
    images=[load_rgb(r) for r in groups["ref"]]
    def encode(im,win,side,scale):
        y,x,_,_=bounds(win,side)
        top,left=round(y*im.height/24),round(x*im.width/24)
        length=round(side*im.width/24)
        box=im.crop((left,top,left+length,top+length))
        return fields(model.prepare(box,28*scale*side,(16,)))["b"]
    dense=torch.stack([encode(im,(0,0),24,1) for im in images])
    t1=sync_time()
    results=[]
    with (common.OUT/"predictions.jsonl").open("x") as f:
        for old,row in zip(previous,targets):
            common.expired()
            im=load_rgb(row)
            q24=encode(im,(0,0),24,1)
            rec={key:row[key] for key in ["id","role","label","tiny","product"]}
            rec.update(windows=old["windows"],scores={"b_stop":old["scores"]["b_stop"]})
            totals={}
            for win in old["windows"]:
                for side,scale in [(24,1),(6,1),(6,2),(12,1),(12,2)]:
                    q,bank = (q24,dense) if side==24 else (
                        encode(im,win,side,scale),
                        torch.stack([encode(image,win,side,scale) for image in images]))
                    for kind,values in test(q,bank,win,side,scale).items():
                        name=f"b_{side}_{scale}_{kind}"
                        totals.setdefault(name,[]).append(values)
            for name,parts in totals.items():
                rec["scores"][name]=peak(torch.cat(parts))
                rec["scores"][name+"_first"]=peak(parts[0])
            for new,prior in [("b_24_1_pad","b_search"),("b_6_1_center","b_1_multi_both"),
                              ("b_6_2_center","b_2_multi_both")]:
                assert abs(rec["scores"][new]-old["scores"][prior])<1.e-5
            results.append(rec)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if len(results)%10==1:
                print(p,len(results),sync_time()-t1)
    n=len(groups["fit"])
    summary=summarize(results[n:],groups["dev"],results[:n])
    summary.update(product=p,ref_ids=[r["id"] for r in groups["ref"]],n_fit=n,
                   setup_s=t1-t0,elapsed_s=sync_time()-t1,peak_bytes=torch.cuda.max_memory_allocated())
    common.save("summary.json",summary)


if __name__=="__main__":
    main()
