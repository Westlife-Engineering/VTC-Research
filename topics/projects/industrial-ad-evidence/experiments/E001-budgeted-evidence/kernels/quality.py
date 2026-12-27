"""T03a, independent backend processes. Rebuild native baselines from RGB."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn.functional import normalize

import common
from engine import Engine, tensor_hash
from roles.data import load_rgb
from vision.grid import neighbors
from vision import prefix
from layout.pilot import map_score, uniform

SIDES=(392,672,1008)
TAPS=(8,16,20,24,32)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["native","packed","segmented","cached"])
    args=ap.parse_args()
    if args.mode!="native":
        from kernels import packed
    engine=Engine()
    start=time.monotonic()
    assert engine.vi.fullatt_block_indexes==[7,15,23,31]
    stats=[]
    with (common.OUT/"predictions.jsonl").open("x") as stream:
        for side in ((392,) if args.mode=="segmented" else (392,672) if args.mode=="cached" else SIDES):
            far=neighbors(side,engine.device)
            for prod in common.PRODUCTS:
                split=common.product_rows(prod)
                bank={k:[] for k in TAPS}
                gate_refs=[]
                targets=split["ref"]+split["fit"]+split["dev"]
                records=[]
                for i,row in enumerate(targets):
                    common.expired()
                    keep=row["id"] in {split["ref"][0]["id"],split["dev"][0]["id"]}
                    image=load_rgb(row)
                    if args.mode=="native":
                        p=engine.prepare(image,side,TAPS)
                    else:
                        p=packed.prepare(engine,image,side,TAPS,check=keep,tile=64 if args.mode=="segmented" else 0 if args.mode=="cached" else None)
                    feat={str(k):x for k,x in p["blocks"].items()}
                    feat["merger"]=p["visual"]
                    assert set(feat)==set(map(str,TAPS))|{"merger"}
                    for x in feat.values():
                        assert torch.isfinite(x).all()
                    rec=dict(id=row["id"],role=row["role"],product=prod,side=side,
                             hashes={k:tensor_hash(x) for k,x in feat.items()},
                             inputs={k:tensor_hash(p[k]) for k in ["pixels","pos","ids","mask","grid"]},
                             full=engine.read(p,trace=True),scores={})
                    if keep:
                        rec["tensors"]=f'{prod}-{side}-{row["role"]}.pt'
                        torch.save({k:x.cpu().contiguous() for k,x in feat.items()},common.OUT/rec["tensors"])
                    if row["role"]=="ref":
                        for k in TAPS:
                            bank[k].append(prefix.normalized(p["blocks"][k]))
                        gate_refs.append(p["blocks"][16].float().mean(1))
                    else:
                        for k in TAPS:
                            d=prefix.visual_map(p["blocks"][k],bank[k],far)
                            rec["scores"][str(k)]=prefix.top2(d)
                        if side==672:
                            b=normalize(torch.cat(gate_refs),dim=-1)
                            risk=map_score(p["blocks"][16].float().mean(1),b,1)
                            rec["risk"]=float(risk.topk(2).values.mean())
                            for k in (72,192):
                                ix,_=uniform(k,engine.device)
                                rec["u"+str(k)]=engine.read(p,p["visual"][ix],ix)
                    records.append(rec)
                    stream.write(json.dumps(rec,allow_nan=False)+"\n")
                    stream.flush()
                    del p,feat
                    if i%20==0:
                        print(args.mode,side,prod,i,round(time.monotonic()-start,2),flush=True)
                common.paired(records,targets)
                stats.append(dict(product=prod,side=side,n=len(records)))
    common.save("summary.json",dict(mode=args.mode,stats=stats,peak_bytes=torch.cuda.max_memory_allocated(),
                                    taps=TAPS,seconds=time.monotonic()-start,model_lock=engine.lock))


if __name__=="__main__":
    main()
