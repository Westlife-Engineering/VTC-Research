"""M03. Change the complete model or change only its 2x2 proposal.

3B proposal on 7B is a paired diagnostic. 7B proposal itself needs only the
7B input and its eight references. Both come from previously checked maps.
"""
import json
import torch
import numpy as np
from bias.exchange import propose
from common import expired, save, read_jsonl, paired, parent_file, OUT
from contrast.language import Sharded
from contrast.score import load,NAMES
from evidence.verify import groups
from layout.single import spread_order
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
import torch.nn.functional as F


@torch.inference_mode()
def main():
    ctrl,run,g08=parents()[:3]
    index=read(run)["index"]
    orig=read(g08,"design.json")
    p=orig["product"]
    d=index[p]["392"]["7B"]
    product,side,size,rows,h,g,maps,_=load(d)
    assert (p,392,"7B")== (product,side,size)
    before=read_jsonl(parent_file(g08,"predictions.jsonl"))
    paired(before,rows+h)
    ref=groups(p)[3]
    source=read(ctrl)["source"]
    e=Sharded(source)
    templates=[e.prepare(load_rgb(r),392,(16,)) for r in ref]
    bank=BlockBank(F.normalize(torch.stack([b["blocks"][16] for b in templates]).float(),dim=-1),7)
    template=templates[0]["visual"]
    del templates
    uniform=orig["uniform"]
    assert len(uniform)==49
    save("design.json",dict(product=p,side=392,map_run=d,control=ctrl,g08=g08,templates=orig["references"],
                            template=ref[0]["id"],scope="single-image, quality only",device_map=e.mapping,
                            selections=["3B","7B"],model="7B",text=37,uniform=uniform))
    num_same=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(rows+h):
            expired()
            info=e.prepare(load_rgb(row),392,(16,))
            v=info["visual"]
            heat=bank(info["blocks"][16]).cpu().numpy()
            assert np.array_equal(heat,maps[i,NAMES.index("b16")])
            win7=propose(heat,heat)[0]
            win3=before[i]["windows"]
            num_same+=int(win3==win7)
            scores={}
            cache={}
            def add(key,idx,replaced=()):
                ix=tuple(idx)
                assert ix==tuple(sorted(set(ix))) and len(ix) in (16,49,196)
                uid=(ix,tuple(replaced))
                if uid not in cache:
                    pick=torch.as_tensor(ix,device=e.device)
                    if replaced:
                        z=v.clone()
                        z[replaced]=template[replaced]
                    else:
                        z=v
                    val=e.read(info,z[pick],pick)
                    assert val["text"]==37 and val["k"]==len(ix) and val["first_length"]==37+len(ix)
                    cache[uid]=val["score"]
                scores[key]=cache[uid]
            add("full",range(196))
            add("uniform",uniform)
            for model,win in (("3B",win3),("7B",win7)):
                spread=spread_order(win)
                if model=="3B":
                    assert spread==before[i]["spread"]
                for k in (16,49):
                    for where in ("hot","mirror"):
                        seq=sorted(spread[:k-4]+win[where])
                        add(f"{model}.{where}@{k}",seq)
                        if k==49 and where=="hot":
                            add(f"{model}.replace",seq,win[where])
            rec=dict(id=row["id"],role=row["role"],product=p,windows=win7,scores=scores,forwards=len(cache))
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(p,i,len(rows+h),num_same,len(cache))
    save("summary.json",dict(product=p,control=ctrl,g08=g08,n=i+1,same=num_same,source=source,
                             arms=list(scores),peak_mib=[torch.cuda.max_memory_allocated(j)/2**20 for j in range(2)]))


if __name__=="__main__":
    main()
