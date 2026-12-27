"""G06. Repeat paired G05 with one-image proposals and a tapered RGB boundary.

Each image, including each negative, proposes its own window. Apply both windows
in both directions. The pair is the statistical unit, not a proposal or a paste.
"""
import json
import numpy as np
import torch
from PIL import Image
from common import OUT, expired, parent_file, read_jsonl, save
from engine import Engine, tensor_hash
from evidence.memory import build_bank, reference_distance, representation
from evidence.verify import groups, load_map
from roles.data import load_rgb
from scorecard import parents, read
from vision import prefix
from vision.grid import neighbors
from vision.analyze import reduce
from bias.exchange import SIDE,G,propose,pair_table


def mix(a,b,indices,smooth):
    r,c=divmod(indices[0],G)
    top,left=r*28,c*28
    crop=(left,top,left+56,top+56)
    target=a.copy()
    alpha=None
    if smooth:
        u=np.arange(56,dtype=np.float64)
        w=.5-.5*np.cos(np.minimum(np.minimum(u,55-u)/7,1)*np.pi)
        alpha=Image.fromarray(np.rint(255*w[:,None]*w[None,:]).astype(np.uint8))
    target.paste(b.crop(crop),crop,alpha)
    return target


@torch.inference_mode()
def main():
    g05=parents()[0]
    d=read(g05,"design.json")
    h01=d["source"]
    p,side,rows,h,g,names,maps=load_map(h01)
    assert p==d["product"] and side==SIDE
    e=Engine()
    far=neighbors(side,e.device)
    bank=build_bank(e,groups(p)[3],side,layers=(20,),rep=("raw",))[20,"raw"]
    assert tensor_hash(bank)==read(h01,"protocol.json")["bank_sha"]["20.raw"]
    heat=maps[:,names.index("16.raw.eight")]
    pairs=pair_table(rows,h,g)
    obs=read_jsonl(parent_file(g05,"predictions.jsonl"))
    order=rows+h
    def score(rgb):
        z=e.prepare(rgb,SIDE,taps=(20,))
        lm=e.read(z)
        assert lm["k"]==196 and lm["first_length"]==233
        x=representation(z["blocks"][20],"raw",G)
        mat=reference_distance(x,bank,far).amin(0).amax(-1).cpu().numpy()
        return dict(b20=float(reduce(mat,2)),lm=lm["score"])
    save("design.json",dict(parent=g05,h01=h01,product=p,side=SIDE,source="own b16 proposed for both directions",
                            stages=["raw", "hard", "soft"],soft="outer 7 px half cosine taper inside 56 square"))
    checks=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,((typ,ia,ib),rec) in enumerate(zip(pairs,obs,strict=True)):
            assert (typ,order[ia]["id"],order[ib]["id"])==(rec["kind"],rec["a"],rec["b"])
            a,b=[load_rgb(order[j]).resize((SIDE,SIDE),Image.Resampling.BICUBIC) for j in (ia,ib)]
            if i in {0,len(pairs)//2,len(pairs)-1}:
                assert [score(a),score(b)]==rec["raw"]
                checks+=2
            scores={}
            proposals=[]
            for j in (ia,ib):
                windows,translated=propose(heat[j],heat[j])
                proposals.append(dict(origin=order[j]["id"],windows=windows,translated=translated))
                for pos,ix in windows.items():
                    for mode in ("hard","soft"):
                        expired()
                        key=mode+"."+str(ix[0])
                        if key not in scores:
                            scores[key]=[score(mix(u,v,ix,mode=="soft")) for u,v in [(a,b),(b,a)]]
                        if mode=="hard" and ix==rec["windows"][pos]:
                            assert scores[key]==rec["interventions"]["pixel."+pos]
                            checks+=2
            out=dict(i=i,kind=typ,a=rec["a"],b=rec["b"],raw=rec["raw"],proposals=proposals,scores=scores)
            f.write(json.dumps(out,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(p,i,len(pairs),checks)
    save("summary.json",dict(product=p,n=len(pairs),regression_checks=checks,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
