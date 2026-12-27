"""PI02. Same-image null and decomposition of which queries read the favored image."""
from collections import defaultdict
import numpy as np

from common import parent_file,read_jsonl,save
from extentqa.read import ORDERS,panel
from extentqa.score import effect
from extentmass.regions import WINDOWS,ARMS,PROMPTS
from extentmass.score import response,difference
from scorecard import parents,read,table
from viewchoice.score import unpack


def merge(ids):
    data = panel(ids[0],"next")
    rows = {}
    model = read(ids[1])["model"]
    for key in ids[1:3]:
        h = read(key)
        assert h["inputs"][0]==ids[0] and tuple(h["arms"])==ARMS and h["prior_equal"]
        assert h["model"]==model and h["n"]==9
        i,m = map(int,h["fragment"].split("/"))
        assert m==2
        arr = read_jsonl(parent_file(key,"areas.jsonl"))
        for d,z in zip(data[i::m],arr,strict=True):
            t = z["uid"]
            assert t==d["uid"] and t not in rows
            rows[t] = z
            for mode in ("pair","placebo"):
                for q in PROMPTS:
                    menu = z[mode][q]
                    assert list(menu)==list(ARMS)
                    for ix,(i,j) in enumerate(ORDERS):
                        # Weighting the second image cannot affect the first image or inter-image text.
                        second = str(1-i if mode=="pair" else 1)
                        assert menu["other"+second][ix]==menu["separator"+second][ix]==menu["mean"][ix]
                        assert menu["own"+second][ix]==menu["prefix"+second][ix]
    assert len(rows)==18
    return model,data,[rows[d["uid"]] for d in data],h["tokens"]


def unpack_all(rows,tokens,mode):
    return {a:np.asarray([[[unpack(x,i if mode=="pair" else 0,j,tokens) for (i,j),x in
            zip(ORDERS,z[mode][q][a],strict=True)] for q in PROMPTS] for z in rows]) for a in ARMS}


def main():
    ids = parents()
    model,data,records,tokens = merge(ids)
    effects,compare,parts,check,full = [],[],[],[],[]
    for mode in ("pair","placebo"):
        w = unpack_all(records,tokens,mode)
        for a in WINDOWS:
            x,y = w[a+"0"],w[a+"1"]
            effects.append(dict(model=model,mode=mode,arm=a,**effect(x,y)))
            if a!="prefix":
                compare.append(dict(model=model,mode=mode,**difference(w,a,"prefix")))
            z = response(w,a)
            signs = [((z[:,0]-z[:,1])/2).mean(1),((z[:,0]+z[:,1])/2).mean(1)]
            for grp in sorted({d["category"] for d in data}):
                use = np.asarray([r["category"]==grp for r in data])
                parts.append(dict(model=model,mode=mode,arm=a,category=grp,n=use.sum(),
                       effect=signs[0][use].mean(),shared=signs[1][use].mean()))
            # Effect versus untreated mean when only first / second displayed image is upweighted.
            for place in (0,1):
                out,u0 = [],[]
                for ix,(i,j) in enumerate(ORDERS):
                    which = (i if mode=="pair" else 0)^place
                    b = w[a+str(which)][:,:,ix]
                    s = w["mean"][:,:,ix]
                    orient = np.array([1-2*which,1-2*which,1-2*which])
                    out.append(b*orient)
                    u0.append(s*orient)
                result,base = np.stack(out,2),np.stack(u0,2)
                diff = result[...,0]-base[...,0]
                first,inverse = diff.mean((0,2))
                change = (result[...,1]!=base[...,1])
                full.append(dict(model=model,mode=mode,arm=a,place=place,n=len(data),larger=first,smaller=inverse,
                            contrast=(first-inverse)/2,changed=int(change.sum()),valid=int((result[...,1]!=0).sum())))
        y = response(w,"prefix")
        z = sum(response(w,k) for k in ("own","other","separator"))
        single = response(w,"own")
        rms = lambda x:float(np.sqrt(np.mean(x*x)))
        check.append(dict(model=model,mode=mode,n=len(y),prefix=rms(y),own=rms(single),other=rms(response(w,"other")),
             separator=rms(response(w,"separator")),residual=rms(y-z),own_only_error=rms(y-single),
             max_residual=np.abs(y-z).max()))
    for name,stats in (("effects",effects),("compare",compare),("products",parts),("display",full),("residual",check)):
        table(name+".csv",stats)
    save("summary.json",dict(inputs=ids,model=model,n=18,zero_cross=True))


if __name__=="__main__":
    main()
