"""D59c. Matched RGB inputs with independently set query/support B3 layout donors."""
import sys
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from contrast.score import P
from lattice.keys import Matrix,BLOCK
from reexpand.core import apply
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import Stage,Route
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank


OPTIONS={"raw":("o","o","o"),"both":("f","f","f"),"fixed":("f","o","o"),
         "query_fixed":("f","o","f"),"support_fixed":("f","f","o")}


class External(Stage):
    def __init__(self,t,route):
        self.priority=torch.zeros(784,device=t.device)
        super().__init__(t,route)

    def compress(self,x,h):
        r=self.route
        fine,outer,phase=self.layout.indices(self.priority)
        z,saved=self.layout.fold(x,fine,outer,phase)
        z=apply(self.tower.network,z,r.begin,r.end,self.bias)
        return self.layout.unfold(z,saved,fine,outer),fine


class Joint(Matrix):
    def __init__(self):
        super().__init__()
        self.b=np.arange(BLOCK+1)
        self.q=self.q[:BLOCK+1]


def pixels(t,row):
    rgb=load_rgb(row)
    orig=t.resize(rgb,784)
    filt=t.resize(t.resize(rgb,672),784)
    return {k:torch.from_numpy(np.array(pic,copy=True)).to(t.device) for k,pic in (("o",orig),("f",filt))}


def play(prog,img):
    prog.input.copy_(img)
    return prog.capture()


def choose(tap,imgs,refs,skip=None):
    out={}
    for name,img in imgs.items():
        x=play(tap,img)[0]
        v=torch.bmm(x,refs[name].transpose(1,2)).view(784,4,8,4)
        if skip is not None:
            v[:,:,skip,:]=-torch.inf
        out[name]=(1-v.amax((2,3))).amax(1)
    return out


def early(tap,refs):
    out={}
    for name in ("o","f"):
        z=torch.stack([play(tap,im[name])[0].clone() for im in refs])
        out[name]=z.permute(1,0,2,3).reshape(784,32,384).contiguous()
    return out


def lost(priority):
    a,b=(torch.argsort(priority[k],descending=True,stable=True)[:392] for k in ("o","f"))
    return int((~torch.isin(a,b)).sum())


def collect(p,route,prog,tap,source,pool,before,mtx):
    rows,h,rest,refs=data(pool,p,0)
    items=rows+h+rest
    ids=[r["id"] for r in rows+h]
    meta=read(source,p+".json")
    assert ids==meta["ids"] and [v["id"] for v in rest]==meta["rest"] and [v["id"] for v in refs]==meta["refs"]
    plans=OPTIONS if route.begin else {k:OPTIONS[k] for k in ("raw","both")}
    with np.load(parent_file(source,p+".npz")) as f:
        old={k:f[route.name+"."+k] for k in ("s","near","ix","third","support")}
        priority=f["aligned"]
    images=[pixels(prog.tower,v) for v in refs]
    support=early(tap,images) if route.begin else {}
    banks={};saved=[];diff=[]
    for i,inputs in enumerate(images):
        pri=choose(tap,inputs,support,i) if route.begin else {}
        if pri:
            diff.append(lost(pri))
        for rgb,_,b in plans.values():
            if (rgb,b) in banks and len(banks[rgb,b])==i+1:
                continue
            if pri:
                prog.priority.copy_(pri[b])
            z,_,fine=play(prog,inputs[rgb])
            if rgb=="o":
                np.testing.assert_array_equal(fine.cpu().numpy(),old["support"][i])
            banks.setdefault((rgb,b),[]).append(z.clone())
    banks={key:PeakBank(torch.stack(v),784) for key,v in banks.items()}
    samples={k:[] for k in plans}
    third={k:[] for k in plans}
    offset={k:0 for k in plans}
    for i,row in enumerate(items):
        expired()
        inputs=pixels(prog.tower,row)
        pri=choose(tap,inputs,support) if route.begin else {}
        if pri:
            np.testing.assert_array_equal(pri["o"].cpu().numpy(),priority[i])
            saved.append(lost(pri))
        states={}
        for key,(rgb,a,b) in plans.items():
            if (rgb,a) not in states:
                if pri:
                    prog.priority.copy_(pri[a])
                states[rgb,a]=tuple(v.clone() for v in play(prog,inputs[rgb]))
            z,h3,_=states[rgb,a]
            _,vals,t=mtx.derive(banks[rgb,b],z,h3,i==16)
            if key=="raw":
                for field in ("score","ix","near"):
                    np.testing.assert_array_equal(vals[field][0],old["s" if field=="score" else field][i])
                np.testing.assert_array_equal(t[vals["weights"][0]],old["third"][i])
            vals["weights"]+=offset[key]
            offset[key]+=len(t)
            third[key].append(t)
            samples[key].append(vals)
    out={}
    for key in samples:
        out[key+".third"]=np.concatenate(third[key])
        for field in samples[key][0]:
            out[key+"."+field]=np.stack([v[field] for v in samples[key]],axis=1)
    if before:
        with np.load(parent_file(before,p+".npz")) as f:
            for k in ("score","ix","near"):
                raw=f[k]
                np.testing.assert_array_equal(out["raw."+k][:,:len(ids)],
                                              np.concatenate((raw[:1],raw[1+2*BLOCK:1+3*BLOCK])))
    out["changed"]=np.asarray(saved)
    out["refs"]=np.asarray(diff)
    save(p+".json",meta)
    np.savez_compressed(OUT/(p+".npz"),**out)
    print(p,len(items),offset,flush=True)
    return dict(product=p,n=len(items),dev=len(rows)-16,refs=np.mean(diff) if diff else 0,
                changed=np.mean(saved[16:len(rows)]) if saved else 0)


@torch.inference_mode()
def main():
    _,pool,source,anchor,native,compressed=parents()[:6]
    cfg=read(source)
    assert cfg["pool"]==pool and cfg["fold"]==0 and not cfg["probe"]
    name=sys.argv[1]
    assert name in ("native","mean","phase")
    route=Route(784,11) if name=="native" else Route(784,11,3,11,392,name)
    before=dict(native=native,mean=compressed,phase=None)[name]
    t=Small(cfg["asset"])
    prog=External(t,route)
    tap=Tap(t,3) if route.begin else None
    mtx=Joint()
    out=[collect(p,route,prog,tap,source,pool,before,mtx) for p in P]
    table("selection.csv",out)
    save("summary.json",dict(name=name,route=route.name,pool=pool,source=source,anchor=anchor,before=before,
         fit=cfg["fit"],asset=cfg["asset"],programs=list(OPTIONS) if route.begin else ["raw","both"],
         settings=OPTIONS,peak_mib=torch.cuda.max_memory_allocated()/2**20,
         order="Original T16, dev, G02, then 56 donors. All lattice, then 49 matched query and key omissions."))


if __name__=="__main__":
    main()
