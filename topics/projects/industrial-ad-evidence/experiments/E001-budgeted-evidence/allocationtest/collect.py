"""D76. Fixed 784 M392 B11 compute. Change only the selected complete 2x2 cells."""
from dataclasses import replace
import sys
import numpy as np
import torch
from allocationtest.design import RULES,ARMS,CACHED,data,split
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import device_rgb,prepare,resize
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import observe
from reexpand.propose import Tap
from reexpand.stage import Stage,Route
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftphase.extract import bank,encode
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from spatialzoom.regions import distributed,donor
from structuretest.policies import Alternative,selections
from subpatch.online import grid

K=392
BASE=Route(784,11,3,11,K,"mean")

def compact(ix):
    return ix.cpu().numpy().astype(np.uint16)

def const(stage,priority):
    stage.priority.copy_(torch.as_tensor(priority,device=stage.priority.device,dtype=torch.float32))


def constant_bank(stage,images,plan):
    vals=[];slots=[]
    for i,a in enumerate(images):
        const(stage,plan[i])
        x,_,ix=encode(stage,a)
        vals.append(x.clone())
        slots.append(compact(ix))
    return PeakBank(torch.stack(vals),784),np.stack(slots)


def verify46(p,pre,meta,masks):
    assert read(pre,p+".json")==dict(ids=meta["ids"],refs=meta["refs"])
    assert read(pre)["k"]==K
    n=len(meta["ids"])
    with np.load(parent_file(pre,p+".npz")) as f:
        for key,signal in RULES.items():
            name=Route(784,12,3,12,K,signal=signal).name
            if key!="D":
                np.testing.assert_array_equal(masks[key][:8],selections(f[name+".refs"],K))
            np.testing.assert_array_equal(masks[key][8:8+n],selections(f[name+".kept"],K))


class Panel:
    def __init__(self,p,first,pool,stages,once,model):
        self.p=p
        self.parts=data(first,pool,p)
        rows,h,members=self.parts
        self.stages=stages
        self.model=model
        self.tab=grid(784)
        self.static=783-np.argsort(distributed())
        self.images={}
        self.cache={k:{} for k in CACHED}
        const(stages["S"],self.static)
        for r in rows+h+members:
            expired()
            name=r["id"]
            img=resize(device_rgb(load_rgb(r)),784)
            self.images[name]=img
            for k in CACHED:
                z,_,ix=encode(stages[k],img)
                self.cache[k][name]=z.clone(),compact(ix)
        self.once=once

    def run(self,fold,job,pre):
        p=self.p
        refs,query,meta=split(*self.parts,fold,job,p)
        images=[self.images[r["id"]] for r in refs]
        stage=self.stages["A"]
        aligned,_,ref_ix=bank(stage,self.stages["tap"],images)
        ref_masks=selections(ref_ix,K)
        target=784*ref_masks.sum(0).astype(int)+self.static
        out={"votes":ref_masks.sum(0).astype(np.uint8)}
        dindex=donor(query)
        donor_ref=ref_masks[donor(refs)]
        records={arm:[] for arm in ARMS}
        masks={"A":[ref_ix]}
        banks={"A":aligned}
        for key in CACHED:
            acts,slots=zip(*(self.cache[key][r["id"]] for r in refs),strict=True)
            banks[key]=PeakBank(torch.stack(acts),784)
            masks[key]=[np.stack(slots)]
        for key,plan in (("F",[target]*8),("D",donor_ref)):
            banks[key],slots=constant_bank(self.stages["F"],images,plan)
            masks[key]=[slots]
        for key in RULES:
            masks[key].append([])
        prior=torch.empty((len(query),3136,384),device="cuda",dtype=stage.tower.precision)
        third=torch.empty_like(prior)
        for i,r in enumerate(query):
            expired()
            z,t,ix=encode(stage,self.images[r["id"]])
            prior[i].copy_(z.reshape(-1,384))
            third[i].copy_(t.reshape(-1,384))
            masks["A"][1].append(compact(ix))
        chosen=selections(np.stack(masks["A"][1]),K)
        for i,r in enumerate(query):
            expired()
            img=self.images[r["id"]]
            options={"A":prior[i]}
            for key in CACHED:
                options[key],ix=self.cache[key][r["id"]]
                masks[key][1].append(ix)
            for key,arr in (("F",target),("D",chosen[dindex[i]])):
                prog=self.stages["F"]
                const(prog,arr)
                z,t,ix=encode(prog,img)
                options[key]=z.clone()
                masks[key][1].append(compact(ix))
                if i==0:
                    assert torch.equal(t.reshape_as(third[i]),third[i])
            for key in ARMS:
                records[key].append(observe(options[key[0]],third[i],banks[key[1]],self.tab))
        for key,(r,q) in masks.items():
            masks[key]=selections(np.vstack([r,np.stack(q)]),K)
            out[key+".mask"]=np.packbits(masks[key],axis=1)
        np.testing.assert_array_equal(masks["D"],np.vstack([donor_ref,chosen[dindex]]))
        for key,formula in (("F",target),("S",self.static)):
            selected=np.argsort(-formula,kind="stable")[:K]
            assert masks[key][:,selected].all()
        if fold==0:
            verify46(p,pre,meta,masks)
        with np.load(parent_file(job,p+".npz")) as a:
            np.testing.assert_array_equal(a[BASE.name+".support"],ref_ix)
            original=np.argsort(-a["aligned"],axis=1,kind="stable")[:,:K]
            assert np.take_along_axis(chosen,original,1).all()
            for code,seq in records.items():
                sig=collect(seq,56,self.model)
                for key,val in sig.items():
                    if code=="AA":
                        np.testing.assert_array_equal(val,a[BASE.name+"."+key])
                    out[code+"."+key]=val
            out["native.ix"]=a[Route(784,11).name+".ix"]
        stem=f"{p}.{fold}"
        np.savez_compressed(OUT/(stem+".npz"),**out)
        save(stem+".json",meta)
        print(p,fold,len(query),len(records),flush=True)
        return dict(product=p,fold=fold,items=len(query),support=len(refs),checked=len(query),
                    verified46=len(meta["ids"]) if fold==0 else 0)


@torch.inference_mode()
def main():
    pool,pre,history=parents()[:3]
    jobs=read(history)["jobs"][:8]
    assert jobs[0] in parents()
    mode=sys.argv[1]
    test=P if mode=="first" else [mode]
    assert set(test)<=set(P)
    folds=[0] if mode=="first" else list(range(1,8))
    info=read(jobs[0])
    assert info["pool"]==pool and not info["probe"] and info["fit"]==read(pre)["fit"]
    prepare(784)
    tower=Small(info["asset"])
    stages={"tap":Tap(tower,3),"A":Stage(tower,BASE)}
    for key in ("P","C","F","S"):
        stages[key]=Alternative(tower,replace(BASE,signal=RULES[key]))
    out=[]
    for p in test:
        view=Panel(p,jobs[0],pool,stages,len(folds)==1,head(info["fit"],p))
        for k in folds:
            assert jobs[k] in parents() and read(jobs[k])["fold"]==k
            out.append(view.run(k,jobs[k],pre))
        del view
    table("checks.csv",out)
    save("summary.json",dict(jobs=jobs,pool=pool,asset=info["asset"],fit=info["fit"],pre=pre,history=history,
        products=test,folds=folds,arms=ARMS,verified=sum(x["checked"] for x in out),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="Query then reference selection. Reuse image-only P/C/S encodings between support groups."))
if __name__=="__main__":
    main()
