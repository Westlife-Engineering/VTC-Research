"""DINO37a. Replay identical pixels through transiently compressed 784 towers."""
from dataclasses import asdict
import sys
import torch
import torch.nn.functional as F
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from scorecard import parents,table,read
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from spatialzoom.regions import proposals,keep,donor
from reservoir.screen import panel
from reexpand.core import Compressed,FULL,SETS,Shared
from reexpand.inside import Inside
from reexpand.propose import Tap,NAMES


def selection(spec,low,items,support):
    if isinstance(spec,Shared):
        values=low[:,NAMES.index(spec.selection)]
        if not support and spec.change=="donor":
            values=values[donor(items)]
        priority=np.argsort(-values,kind="stable",axis=1)
        expected=np.where(keep(priority,spec.keep))[1].reshape(len(items),spec.keep*4)
        return values,expected
    which=spec.selection
    pr=proposals(low,items)
    ids=np.arange(len(items))
    if which=="dense":
        which="mix"
    if which=="donor":
        if not support:
            ids=donor(items)
        which="mix"
    priority=783-pr["mix"] if which=="flip" else pr[which]
    expected=np.where(keep(priority[ids],spec.keep))[1].reshape(len(items),spec.keep*4)
    return low[ids],expected


def scores(q,keys):
    d=1-(q@keys.T).amax(1)
    return raster(d,56).cpu().numpy()


def collect(p,progs,lo,hi,probe,prior=None,tap=None):
    rows,h,_,lowcfg,low=panel(lo,p)
    highcfg,high=panel(hi,p)[-2:]
    refs=groups(p)[3]
    assert lowcfg["side"]==280 and highcfg["side"]==784
    assert all(lowcfg[k]==highcfg[k] for k in ("ids","refs","pool"))
    leave=low[:8,:8].copy()
    leave[np.arange(8),np.arange(8)]=np.inf
    query=rows+h
    n=6 if probe else len(query)
    lowq=low[64:,:8].min(1)
    lowr=leave.min(1)
    full=high[64:64+n,:8].min(1)
    cfg={}
    packed={}
    raw={}
    images=[device_rgb(load_rgb(r)) for r in refs]
    if prior:
        summary=read(prior)
        assert not summary["probe"] and summary["depth"]==tap.depth and summary["high"]==hi
        assert summary["names"]==list(NAMES)
        assert read(prior,p+".json")["ids"]==[r["id"] for r in refs+query]
        hints=np.load(parent_file(prior,p+".npy"),allow_pickle=False)
        features=torch.stack([upload(tap,rgb)[0].clone() for rgb in images])
        for s,prg in progs.items():
            if isinstance(s,Shared):
                assert s.begin==tap.depth
                prg.load(features)
    for spec,prog in progs.items():
        expired()
        name=spec.key
        shared=isinstance(spec,Shared)
        a,reference=selection(spec,hints[:8] if shared else lowr,refs,True)
        b,expected=selection(spec,hints[8:] if shared else lowq,query,False)
        cfg[spec]=torch.as_tensor(b[:n],device="cuda"),expected[:n]
        features=[];index=[]
        for i,rgb in enumerate(images):
            if shared:
                prog.exclude(i)
            if not shared or spec.change=="donor":
                prog.map.copy_(torch.as_tensor(a[i],device="cuda"))
            f,ix=upload(prog,rgb)
            features.append(f.clone());index.append(ix.cpu().numpy())
        if shared:
            prog.exclude()
        ref=F.normalize(torch.stack(features).float(),dim=-1)
        packed[spec]=ref.permute(1,0,2,3).reshape(-1,384).contiguous()
        raw[name+".refs"]=np.stack(index).astype(np.uint16)
        raw[name+".positions"]=np.zeros((n,4*spec.keep),np.uint16)
        raw[name+".full"]=np.zeros_like(full)
        if spec!=FULL:
            raw[name+".matched"]=np.zeros_like(full)
            raw[name+".reverse"]=np.zeros_like(full)
        cfg[spec]=(*cfg[spec],reference)
    for j,row in enumerate(query[:n]):
        expired()
        rgb=device_rgb(load_rgb(row))
        for spec,prog in progs.items():
            name=spec.key
            if not isinstance(spec,Shared) or spec.change=="donor":
                prog.map.copy_(cfg[spec][0][j])
            x,ix=upload(prog,rgb)
            q=F.normalize(x.float().view(-1,384),dim=-1)
            if spec==FULL:
                orig=q
            raw[name+".positions"][j]=ix.cpu().numpy()
            raw[name+".full"][j]=scores(q,packed[FULL])
            if spec!=FULL:
                raw[name+".matched"][j]=scores(q,packed[spec])
                raw[name+".reverse"][j]=scores(orig,packed[spec])
    checks=[]
    for s,(_,expected,reference) in cfg.items():
        k=s.key
        a=raw[k+".full"]
        assert np.isfinite(a).all()
        if s.keep==784:
            np.testing.assert_array_equal(a,full)
            if s!=FULL:
                for other in ("matched","reverse"):
                    np.testing.assert_array_equal(raw[k+"."+other],full)
        for part in ("matched","reverse"):
            if s!=FULL:
                assert np.isfinite(raw[k+"."+part]).all()
        discrepancy=(raw[k+".positions"]!=expected).any(1).sum()
        referr=(raw[k+".refs"]!=reference).any(1).sum()
        if isinstance(s,Shared):
            assert discrepancy==0,(p,k,discrepancy)
        checks.append(dict(product=p,spec=k,count=n,retained=4*s.keep,mid=s.length,
                  patch_layers=s.work,selected_diff=discrepancy,ref_diff=referr,
                  mae=float(abs(a-full).mean()),maxerr=float(abs(a-full).max())))
    np.savez(OUT/(p+".npz"),**raw)
    save(p+".json",dict(product=p,ids=lowcfg["ids"][:n],refs=lowcfg["refs"][:8]))
    print(p,n,max(x["selected_diff"] for x in checks),max(x["ref_diff"] for x in checks),flush=True)
    return checks


@torch.inference_mode()
def main():
    asset,lo,hi=parents()[:3]
    batch=sys.argv[1]
    probe="probe" in sys.argv
    chosen=tuple(dict.fromkeys((FULL,*SETS[batch])))
    prepare(784)
    net=Small(asset)
    prior=parents()[3] if any(isinstance(s,Shared) for s in chosen) else None
    tap=Tap(net,read(prior)["depth"]) if prior else None
    programs={s:(Inside if isinstance(s,Shared) else Compressed)(net,s) for s in chosen}
    rows=[]
    for p in (P[:1] if probe else P):
        rows.extend(collect(p,programs,lo,hi,probe,prior,tap))
    table("by.csv",rows)
    save("summary.json",dict(asset=asset,lo=lo,hi=hi,batch=batch,probe=probe,proposal=prior,
          specs={s.key:asdict(s) for s in chosen},size=784,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          native_values=sum(r["count"]*3136 for r in rows if r["spec"]==FULL.key),
          selection_diff=sum(int(r["selected_diff"]+r["ref_diff"]) for r in rows),
          ref_priority="leave one out, donor uses own support map"))


if __name__=="__main__":
    main()
