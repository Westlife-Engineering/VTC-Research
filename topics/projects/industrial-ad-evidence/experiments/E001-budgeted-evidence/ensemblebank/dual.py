"""DINO40a2. Same support aggregation at both reads. Locations use the last executed stage."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from ensemblebank.field import SIDES,BLOCKS,aggregate
from scorecard import parents,table
from scale.score import alerts
from smalltower.pairs import summarize,formula,gate,online,cutoff_law
from subpatch.fixed import BUDGET

def per_product(job,p):
    rows,h,g,_=groups(p)
    data={}
    for side in SIDES:
        with np.load(parent_file(job,f"{p}.{side}.npz")) as f:
            assert f["ids"].tolist()==[r["id"] for r in rows+h]
            data[side]={k:f[k] for k in f.files if k.endswith((".score",".area"))}
            if side==SIDES[0]:
                tiny,sizes,refs=f["tiny"],f["sizes"],f["refs"]
            for k,v in dict(tiny=tiny,sizes=sizes,refs=refs).items():
                np.testing.assert_array_equal(f[k],v)
    assert len(refs)==64 and np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
    assert list(BUDGET)==[512,2048]
    pos,neg=g["pos"],g["neg"]
    by=[]
    decisions=dict(ids=[r["id"] for r in rows+h],tiny=tiny)
    for a in (280,392):
        for b in (588,784):
            lo,hi=data[a],data[b]
            for bank in BLOCKS:
                for key in lo:
                    if not key.startswith(bank+".") or not key.endswith(".score"):continue
                    expired()
                    _,arm,_=key.split(".")
                    x,y=lo[key],hi[key]
                    z=formula(x,y,"r15")
                    d,flag,beats,m=summarize(z,g,rows)
                    last=summarize(y,g,rows)
                    binary,calls=online(x,y,d["cut"],"r15")
                    np.testing.assert_array_equal(flag,binary)
                    t,w=cutoff_law(z[neg])
                    out,use=online(x,y,t[:,None],"r15")
                    np.testing.assert_array_equal(out,z[None,:]>t[:,None])
                    np.testing.assert_allclose(w@out[:,tiny],m)
                    normal=0.
                    for i in neg:
                        v,q=cutoff_law(z[neg[neg!=i]])
                        normal+=q@gate(x[i],v,"r15")
                    d.update(calls=calls[16:len(rows)].sum(),calls_n=calls[neg].sum(),
                             calls_tiny=calls[tiny].sum(),calls14_pos=(w@use[:,pos]).sum(),
                             calls14_neg=normal,calls14_tiny=(w@use[:,tiny]).sum(),
                             macro_win=d["win"]/len(h),ntiny=len(tiny),normal=len(neg))
                    def geom(name,col):
                        k=bank+"."+name+".area"
                        x0,y0=lo[k][:,col]/sizes,hi[k][:,col]/sizes
                        v=np.where(calls[tiny],y0,x0)
                        z0=np.where(use[:,tiny],y0,x0)
                        ok=flag[tiny]
                        return dict(hit=(v>0).sum(),joint=(ok&(v>0)).sum(),half=(ok&(v>=.5)).sum(),
                                    capture=(ok*v).mean(),macro_geo=v.mean(),
                                    m14_hit=(w@(out[:,tiny]&(z0>0))).mean(),
                                    m14_half=(w@(out[:,tiny]&(z0>=.5))).mean(),
                                    m14_cover=(w@(out[:,tiny]*z0)).mean())
                    for j,area in enumerate(BUDGET):
                        for k,v in geom(arm,j).items():d[k+str(area)]=v
                    frozen=geom("min",1)
                    d.update(m14_fixed=frozen["m14_cover"],fixed_half=frozen["half"])
                    if arm=="min":
                        ref,ans,rbeats,rm=d,flag,beats,m
                        assert d["m14_fixed"]==d["m14_cover2048"]
                    assert ref["cut"]==formula(lo[bank+".min.score"],hi[bank+".min.score"],"r15")[:16].max()
                    d.update(delta_m14=d["m14"]-ref["m14"],delta_roc=d["roc05"]-ref["roc05"],
                             delta_fixed=d["m14_fixed"]-ref["m14_cover2048"],
                             delta_cover=d["m14_cover2048"]-ref["m14_cover2048"],
                             delta_last=d["m14"]-last[0]["m14"],delta_win=d["macro_win"]-ref["macro_win"])
                    for k,f,q,s in (("base",ans,rbeats,rm),("last",*last[1:])):
                        shared=alerts(beats&q,14)
                        d.update({k+"_up14":(m-shared).sum(),k+"_down14":(s-shared).sum(),
                                  k+"_gain":(flag[tiny]&~f[tiny]).sum(),k+"_loss":(~flag[tiny]&f[tiny]).sum(),
                                  k+"_fpup":(flag[neg]&~f[neg]).sum(),k+"_fpdown":(~flag[neg]&f[neg]).sum()})
                    by.append(dict(lo=a,hi=b,bank=bank,arm=arm,product=p,**d))
                    decisions[f"{a}.{b}.{bank}.{arm}"]=np.stack([z,flag,calls],1)
    np.savez_compressed(OUT/(p+".npz"),**decisions)
    return by

def main():
    job=parents()[0]
    by=[d for p in P for d in per_product(job,p)]
    total=aggregate(by,("lo","hi","bank","arm"))
    table("by.csv",by);table("dual.csv",total)
    save("summary.json",dict(job=job,pairs=len(total),rule="r15",position="median of last executed stage. fixed uses same calls and min-map location.",
         scope="Full score only for G02/ordering/threshold. Calls are dev queries; 14 negatives exclude evaluated normal."))
if __name__=="__main__":main()
