"""D51a3. A symmetric placebo with one untouched focal cell, four opponents."""
import numpy as np
import torch
from common import expired, parent_file, save
from contrast.score import P
from fastpixels import prepare
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small
from subpatch.generate import generate
from susceptibility.design import population
from swapteacher.check import rows, effects, pool
from swapteacher.run import design, Teacher, DRAW


def test(run,p,engine,tower):
    cfg=read(run)
    refs,_,bases=population(p)
    assert [r["id"] for r in bases]==cfg["bases"] and cfg["product"]==p
    data=rows(run,"edits")
    saved={(int(d["index"]),d["arm"]):d for d in rows(run,"scores")}
    prior=np.load(parent_file(run,"priority.npy"))
    teach=Teacher(tower,refs,cfg["source"],p,engine)
    assert list(teach.norm)==cfg["norm"]
    _,sd,cut=teach.norm
    records=[];output=[]
    for i,row in enumerate(bases):
        im=load_rgb(row)
        clean=teach.prefix_of(im)
        for index in range(15*i,15*i+15):
            expired()
            entry=data[index]
            if int(entry["rank"])==0:
                continue
            site=int(entry["site"])
            j=index%3
            variant,label,px=list(generate(im,i,site))[j]
            assert label["digest"]==entry["digest"]
            parts=teach.prefix_of(variant)
            np.testing.assert_array_equal(prior[index],parts[2])
            plans,meta,mass=design(parts[2],px,np.random.default_rng([5101,P.index(p),i,site,j]))
            active=meta["rank"]<=98
            b=plans["aligned"]
            f=plans["placebo0"]
            focal=int(np.flatnonzero((b!=f)&(b==active)).item())
            assert not mass[focal]
            for k in range(DRAW):
                opp=int(np.flatnonzero((b!=plans["target"+str(k)])&(b!=active)).item())
                m=b.copy()
                m[[opp,focal]]=~m[[opp,focal]]
                assert m.sum()==98 and not mass[opp]
                if k==0:
                    np.testing.assert_array_equal(m,f)
                plans["placebo"+str(k)]=m
            work={k:v for k,v in plans.items() if k.startswith(("aligned","target","placebo"))}
            a=teach.apply(parts,work.values())
            c=teach.apply(clean,work.values())
            values={}
            for name,m in work.items():
                s,pair,pt,out=a[m.tobytes()]
                u=c[m.tobytes()][0]
                hits=int(np.isin(out,px,assume_unique=True).sum())
                cover=hits/len(px)
                if name not in ("placebo1","placebo2","placebo3"):
                    d=saved[index,name]
                    assert (s,u,hits)==(float(d["score"]),float(d["clean"]),int(d["hits"]))
                    assert [*pt,*pair]==[int(d[x]) for x in ("point1","point2","peak1","peak2")]
                values[name]=dict(margin=(s-cut)/sd,clean_margin=(u-cut)/sd,contrast=(s-u)/sd,
                      alert=int(s>cut),clean=int(u>cut),hit=int(hits>0),cover=cover,
                      half=int(cover>=.5),joint=int(cover>=.5 and s>cut))
                output.append(dict(product=p,index=index,arm=name,score=s,clean_score=u,hits=hits,
                                     placebo=focal,**meta,**values[name]))
            records.append(dict(product=p,base=i,shape=label["shape"],area=label["area"],
                    strength=label["strength"],values=values,**meta))
    assert len(records)==cfg["entered"]
    print(p,len(records),teach.count,flush=True)
    return records,output


@torch.inference_mode()
def main():
    jobs=parents()[:6]
    prepare(784)
    engine=Review()
    tower=Small(read(jobs[0])["asset"])
    records=[];data=[]
    for p,job in zip(P,jobs,strict=True):
        s,d=test(job,p,engine,tower)
        records+=s
        data+=d
    table("scores.csv",data)
    table("effect.csv",[r for key,sub in pool(records) for r in effects(sub,key)])
    save("summary.json",dict(jobs=jobs,n=len(records),engine=engine.meta,
        validation="all aligned, 4 target swaps and placebo0 scores, first and second coordinates exact",
        control="first untouched placebo focal held fixed for all four opponents within edit"))


if __name__=="__main__":
    main()
