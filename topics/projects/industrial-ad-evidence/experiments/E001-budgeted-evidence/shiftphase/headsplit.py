"""D71a. Hold peak selection and decisions fixed. Reflect or remove VH offsets."""
from collections import defaultdict
import numpy as np
from common import parent_file,expired,save,OUT
from mapfusion.subpixel import move,SUB
from scorecard import parents,read,table
from shiftphase.design import MODES,SHIFTS,sources
from shiftphase.geometry import Ordered
from shiftphase.score import labels

SELECT=[0,1,2,3,4,5,6]

def xy(idx,n):
    return np.stack(np.divmod(idx,n),axis=-1)


def suite(z,mode,engine,dev,product):
    side=672 if mode=="672" else 784
    n=side//14*SUB
    tiny,pos,truth=labels(dev)
    gt=[truth[i][-1] for i in np.flatnonzero(tiny)]
    out=[];base={};store={}
    for j in SELECT:
        expired()
        _,_,step=SHIFTS[j]
        for cond in (("base",) if not j else ("Q","R","QR")):
            d=step if "Q" in cond else 0
            prefix=f"{j}.{cond}.fit."
            ix=z[prefix+"ix"][tiny]
            pt=z[prefix+"point"][tiny]
            grid=xy(ix,side//14)
            offset=xy(pt,n)-grid*SUB-SUB//2
            assert np.abs(offset).max()<=SUB//2
            alert=z[prefix+"micro"][tiny]
            for name,factor in (("zero",0),("VH",1),("reverse",-1)):
                where=move(ix,side//14,factor*offset)
                centers=(xy(where,n)+.5)*14/SUB
                centers[:,:,1]-=d
                panels=np.stack([engine(pair,side,"mirror",0,d) for pair in where])
                frac=np.array([np.isin(p,m,assume_unique=True).sum()/len(m) for p,m in zip(panels,gt,strict=True)])
                hit=frac>=.5
                joint=hit&alert
                if name=="VH":
                    np.testing.assert_array_equal(pt,where)
                    np.testing.assert_array_equal(hit,z[prefix+"pure"][tiny])
                    np.testing.assert_array_equal(joint,z[prefix+"half"][tiny])
                    np.testing.assert_array_equal(frac,z[prefix+"cover"][tiny])
                if not j:
                    base[name]=(grid,offset,centers,panels,hit,joint)
                g0,off0,c0,p0,h0,j0=base[name]
                stay=(grid==g0).all(-1)
                single=stay[:,0]
                both=stay.all(1)
                change=centers-c0
                norm=np.linalg.norm(change[:,0],axis=1)
                motion=factor*(offset[:,0,1]-off0[:,0,1])*14/SUB*np.sign(step)
                overlap=np.array([np.intersect1d(a,b,assume_unique=True).size for a,b in zip(panels,p0,strict=True)])/2048
                # Follow the nearest input cell(s) for this exact global shift. At half-patch either is valid.
                delta=(grid-g0)*14
                delta[:,:,1]-=d
                track=(np.abs(delta)<=7).all(-1)
                follow=track[:,0]
                track_pair=track.all(1)
                columns=dict(alert=alert,pure=hit,half=joint,miss32=norm>32*side/1024,overlap=overlap,
                    jp=(joint!=j0),gp=(h0!=hit),single=single,both=both,single_move=single*motion,
                    single_drift=single*norm,less=single&(norm<abs(d)-1.e-8),more=single&(norm>abs(d)+1.e-8),
                    both_half=both&joint,both_flip=both&(joint!=j0),both_overlap=both*overlap,
                    follow=follow,track_pair=track_pair,track_drift=follow*norm,
                    track_half=track_pair&joint,track_pure=track_pair&hit,track_overlap=track_pair*overlap,
                    gain=joint&~j0,loss=j0&~joint)
                out.append(dict(mode=mode,product=product,index=j,dx=step,arm=cond,head=name,
                                tiny=len(hit),**{k:v.sum() for k,v in columns.items()}))
                store.update({f"{j}.{cond}.{name}."+k:v for k,v in columns.items()})
    return out,store


def main():
    jobs={read(r)["mode"]:r for r in parents()[3:6]}
    assert set(jobs)==set(MODES)
    engine=Ordered()
    cases=[]
    for p,(rows,_) in sources(parents()[0]).items():
        for mode in MODES:
            job=jobs[mode]
            assert read(job,p+".json")["ids"]==[r["id"] for r in rows[16:]]
            assert read(job)["engine"]["source"]==engine.meta["source"]
            with np.load(parent_file(job,p+".npz")) as z:
                stats,raw=suite(z,mode,engine,rows[16:],p)
            cases.extend(stats)
            np.savez_compressed(OUT/(p+"."+mode+".npz"),**raw)
        print(p,len(cases),flush=True)
    table("by.csv",cases)
    grouped=defaultdict(list)
    for a in cases:
        grouped[a["mode"],abs(a["dx"]),a["arm"],a["head"]].append(a)
    whole=[]
    for (mode,d,cond,name),items in grouped.items():
        count=2 if d else 1
        assert len(items)==6*count
        v={k:sum(r[k] for r in items)/count for k in items[0] if k not in ("mode","product","index","dx","arm","head")}
        assert v["tiny"]==213
        avg={}
        for k,den in (("overlap","tiny"),("single_move","single"),("single_drift","single"),
                      ("both_overlap","both"),("track_drift","follow"),("track_overlap","track_pair")):
            avg[k+"_avg"]=v[k]/v[den] if v[den] else ""
        whole.append(dict(mode=mode,shift=d,arm=cond,head=name,**v,**avg))
    table("all.csv",whole)
    save("summary.json",dict(jobs=jobs,engine=engine.meta,rows=len(whole),verified=213*(1+3*(len(SELECT)-1))*len(MODES),
          scope="Fit T16. Norms in resized pixels. Conditional agreement does not imply a common physical target."))

if __name__=="__main__":
    main()
