"""DINO61a. A forward-only cursor, then separate static and mask audits."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from scorecard import parents,read
from seekprefix.plan import K,CUT,ORDER,append

STEPS=(64,32,256)
TARGET=(1,8,32)
POLICIES=ORDER+("location","blockstart")
MISS=K+1


def disk(center):
    y,x=divmod(int(center),1024)
    u=np.arange(max(y-64,0),min(y+65,1024))[:,None]
    v=np.arange(max(x-64,0),min(x+65,1024))[None,:]
    ids=(u*1024+v).ravel()
    d=((u-y)**2+(v-x)**2).ravel()
    keep=d<=64**2
    ids,d=ids[keep],d[keep]
    assert len(ids)>=K
    return ids[np.lexsort((ids,d))[:K]]


def simulate(ids,visible,block,target,feedback):
    observed=0
    mark=-1
    for j in range(0,K,block):
        stop=j+block
        chunk=ids[j:stop]
        # Only the observer sees the answers in the current block.
        hit=visible[chunk]
        observed+=int(hit.sum())
        if observed>=target:
            return stop,mark
        if feedback and observed and mark<0 and stop<K:
            mark=stop
            anchor=chunk[int(hit.argmax()) if feedback=="location" else 0]
            ids=append(ids[:stop],disk(anchor))
    return MISS,mark


def main():
    job=parents()[0]
    cfg=read(job);info=read(job,"ids.json")
    assert tuple(cfg["orders"])==ORDER
    with np.load(parent_file(job,"plans.npz")) as f:
        plans=f["pixels"]
    rows={v["id"]:v for p in P for v in groups(p)[0][16:]}
    assert set(rows)=={v["id"] for v in info} and len(rows)==len(info)==506
    pos=[];tiny=[];area=[]
    reached=np.full((len(rows),len(STEPS),len(TARGET),len(POLICIES)),MISS,dtype=np.int16)
    mark=np.full((len(rows),len(STEPS),len(TARGET)),-1,dtype=np.int16)
    totals=np.zeros((len(rows),len(ORDER)),np.int32)
    audited=0
    for i,service in enumerate(info):
        expired()
        r=rows[service["id"]]
        assert r["product"]==service["product"] and r["role"]=="dev"
        visible=np.zeros(1024**2,bool)
        pos.append(bool(r["label"]));tiny.append(bool(r["tiny"]))
        if pos[-1]:
            y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
            mask=(y*1024+x).astype(np.int64)
            assert len(mask)==r["mask_pixels"]>0
            visible[mask]=True
        else:
            mask=np.empty(0,dtype=np.int64)
        area.append(len(mask))
        if not service["flag"]:
            assert (plans[i]==-1).all()
            continue
        for a,name in enumerate(POLICIES):
            seq=plans[i,a if name in ORDER else 0]
            for b,step in enumerate(STEPS):
                for t,goal in enumerate(TARGET):
                    k,m=simulate(seq,visible,step,goal,name if name not in ORDER else None)
                    reached[i,b,t,a]=k
                    if name=="location":
                        mark[i,b,t]=m
                    if name=="blockstart":
                        assert mark[i,b,t]==m
            # Independent post-hoc audit, never fed back into simulate().
            if name in ORDER:
                ranks=np.flatnonzero(np.isin(seq,mask,assume_unique=True))
                totals[i,a]=len(ranks)
                for t,goal in enumerate(TARGET):
                    for b,step in enumerate(STEPS):
                        first=MISS if len(ranks)<goal else (ranks[goal-1]//step+1)*step
                        assert reached[i,b,t,a]==first
                        audited+=1
        assert (reached[i,:,0,-2:]==reached[i,:,0,:1]).all()
        assert (reached[i,:,:,:1]<=CUT).tolist()==(reached[i,:,:,9:10]<=CUT).tolist()
    pos,tiny,area=np.array(pos),np.array(tiny),np.array(area)
    assert pos.sum()==275 and tiny.sum()==213
    assert np.sum(tiny[:,None] & (2*totals[:,:3]>=area[:,None]),axis=0).tolist()==[117,128,128]
    assert np.sum(tiny[:,None] & (totals[:,:3]>0),axis=0).tolist()==[151,152,151]
    assert (totals[:,3:7]==totals[:,:1]).all()
    assert audited==237*len(STEPS)*len(TARGET)*len(ORDER)
    np.savez_compressed(OUT/"observed.npz",pos=pos,tiny=tiny,area=area,reached=reached,mark=mark,totals=totals)
    save("summary.json",dict(plan=job,inputs=parents(),items=len(pos),steps=STEPS,target=TARGET,
                             policies=POLICIES,audited=audited,alerts=237))


if __name__=="__main__":
    main()
