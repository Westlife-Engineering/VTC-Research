"""C16d. Only replace the second low point. No changes to either peak score."""
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,save
from scorecard import read,parents,table
from semanticpair.score_box import P
from semanticpair.review_mix import combine,order,center
from evidence.verify import groups,mask_pixels

METHODS=("nearest","q3","back3")


def score(r,info):
    a=r["first"]
    y,x=mask_pixels(info["mask_path"],info["mask_sha256"])
    mask=y*1024+x
    left=center(a,300),order(a,300)
    cache={}
    def get(b):
        if b not in cache:
            rows,_=combine(left,(center(b,300),order(b,300)))
            z=np.stack([rows[k] for k in METHODS])
            c=np.isin(z,mask).sum(1)
            cache[b]=np.stack([c/len(y),2*c>=len(y),c>0,2*c>len(y)],axis=-1)
        return cache[b]
    results={k:get(v) for k,v in r["options"].items()}
    q=np.stack([get(b) for b in r["adjacent"]])
    results.update(uniform=q.mean(0),oracle=q.max(0),worst=q.min(0))
    return results


def main():
    job,prior=parents()[:2]
    reports={v["id"]:v for v in read_jsonl(parent_file(job,"local.jsonl"))}
    assert len(reports)==168
    items=[];prod={}
    with np.load(parent_file(prior,"hits.npz")) as f:
        ids=list(f["ids"])
        hits=f["hits"]
        area=f["size"]
        assert list(f["states"][:2])==["LL","HH"]
        ctrl=hits[:,:,0]
        old=np.stack([ctrl/area[:,None],2*ctrl>=area[:,None],ctrl>0,2*ctrl>area[:,None]],axis=-1)
        far=f["far"];early=f["early"]
    for p in P:
        for r in groups(p)[0][16:]:
            expired()
            prod[r["id"]]=p
            if r["id"] not in reports:
                continue
            q=reports.pop(r["id"])
            if not (r["tiny"] and r["label"]):
                continue
            i=ids.index(r["id"])
            assert early[i] and q["far"]==bool(far[i])
            results=score(q,r)
            assert np.array_equal(results["old"][0],old[i,0])
            items.append((i,results))
    assert not reports and len(items)==108
    assert [i for i,_ in items]==np.flatnonzero(early).tolist()
    base=np.where(early[:,None],old[:,0],old[:,1])
    high=old[:,1]
    saved=far&(base[:,1]==0)&(high[:,1]==1)
    assert saved.sum()==14 and base[:,1].sum()==98
    arms=list(items[0][1])
    panel=[];by=[]
    stats=np.array([[r[k] for k in arms] for _,r in items])
    np.savez_compressed(OUT/"local.npz",ids=ids,arms=arms,stats=stats,allocations=METHODS,
                 base=base,high=high,early=early,far=far,saved=saved)
    for j,k in enumerate(arms):
        for l,allocation in enumerate(METHODS):
            proposed=base.copy()
            proposed[early]=stats[:,j,l]
            for stage,sub in (("far",far),("near",early&~far),("all",early)):
                value=np.where(sub[:,None],proposed,base)
                part=dict(arm=k,allocation=allocation,where=stage,n=int(sub.sum()))
                half=value[:,1]-base[:,1]
                hit=value[:,2]-base[:,2]
                panel.append(dict(**part,half=value[:,1].sum(),cover=value[:,0].sum()/213,strict=value[:,3].sum(),
                    hit=value[:,2].sum(),up=half.clip(0).sum(),down=(-half).clip(0).sum(),
                    hit_up=hit.clip(0).sum(),hit_down=(-hit).clip(0).sum(),saved=value[saved,1].sum(),
                    local_half=value[sub,1].sum(),local_cover=value[sub,0].mean()))
                if stage=="far":
                    for p in P:
                        ix=far&np.array([prod[u]==p for u in ids])
                        by.append(dict(**part,product=p,tiny=ix.sum(),up=half[ix].clip(0).sum(),
                            loss=(-half[ix]).clip(0).sum(),net=half[ix].sum(),cover_gain=(value[ix,0]-base[ix,0]).sum()))
    table("local.csv",panel)
    table("by.csv",by)
    save("summary.json",dict(job=job,prior=prior,n=108,far=int(far.sum()),methods=METHODS,arms=arms,
        note="Total among 213 tiny incl. 53 unalerted counted as zero. Oracle/worst post hoc coordinatewise limits only."))
if __name__=="__main__":
    main()
