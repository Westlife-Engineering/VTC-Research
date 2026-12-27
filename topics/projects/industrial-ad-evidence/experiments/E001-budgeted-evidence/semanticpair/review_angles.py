"""C16e. Within-product direction permutations, early positives only."""
import numpy as np
from common import expired,read_jsonl,parent_file,save,OUT
from scorecard import parents,read,table
from evidence.verify import groups,mask_pixels
from semanticpair.review_local import delta2
from semanticpair.review_mix import A
from semanticpair.score_box import P
from mapfusion.area import pixel_set

R=4096


def geometry(r):
    ids=np.array(r["raw"])
    d=delta2(ids[2:],20)-delta2(ids[0],20)
    normalized=d/np.linalg.norm(d,axis=1,keepdims=True)
    top=r["index"]["top"]
    return normalized,d[top],np.array(r["shift"][0]),top


def main():
    job=parents()[0]
    records=read_jsonl(parent_file(job,"local.jsonl"))
    n=len(records)
    geom=[geometry(r) for r in records]
    pools=np.array([r["product"]+str(r["far"]) for r in records])
    rnd=np.random.default_rng(16165)
    perm=np.zeros((R+1,n),int)
    perm[0]=np.arange(n)
    for key in np.unique(pools):
        ix=np.flatnonzero(pools==key)
        perm[1:,ix]=ix[np.argsort(rnd.random((R,len(ix))),axis=1)]
    methods=("ray","top","mix")
    action=np.empty((n,R+1,3),np.int16)
    for i,(dirs,top_dir,shift,k) in enumerate(geom):
        for j in (0,1):
            src=np.stack([v[2-j] for v in geom])[perm[:,i]]
            select=(src@dirs.T).argmax(1)
            select[np.all(src==0,axis=1)]=k
            assert select[0]==records[i]["index"][methods[j]]
            action[i,:,j]=select
        action[i,:,2]=action[i,:,0 if records[i]["far"] else 1]
    np.savez_compressed(OUT/"actions.npz",actions=action,indices=perm,ids=[r["id"] for r in records])
    # Only now join masks. The donor never contributes a location or pixel.
    items={r["id"]:r for p in P for r in groups(p)[0][16:]}
    values=[];parts=[]
    for i,r in enumerate(records):
        expired()
        row=items[r["id"]]
        if not row["label"] or not row["tiny"]:
            continue
        y,x=mask_pixels(row["mask_path"],row["mask_sha256"])
        mask=y*1024+x
        counts=np.array([np.isin(pixel_set([r["first"],b],300,A),mask,assume_unique=True).sum() for b in r["adjacent"]])
        a=counts[action[i]]
        values.append(np.stack([2*a>=len(mask),a/len(mask),a>0],axis=-1))
        parts.append("far" if r["far"] else "near")
    v=np.array(values)
    assert v.shape==(108,R+1,3,3)
    output=[]
    for group in ("far","near","all"):
        ix=np.flatnonzero(np.ones(len(parts),bool) if group=="all" else np.array(parts)==group)
        for j,method in enumerate(methods):
            for d,metric in enumerate(("half","cover","hit")):
                total=v[ix,:,j,d].sum(0)
                if metric=="cover":
                    total/=len(ix)
                dist=total[1:]
                output.append(dict(group=group,n=len(ix),method=method,metric=metric,observed=total[0],
                    null=dist.mean(),lo=np.percentile(dist,2.5),hi=np.percentile(dist,97.5),
                    atleast=(dist>=total[0]-1.e-12).sum()))
    table("angle.csv",output)
    save("summary.json",dict(source=job,draws=R,n=n,seed=16165))

if __name__=="__main__":
    main()
