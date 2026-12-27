"""D45c. Measure full donor alternatives for spatial overlap, sampled logits from four derangements."""
from collections import defaultdict
import csv
import numpy as np
from common import expired,save,parent_file
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import read,parents,table
from shiftlight.donor import indices
from shiftlight.drift import paired_distance
from shiftlight.geometry import locations
from shiftlight.score import load,lighting,auc
from transfergeometry.rectangle import Rectangle
from vten.maskaudit import masks


def run(p,d,ref,engine):
    cfg=read(ref)
    names=cfg["assignments"]
    k=cfg["k"]
    key=f"live{k}."
    _,rows=samples(p)
    assert read(ref,p+".json")["ids"]==[r["id"] for r in rows]
    with np.load(parent_file(ref,p+".npz")) as z:
        np.testing.assert_array_equal(z["donor"],indices(rows))
        reindex=z["donor"][:,16:]-16
        point=z["point"][:,16:]
        score=z["score"]
    np.testing.assert_array_equal(point[0],d[key+"point"])
    np.testing.assert_array_equal(score[0],d[key+"score"])
    h,w,budget=map(int,(d["height"],d["width"],d["k"]))
    take=d["take"]
    n=len(d["y"])
    matches=d["lights"][:,None]==d["lights"][None,:]
    prob=(matches&~np.eye(n,dtype=bool)).astype(float)/(len(take)-1)
    np.testing.assert_allclose(prob.sum(1),1.,atol=1.e-12,rtol=0)
    keep=d[key+"keep"].astype(float)
    other=prob@keep
    last=d["b12.ix"]
    cells=last//112*28+last%56//2
    rid=np.arange(n)
    retained=(keep[:,cells].all(-1).T).astype(float)
    assert retained.shape==(n,n)
    joint=(retained*prob).sum(1)
    agree=(keep*other).sum(1)/k
    cases=len(names)
    hits=np.zeros((cases,n,2),int)
    sizes=d["size"][:,0]
    dist=np.zeros((n,784))
    for i in np.flatnonzero(d["y"]):
        expired()
        ids=masks(rows[i+16])
        cy,cx=np.divmod(ids,w)
        a=(2*cy+1)*28//(2*h)*28+(2*cx+1)*28//(2*w)
        dist[i]=np.bincount(a,minlength=784)/len(ids)
        for j in range(cases):
            pair=point[j,i]
            if j and np.array_equal(pair,point[0,i]):
                hits[j,i]=hits[0,i]
            else:
                pix,_=locations(pair,840,h,w,budget,engine)
                hits[j,i]=np.isin(pix,ids).sum(1)
    np.testing.assert_array_equal(hits[0],d[key+"pixels"][:,:,0])
    ratio=hits/np.maximum(1,sizes)[None,:,None]
    tint=d["tiny"];y=d["y"]
    true=(keep*dist).sum(1)
    np.testing.assert_allclose(true,d[key+"fine"][:,0]/np.maximum(1,sizes),atol=1.e-12)
    truth=dict(fine=(other*dist).sum(1),overlap=agree,both=joint)
    spatial=[];out=[];details=[]
    t=score[:,:16].max(1)
    s=score[:,16:]
    t0=t[0]
    for j in range(cases):
        alt=reindex[j]
        flag=s[j]>t0;own=s[0]>t0
        ret=(keep[alt]*dist).sum(1)
        overlap=(keep*keep[alt]).sum(1)/k
        both=retained[rid,alt]
        travel=paired_distance(point[0],point[j],840,h,w)
        step=(s[j]-s[0])/score[0,:16].std()
        positions=dict(fine=ret,overlap=overlap,both=both,travel=travel,shift=step,
                       abs_shift=np.abs(step),changed=own!=flag,score_up=(step>0))
        for cond,pos in (("regular",take[:,:1]),("shifted",take[:,1:])):
            for group,ok in (("normal",~y),("all_positive",y),("tiny",tint),("larger",y&~tint)):
                ix=pos[ok[pos[:,0]]]
                assert len(ix)>0
                a=dict(product=p,k=k,condition=cond,group=group,n=len(ix))
                if not j:
                    spatial.append(dict(**a,donor="all_other",**{u:v[ix].mean() for u,v in truth.items()}))
                spatial.append(dict(**a,donor=names[j],**{u:v[ix].mean() for u,v in positions.items()}))
        for mode in ("frozen","refit"):
            passed=s[j]>(t0 if mode=="frozen" else t[j])
            for light,ix in lighting(d):
                for g,style in enumerate(("circle","inverse")):
                    def outcome(score,cov):
                        return dict(tp=score&y,fp=score&~y,micro=score&tint,
                                    cover=cov*tint,joint=cov*score*tint,
                                    pure=(cov>=.5)&tint,half=(cov>=.5)&score&tint)
                    original=outcome(own,ratio[0,:,g])
                    current=outcome(passed,ratio[j,:,g])
                    r=dict(product=p,k=k,donor=names[j],light=light,threshold=mode,shape=style,
                           n=len(ix),tiny=tint[ix].sum(),auc=auc(s[j,ix],y[ix],tint[ix]),
                           all_auc=auc(s[j,ix],y[ix],y[ix]),cut=t0 if mode=="frozen" else t[j])
                    for field,v in current.items():
                        r[field]=v[ix].sum()
                        if field in ("half","pure","micro","fp"):
                            r[field+"_own_only"]=(original[field][ix]&~v[ix]).sum()
                            r[field+"_donor_only"]=(~original[field][ix]&v[ix]).sum()
                    details.append(r)
    return names,spatial,details


def merged(items,keys,other=False):
    by=defaultdict(list)
    for r in items:
        tag={a:r[a] for a in keys}
        if "light" in r:
            tag["condition"]="regular" if r["light"]=="regular" else "shifted"
        unit=r["donor"] if r["donor"] in ("own","all_other") else "four"
        by[tuple(dict(**tag,donor=unit).items())].append(r)
        if r["donor"]!=unit:
            by[tuple(dict(**tag,donor=r["donor"]).items())].append(r)
    avg=[];groups=defaultdict(list)
    for key,v in by.items():
        tag=dict(key)
        r={u:np.mean([w[u] for w in v]) for u in v[0] if u not in tag and u!="light"}
        avg.append(dict(**tag,**r))
        groups[tuple((u,t) for u,t in key if u!="product")].append(r)
    out=[]
    for key,v in groups.items():
        assert len(v)==4
        n=sum(r["n"] for r in v)
        val=dict(n=n)
        for u in v[0]:
            if u in ("n","cut"):
                continue
            if other:
                val[u]=sum(x[u]*x["n"] for x in v)/n
            elif u in ("auc","all_auc"):
                val[u]=np.mean([x[u] for x in v])
            else:
                val[u]=sum(x[u] for x in v)/(35 if u in ("cover","joint") else 1.)
        out.append(dict(key,**val))
    return avg,out


def main():
    v03,geom,score,*refs=parents()[:5]
    assert read(score)['source']==geom
    assert v03==V03 and read(geom)["manifest"]==LOCK
    assert {read(r)["k"] for r in refs}=={98,392}
    assert all(read(r)["source"]==read(geom)["source"] for r in refs)
    engine=Rectangle(True)
    spots=[];metrics=[]
    for p in CATS:
        d=load(geom,p)
        for job in refs:
            names,u,v=run(p,d,job,engine)
            spots+=u;metrics+=v
            print(p,job,len(u),len(v),flush=True)
    by,summary=merged(metrics,("product","k","threshold","shape"))
    groups,where=merged(spots,("product","k","condition","group"),True)
    with parent_file(score,"summary.csv").open() as f:
        q={(a["arm"],a["shape"],a["condition"]):a for a in csv.DictReader(f)}
    for r in summary:
        if r["donor"]!="own":
            continue
        a=q["live"+str(r["k"]),r["shape"],r["condition"]]
        for u in ("tp","fp","pure","half","micro","cover","joint"):
            assert abs(float(a[u])-r[u])<1.e-10
        assert abs(float(a["macro_auc"])-r["auc"])<1.e-10
    for title,a in dict(donor=summary,spatial=where,donor_by=by,spatial_by=groups,donor_light=metrics).items():
        table(title+".csv",a)
    save("summary.json",dict(manifest=LOCK,source=geom,ref=refs,compiler=engine.meta,names=names,
        note="Current minus donor changes are paired on each item and then averaged over exposures and offsets."))


if __name__=="__main__":
    main()
