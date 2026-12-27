"""C16b. Cross original-pixel area and report format at the same calls and alarm."""
import csv
import numpy as np
from common import OUT,expired,read_jsonl,parent_file,sha,save
from scorecard import read,parents,table
from semanticpair.review import AREAS,VIEWS,pixels
from semanticpair.score_box import touch,P
from evidence.verify import groups,mask_pixels

PLAIN=("one","twin","zero","first","turn","middle","safe","median","p25")
METHODS=(*PLAIN,"weight","point","contain","near_one","far_one","far_box","near_box")


def collect(source):
    data=read(source)
    job=data["job"]
    frozen={v["id"]:v for v in read_jsonl(parent_file(source,"predictions.jsonl"))}
    records=[]
    for p in P:
        rows,h,g,_=groups(p)
        assert [r["id"] for r in rows+h]==read(job,p+".json")["ids"]
        offset=0
        with np.load(parent_file(job,p+".areas.npz")) as control:
            for r in rows[16:]:
                expired()
                q=frozen.pop(r["id"])
                assert q["product"]==p and q["alert"]==bool(q["output"])
                tiny=bool(r["tiny"] and r["label"])
                vals=np.zeros((len(VIEWS),len(AREAS),len(METHODS)),int)
                size=1
                if tiny and q["alert"]:
                    xy=mask_pixels(r["mask_path"],r["mask_sha256"])
                    mask=1024*xy[0]+xy[1]
                    size=len(mask)
                    for i,tag in enumerate(VIEWS):
                        item=q["output"][tag]
                        points=pixels(item["centers"],item["n"])
                        assert item["sha"]=={k:sha(v.tobytes()) for k,v in points.items()}
                        cum={k:np.isin(v,mask,assume_unique=True).cumsum() for k,v in points.items()}
                        for j,area in enumerate(AREAS):
                            t=item["report"][str(area)]
                            rects=t["rects"]
                            ans=dict(zip(rects,touch(xy,np.array(list(rects.values()))),strict=True))
                            ans.update({k:v[area-1] for k,v in cum.items()})
                            assert set(ans)==set(PLAIN)
                            if area==2048:
                                for name,m in (("VH","twin"),("zero","zero")):
                                    assert control[tag+"."+name][offset,1]==ans[m]
                            ans.update(weight=ans[t["choose"]],point=ans[t["point"]],
                                contain=ans["safe"] if t["fit"] else ans["twin"])
                            # Crossed low arm; called images keep the frozen two-point baseline.
                            far=q["distance"]>100
                            for name,test in (("far",far),("near",not far)):
                                for typ,method in (("one","one"),("box","p25")):
                                    ans[name+"_"+typ]=ans[method] if i==0 and test else ans["twin"]
                            vals[i,j]=[ans[k] for k in METHODS]
                if tiny:
                    offset+=1
                records.append(dict(**q,tiny=tiny,touch=vals,size=size))
    assert not frozen and len(records)==506
    return records


def null_rate(p,eligible,take):
    prob=np.zeros(len(p))
    for name in P:
        ix=(p==name)&eligible
        if ix.any():
            prob[ix]=take[ix].mean()
    return prob


def main():
    source=parents()[0]
    data=collect(source)
    def col(k):
        return np.array([v[k] for v in data])
    p,early,need,far,alert,tiny=map(col,("product","early","required","far","alert","tiny"))
    assert tiny.sum()==213 and (tiny&alert).sum()==160 and far.sum()==53 and early.sum()==168
    hits=col("touch")
    size=col("size")
    np.savez_compressed(OUT/"counts.npz",ids=col("id"),products=p,early=early,far=far,need=need,tiny=tiny,
                        alert=alert,hits=hits,size=size,arms=METHODS,areas=AREAS,views=VIEWS)
    aggregate=[];by=[]
    for i,view in enumerate(VIEWS[1:],1):
        expired()
        for j,area in enumerate(AREAS):
            for k,arm in enumerate(METHODS):
                key=dict(area=area,view=view,arm=arm)
                l=hits[:,0,j,k]
                h=hits[:,i,j,k]
                outcomes={"cover":(l/size,h/size),"half":(2*l>=size,2*h>=size),
                          "strict":(2*l>size,2*h>size),"hit":(l>0,h>0)}
                for name,(a,b) in outcomes.items():
                    init=np.where(need,b,a)
                    assert not init[~alert].any()
                    delta=(b.astype(float)-a)*early
                    value=init+delta*far
                    expect=init+delta*null_rate(p,early,far)
                    micro=init+delta*null_rate(p,early&tiny,far)
                    total=init.sum()
                    out=dict(**key,outcome=name,n=tiny.sum(),start=total,far=value.sum(),
                         full=(init+delta).sum(),null=expect.sum(),conditional=micro.sum(),
                         net=(value-expect).sum(),within=(value-micro).sum())
                    for group,sel in (("apart",far),("near",early&~far)):
                        mask=sel&tiny
                        out.update({group+"_"+m:v for m,v in dict(n=mask.sum(),low=a[mask].sum(),
                            high=b[mask].sum(),up=delta[mask].clip(0).sum(),down=(-delta[mask]).clip(0).sum()).items()})
                    aggregate.append(out)
                    for product in P:
                        ids=p==product
                        by.append(dict(**key,outcome=name,product=product,early=(early&ids).sum(),far=(far&ids).sum(),
                             tiny=(ids&tiny).sum(),t_early=(early&tiny&ids).sum(),t_far=(far&tiny&ids).sum(),
                             start=init[ids].sum(),gain=(delta*far)[ids].sum(),net=(value-expect)[ids].sum(),
                             within=(value-micro)[ids].sum(),near=(delta*(~far))[ids].sum()))
    summary=read(source)
    with parent_file(summary["source"],"macro.csv").open() as f:
        ref=next(r for r in csv.DictReader(f) if r["arm"]=="VH.2048.far__100.0")
    for e in aggregate:
        if e["area"]==2048 and e["arm"]=="twin" and e["view"]=="shape50" and e["outcome"]!="strict":
            key={"hit":"joint"}.get(e["outcome"],e["outcome"])
            assert abs(e["far"]-float(ref[key]))<1.e-10 and abs(e["null"]-float(ref["null_"+key]))<1.e-10
    table("outcomes.csv",aggregate)
    table("products.csv",by)
    for r in aggregate:
        if r["outcome"]=="half" and r["view"]=="shape50":
            print(*(round(r[k],3) if k!="arm" else r[k] for k in
                      ("area","arm","start","far","full","null","conditional","apart_up","apart_down")))
    save("summary.json",dict(source=source,n=506,early=int(early.sum()),far=int(far.sum()),
         tiny_early=int((early&tiny).sum()),tiny_far=int((far&tiny).sum()),arms=METHODS,
         note="Raw sums among 213 tiny anomalies, zero off alarm. Base includes the same 156 required reads."))
if __name__=="__main__":
    main()
