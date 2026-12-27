"""D46a. Compare identical towers in geometry, image scores and joint decisions."""
import csv
import numpy as np
from common import OUT, parent_file, save
from contrast.score import P
from evidence.verify import groups, mask_cells
from reexpand.evaluate import observe, reduce
from reexpand.rank import cell
from reexpand.stage import Route
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents, read, table, metric, dump_metrics
from smalltower.pairs import summarize
from structuretest.policies import selections


def retention(kept,ix,ids):
    return np.take_along_axis(kept[ids],cell(ix[ids].astype(int)),axis=1).all(1)


def scores(f,k,rows,g,t):
    s=f[k+".s"]
    info,flags,beats,m=summarize(s,g,rows)
    half=f[k+".quality"][t-16,1,1,1]
    return dict(s=s,ix=f[k+".ix"],info=info,flags=flags,beats=beats,m=m,
                half=half,coupled=m*half,win=s[g["ix"]]>s[len(rows):])


def diagnose(p,job,reference):
    rows,h,g,refs=groups(p)
    t=g["pos"][g["tiny"][g["pos"]]]
    dev=np.arange(16,len(rows))
    neg=g["neg"]
    mask=mask_cells([rows[i] for i in t],28)
    sizes=mask.sum(1)
    assert len(t)>1
    cfg=read(job)
    k=cfg["k"]
    base=Route(784,12,3,12,k).name
    out=[]
    with np.load(parent_file(job,p+".npz")) as src, np.load(OUT/(p+".npz")) as f, \
         np.load(parent_file(reference,p+".npz")) as z:
        for name in [base,"s784.b12"]:
            for key in ("s","ix","point","quality"):
                np.testing.assert_array_equal(z[name+"."+key],f[name+"."+key])
        fixed=f["s784.b12.ix"]
        a=scores(f,base,rows,g,t)
        akeep=selections(src[base+".kept"],k)
        amass=(akeep[t]*mask).sum(1)
        for name,r in cfg["routes"].items():
            b=scores(f,name,rows,g,t)
            keep=selections(src[name+".kept"],k)
            avg=(keep[dev]&akeep[dev]).sum(1).mean()/k
            shared=alerts(a["beats"]&b["beats"],14)
            # All possible assignments to different tiny instances within product.
            pairs=mask@keep[t].T
            mass=pairs.diagonal()
            null=(pairs.sum(1)-mass)/(len(t)-1)
            gt=(mass/sizes).mean()
            diff=a["coupled"]-b["coupled"]
            same=shared*(a["half"]-b["half"])
            alarm=(a["m"]-shared)*a["half"]-(b["m"]-shared)*b["half"]
            np.testing.assert_allclose(same+alarm,diff,rtol=0,atol=1.e-14)
            d=dict(arm=name,signal=r["signal"],k=k,product=p,tiny=len(t),neg=len(neg),dev=len(dev),
                priority_overlap=avg,mask_any=(mass>0).sum(),mask_half=(mass*2>=sizes).sum(),
                mask_full=(mass==sizes).sum(),mask_avg=gt,mask_null=(null/sizes).mean(),
                shared_mask=(((keep[t]&akeep[t])*mask).sum(1)/sizes).mean(),
                native_both=retention(keep,fixed,dev).sum(),native_tiny=retention(keep,fixed,t).sum(),
                native_neg=retention(keep,fixed,neg).sum(),own_tiny=retention(keep,b["ix"],t).sum(),
                same_tiny=(fixed[t]==b["ix"][t]).all(1).sum(),same_dev=(fixed[dev]==b["ix"][dev]).all(1).sum(),
                same_set_tiny=(np.sort(fixed[t],1)==np.sort(b["ix"][t],1)).all(1).sum(),
                m14_gain=(a["m"]-shared).mean(),m14_loss=(b["m"]-shared).mean(),
                m14_diff=a["info"]["m14"]-b["info"]["m14"],m14_half_diff=diff.mean(),
                m14_common=same.mean(),m14_unilateral=alarm.mean(),
                m14_own_joint=b["coupled"].mean(),m14_own=b["info"]["m14"])
            tests={"micro":(a["flags"][t],b["flags"][t]),"fp":(a["flags"][neg],b["flags"][neg]),
                   "g02":(a["win"],b["win"]),"half":(a["flags"][t]&(a["half"]>0),b["flags"][t]&(b["half"]>0))}
            for key,(first,last) in tests.items():
                d[key+"_gain"]=(first&~last).sum()
                d[key+"_loss"]=(last&~first).sum()
            out.append(d)
            for region,idx in [("both",(amass>0)&(mass>0)),("alignedOnly",(amass>0)&(mass==0)),
                       ("otherOnly",(amass==0)&(mass>0)),("neither",(amass==0)&(mass==0))]:
                d[region+"_n"]=idx.sum()
                d[region+"_raw"]=(a["half"]-b["half"])[idx].sum()
                d[region+"_contribution"]=diff[idx].sum()/len(t)
    return out


def near(rows):
    result=[]
    for name in dict.fromkeys(r["arm"] for r in rows):
        data=[r for r in rows if r["arm"]==name]
        assert [r["product"] for r in data]==list(P)
        d=dict(arm=name,signal=data[0]["signal"],k=data[0]["k"])
        for key in data[0]:
            if key in d or key=="product":
                continue
            vals=np.asarray([r[key] for r in data])
            mean=key.startswith("m14") or key.endswith("_contribution") or key in {
                "priority_overlap","mask_avg","mask_null","shared_mask"}
            d[key]=vals.mean() if mean else vals.sum()
            if key in ("m14_diff","m14_half_diff"):
                d[key+"_pos"]=(vals>1.e-12).sum()
                d[key+"_min5"]=(vals.sum()-vals.max())/5
                d[key+"_max5"]=(vals.sum()-vals.min())/5
        result.append(d)
    return result


def main():
    job,fixed,ref=parents()[:3]
    cfg=read(job)
    assert read(fixed)["batch"]=="fixed"
    engine=Review()
    by=[]; paired=[]
    for p in P:
        by+=observe([fixed,job],p,cfg["fit"],engine)
        paired+=diagnose(p,job,ref)
    macro=reduce(by)
    compare=near(paired)
    with parent_file(ref,"macro.csv").open() as stream:
        check={r["arm"]:r for r in csv.DictReader(stream)}
    for d in macro:
        if d["signal"]=="aligned":
            expected=check[d["arm"]]
            for key in ("m14","fp","micro","win","m14_half2048","half2048","m14_cover512"):
                assert float(expected[key])==d[key]
    for d in compare:
        old=next(r for r in macro if r["arm"]==d["arm"]+".inverse")
        assert old["m14_half2048"]==d["m14_own_joint"]
    table("by.csv",by)
    table("macro.csv",macro)
    table("paired.csv",paired)
    table("allocation.csv",compare)
    if "strata" in cfg:
        from structuretest.effects import report,sensitivity
        report(by,paired)
        sensitivity(by)
    for shape in ("circle","inverse"):
        table(shape+".csv",[d for d in macro if d["shape"]==shape])
    dump_metrics([metric("DINO46b" if "strata" in cfg else "DINO46a","six-dev",d["arm"],"m14_half",d["m14_half2048"],"ratio","macro.csv")
                  for d in macro if d["shape"]=="inverse"])
    save("summary.json",dict(job=job,reference=ref,fixed=fixed,fit=cfg["fit"],engine=engine.meta,
        k=cfg["k"],n_arms=len(compare),joint="inverse 2048, half, same 14 per product, common plus unilateral",
        metric="allocation.csv differences are aligned minus named alternative. macro.csv deltas vs dense 784.",
        null="all other tiny proposals within product, assigned to each tiny mask. Descriptive, no replication.",
        control="exact scores, peaks, center, quality vs original aligned and 784 full, and aggregate checks"))


if __name__=="__main__":
    main()
