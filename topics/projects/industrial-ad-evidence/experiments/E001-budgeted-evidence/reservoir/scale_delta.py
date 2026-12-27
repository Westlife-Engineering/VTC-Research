"""DINO29g2. Exact within-item decomposition. Hardware-free diagnostic, no deployment decisions."""
import csv
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from reservoir.scale_area import AREAS,VARS,BLOCKS
from scorecard import parents,read,table,metric,dump_metrics


def decompose(a,b,old,new,left,right):
    """a,b are the two sets selected for early reporting, old/new at 280, left/right at 392."""
    a,b,old,new,left,right=[np.asarray(x,float) for x in (a,b,old,new,left,right)]
    d,e=new-old,right-left
    # Average the two valid orders of changing the cohort and both coordinates.
    u=.5*(a+b)
    v=.5*(d+e)
    total=a*d-b*e
    cohort=(a-b)*v
    base=u*(left-old)
    final=u*(new-right)
    np.testing.assert_allclose(cohort+base+final,total,atol=1.e-12)
    common=a*b
    one=a*(1-b)*d
    two=b*(1-a)*e
    np.testing.assert_allclose(common*(left-old)+common*(new-right)+one-two,total,atol=1.e-12)
    return dict(low=a*d,mid=b*e,diff=total,cohort=cohort,base=base,final=final,
                common_base=common*(left-old),common_final=common*(new-right),low_only=one,mid_only=two)


def compare(job,block):
    data=[]
    for p in P:
        with np.load(parent_file(job,p+".npz")) as f:
            data.append({k:f[k] for k in f.files if k.endswith((".area",".early",".far")) or k in ("tiny","sizes")})
    d={k:np.concatenate([x[k] for x in data]) for k in data[0]}
    ix=np.concatenate([np.repeat(j,len(x["sizes"])) for j,x in enumerate(data)])
    a,b=d["280.early"],d["392.early"]
    assert len(a)==213 and np.all(d["sizes"]>0)
    total=[];product=[]
    arrays=dict(ix=ix,tiny=d["tiny"],a=a,b=b)
    for i,t in enumerate(AREAS):
        def fraction(s,m):
            return d[f"{s}.{m}.area"][:,i]/d["sizes"]
        for metric_name,fn in (("half",lambda z:z>=.5),("hit",lambda z:z>0),("coverage",lambda z:z)):
            old,new,left,right=[fn(fraction(s,m)) for s in (280,392) for m in ("VH","rayTop")]
            z=decompose(a,b,old,new,left,right)
            for p,mask in [("six",ix>=0)]+[(p,ix==j) for j,p in enumerate(P)]:
                common=a&b&mask
                v=dict(arm=f"{block}.{t}.{metric_name}",block=block,product=p,area=t,measure=metric_name,
                       n=mask.sum(),nlow=(mask&a).sum(),nmid=(mask&b).sum(),both=common.sum(),
                       **{k:x[mask].sum() for k,x in z.items()})
                for s in (280,392):
                    tag="L" if s==280 else "M"
                    for m in VARS:
                        v[tag+"_"+m]=fn(fraction(s,m))[common].sum()
                if p=="six":
                    total.append(v)
                elif t in (512,2048) and metric_name=="half":
                    product.append(v)
            if t in (512,2048) and metric_name=="half":
                for k,x in z.items():
                    arrays[str(t)+"."+k]=x
    np.savez_compressed(OUT/(block+".npz"),**arrays)
    return total,product


def main():
    runs=parents()[:len(BLOCKS)]
    sources={read(r)["block"]:r for r in runs}
    assert set(sources)==set(BLOCKS) and len({tuple(read(r)["source"]) for r in runs})==1
    rows=[];by=[]
    for block in BLOCKS:
        expired()
        s,p=compare(sources[block],block)
        rows+=s;by+=p
    pooled=[]
    for name,blocks in (("prior",BLOCKS[:1]),("other8",BLOCKS[1:8]),("n32",BLOCKS[8:9]),("n64",BLOCKS[-1:])):
        for s in [r for r in rows if r["block"]==blocks[0]]:
            subset=[v for v in rows if v["block"] in blocks and v["measure"]==s["measure"] and v["area"]==s["area"]]
            assert len(subset)==len(blocks)
            d=dict(arm=f"{name}.{s['area']}.{s['measure']}",group=name,blocks=len(blocks),area=s["area"],measure=s["measure"])
            for k in s:
                if k not in ("arm","block","product","area","measure"):
                    d[k]=np.mean([v[k] for v in subset])
            for k in ("low","mid","diff","base","final","cohort"):
                x=np.array([v[k] for v in subset])
                d[k+"_min"]=x.min()
                d[k+"_max"]=x.max()
            pooled.append(d)
    table("all.csv",rows)
    table("half.csv",[r for r in rows if r["area"] in (512,2048) and r["measure"]=="half"])
    table("by.csv",by)
    table("summary.csv",pooled)
    table("focus.csv",[r for r in pooled if r["area"] in (512,1045,2048,4014) and r["measure"]!="hit"])
    dump_metrics([metric("DINO29g2","six-dev",r["arm"],"benefit_gap",r["diff"],"count","half.csv")
                  for r in rows if r["area"] in (512,2048) and r["measure"]=="half"])
    save("summary.json",dict(source=sources,areas=AREAS,methods=VARS,
        summary="Per block count or summed fractional coverage. Group means over shared queries.",
        identity="low minus mid net gain = cohort + base + final. Positive base means 392 originally stronger.",
        support="Three fixed nested sizes plus seven disjoint 8-way replacements, same T16. All conditionally descriptive."))


if __name__=="__main__":
    main()
