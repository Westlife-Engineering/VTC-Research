"""FOV1b. Score all registered center/whole observations and threshold crossings."""
import numpy as np
from common import OUT,expired,save
from contrast.score import P
from evidence.policy import standard
from fieldview.encode import HIGH,WIDE,TAP
from fieldview.projection import mask,choose,inputs,fields,get
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize,gate,cutoff_law,formula
from smalltower.view_quality import BASE

RATES = ("m14","roc05","roc05_all","auc_all","m14_hit","m14_end","cover","delta","joint_delta")
EDGES = (("scale","native.crop"),("scale","filtered.crop"),("native.crop","filtered.crop"),
         ("native.crop","native.position"),("filtered.crop","filtered.position"),
         ("native.position","native.center_inner"),("filtered.position","filtered.center_inner"),
         ("native.center_inner","native.center_whole"),("filtered.center_inner","filtered.center_whole"),
         ("native.center_whole","native.wide_whole"),("filtered.center_whole","filtered.wide_whole"),
         ("native.wide_inner","native.wide_whole"),("filtered.wide_inner","filtered.wide_whole"),
         ("scale","native.wide_whole"),("scale","filtered.wide_whole"),
         ("native.center_inner","filtered.center_inner"),("native.wide_whole","filtered.wide_whole"))


def evaluate(rows,g,tiny,x,y,front,back,eligible,inside,policy):
    use = policy=="r15"
    s = formula(x,y,policy) if use else y
    d,a,b,m = summarize(s,g,rows)
    t = d["cut"]
    asked = gate(x,t,policy) if use else np.ones(len(s),bool)
    assert np.array_equal(np.where(asked,s,x)>t,a)
    opened = asked[tiny]
    last = np.where(opened,back[0],front[0])
    coverage = np.where(opened,back[1],front[1])
    cuts,pm = cutoff_law(s[g["neg"]])
    ask = gate(x[tiny],cuts[:,None],policy) if use else np.ones((len(cuts),len(tiny)),bool)
    flag = s[tiny]>cuts[:,None]
    joint = pm@(flag & np.where(ask,back[0],front[0]))
    np.testing.assert_allclose(pm@flag,m,atol=1.e-13)
    outside = ~inside
    d.update(read_high=asked[16:len(rows)].sum(),normal_high=asked[g["neg"]].sum(),tiny_high=opened.sum(),
             hit=last.sum(),hit_alert=(last & a[tiny]).sum(),m14_hit=joint.mean(),cover=coverage.mean(),
             end_hit=back[0].sum(),m14_end=(m*back[0]).mean(),eligible=eligible.sum(),
             outside_total=outside.sum(),outside_alarm=(a[tiny]&outside).sum(),outside_hit=(last&outside).sum(),
             inside_m_sum=m[inside].sum(),outside_m_sum=m[outside].sum(),opened_outside=(opened&outside).sum())
    return d,dict(score=s,ask=asked,flag=a,hit=last,end=back[0],m=m,beats=b,joint=joint)


def metrics(count,ix,total,tiny):
    nums = get(count,ix[tiny]).sum(1)
    return nums>0,nums/total


def compare(g,tiny,u,v):
    neg = g["neg"]
    shared = alerts(u["beats"] & v["beats"],14)
    row = dict(delta=(v["m"]-u["m"]).mean(),rank_up=(v["m"]-shared).sum(),
       rank_down=(u["m"]-shared).sum(),joint_delta=(v["joint"]-u["joint"]).mean(),
       rescue=(~u["flag"][tiny]&v["flag"][tiny]).sum(),lost=(u["flag"][tiny]&~v["flag"][tiny]).sum(),
       added=(~u["flag"][neg]&v["flag"][neg]).sum(),cleared=(u["flag"][neg]&~v["flag"][neg]).sum(),
       hit_plus=(~u["hit"]&v["hit"]).sum(),hit_minus=(u["hit"]&~v["hit"]).sum(),
       end_plus=(~u["end"]&v["end"]).sum(),end_minus=(u["end"]&~v["end"]).sum())
    return row


def product(run,p,baseline):
    rows,h,g,ids,low,data = inputs(run,p)
    old = read(baseline,p+".json")
    assert ids==old["ids"]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    positives = [rows[i] for i in tiny]
    masks = {(span,n):mask(positives,span,n) for span,n in ((1024,20),(1024,56),(HIGH,56),(WIDE,72))}
    total = masks[1024,56].sum(1)
    assert (total>0).all() and np.array_equal(total,masks[1024,20].sum(1))
    center = masks[HIGH,56].sum(1)
    wide = masks[WIDE,72].sum(1)
    assert np.all((center<=wide)&(wide<=total))
    people = dict(product=p,tiny=len(tiny),complete=(center==total).sum(),partial=((center>0)&(center<total)).sum(),
                  excluded=(center==0).sum(),excluded_wide=(wide==0).sum(),
                  mass_center=(center/total).mean(),mass_wide=(wide/total).mean())
    start = choose(low,1024,20,"g2")
    x = standard(start.score)
    front = metrics(masks[1024,20],start.positions,total,tiny)
    raw = dict(first=x,first_ix=start.positions,tiny=tiny,pixels=total,pixels_center=center,pixels_wide=wide)
    by,edges = [],[]
    for level in TAP:
        states = {}
        for field,span,n,maps in fields(data,level):
            expired()
            for mode in ("g2","physical"):
                peak = choose(maps,span,n,mode)
                y = standard(peak.score)
                back = metrics(masks[span,n],peak.positions,total,tiny)
                name = f"{field}.{level}.{mode}"
                raw[name+".ix"] = peak.positions
                raw[name+".raw"] = peak.score
                for policy in ("single","r15"):
                    d,v = evaluate(rows,g,tiny,x,y,front,back,masks[span,n].sum(1)>0,center>0,policy)
                    key = name+"."+policy
                    if key=="scale.12.physical.r15":
                        assert np.array_equal(v["score"],old["records"][BASE]["scores"])
                        assert np.flatnonzero(v["ask"]).tolist()==old["records"][BASE]["call"]
                        assert v["hit"].tolist()==old["records"][BASE]["pos_hits"]
                    states[field,mode,policy] = v
                    for k in ("score","ask","hit","joint"):
                        raw[key+"."+k] = v[k]
                    by.append(dict(product=p,arm=key,field=field,level=level,mode=mode,policy=policy,**d))
        for source,target in EDGES:
            for mode in ("g2","physical"):
                for policy in ("single","r15"):
                    d = compare(g,tiny,states[source,mode,policy],states[target,mode,policy])
                    key = f"{source}~{target}.{level}.{mode}.{policy}"
                    edges.append(dict(product=p,arm=key,source=source,target=target,level=level,mode=mode,policy=policy,**d))
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=ids,source=run))
    return by,edges,people


def macro(data,keys):
    out = []
    for name in dict.fromkeys(r["arm"] for r in data):
        rows = [r for r in data if r["arm"]==name]
        assert [r["product"] for r in rows]==list(P)
        d = dict(arm=name,**{k:rows[0][k] for k in keys})
        for k in rows[0]:
            if k in (*keys,"product","arm","cut"):
                continue
            v = np.array([r[k] for r in rows])
            d[k] = v.mean() if k in RATES else v.sum()
            if k in ("delta","joint_delta"):
                vals = (v.sum()-v)/5
                d[k+"_lo"],d[k+"_hi"] = vals.min(),vals.max()
                d[k+"_better"] = (v>1.e-12).sum()
        out.append(d)
    return out


def main():
    baseline = parents()[0]
    index = {read(j)["product"]:j for j in parents()[1:7]}
    by,edges,people = [],[],[]
    for p in P:
        a,b,c = product(index[p],p,baseline)
        by+=a
        edges+=b
        people.append(c)
    agg = macro(by,("field","level","mode","policy"))
    links = macro(edges,("source","target","level","mode","policy"))
    for k,a in (("by",by),("macro",agg),("product_effects",edges),("effects",links),("coverage",people)):
        table(k+".csv",a)
    dump_metrics([metric("FOV1","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in agg])
    save("summary.json",dict(index=index,baseline=baseline,arms=len(agg),length=len(by),effects=len(links),
        coordinates="14px patch centers in crop, projected pixel centers in resize. Physical exclusion >32 source pixels.",
        masks="Read after all predictions. No exclusion for lost pixels. Center coverage considered at span 784.",
        scores="One image score standardized on 16 trainfit. Alternatively combine with the exact DINO12b 280 head.",
        costs="No timing here. position is a packed diagnostic. Center after wide encoding pays for full context."))


if __name__=="__main__":
    main()
