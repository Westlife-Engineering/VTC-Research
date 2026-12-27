"""Independent post-readout audit. No model execution or image access."""
from math import comb
import csv
import numpy as np
from common import parent_file,save,expired
from scorecard import read,parents,table


def rows(run,name):
    return list(csv.DictReader(parent_file(run,name+".csv").open()))


def selection_p(s,neg):
    # Direct counting, independent of the maximum-cut PMF.
    return np.array([comb(int((neg<v).sum()),14)/comb(len(neg),14) for v in s])


def quality(p,records,expected,raw):
    a,c,d,e,fx = parents()[:5]
    ids = read(a,p+".json")["ids"]
    for run in (c,d,fx):
        assert read(run,p+".json")["ids"]==ids
    dev = [r for r in records if r["product"]==p and r["arm"]=="280b12"]
    assert ids[16:16+len(dev)]==[r["id"] for r in dev]
    index = np.arange(16,16+len(dev))
    tiny = index[[r["tiny"]=="1" for r in dev]]
    normal = index[[r["positive"]=="0" for r in dev]]
    with np.load(parent_file(fx,p+".npz")) as f:
        t = {k:f[k] for k in f.files if not k.endswith(".ix")}
    assert np.array_equal(tiny,t["tiny"])
    b = {}
    variants = []
    for name in ("280b12","336b12","392b12","504b12","588b12","588b12f","672b12","672b12f",
                 "784b12","784b12f","896b12","896b12f","mean"):
        s = t[name+".score"]
        x = t["280b12.score"]
        cut = s[:16].max()
        decision = s>cut
        n = s[normal]
        prob = selection_p(s[tiny],n)
        stop_prob = selection_p(x[tiny]-1.5,n)
        if name=="mean":
            assert (prob>=stop_prob).all()
        scenarios = [(k,m) for k in ("784b12f","shape25","shape50") for m in ("need","positive","all")]
        for report,mode in (scenarios if name=="mean" else [(name,"fixed")]):
            required = (x-1.5<=cut)&(x+1.5>cut)
            call = dict(fixed=np.zeros(len(s),bool),need=required,positive=required|decision,all=np.ones(len(s),bool))[mode]
            p_lo = stop_prob if mode=="need" else np.zeros_like(prob)
            for how in ("median","zero"):
                arm = ".".join((name,mode,report,how,"a2048"))
                exp = expected[p,arm]
                alias = ".".join(("mean",report.replace("784b12f","high"),mode)) if mode!="fixed" else name
                lo = t[("280b12" if name=="mean" else name)+"."+how+".area"][:,1]
                hi = t[report+"."+how+".area"][:,1]
                truth = t["sizes"]
                covered = np.where(call[tiny],hi,lo)
                pos = decision[tiny]
                hit = (covered>0)&pos
                half = (2*covered>=truth)&pos
                capture = pos*covered/truth
                dct = dict(n=len(dev),micro=pos.sum(),calls=call[index].sum(),normal_calls=call[normal].sum(),
                           fp=decision[normal].sum(),joint=hit.sum(),half=half.sum(),capture=capture.mean(),
                           m14=prob.mean(),m14_hit=(p_lo*(lo>0)+(prob-p_lo)*(hi>0)).mean(),
                           m14_half=(p_lo*(2*lo>=truth)+(prob-p_lo)*(2*hi>=truth)).mean(),
                           m14_cover=((p_lo*lo+(prob-p_lo)*hi)/truth).mean())
                for k,v in dct.items():
                    assert abs(float(exp[k])-v)<1e-12,(arm,p,k,v,exp[k])
                if how=="zero" and alias in raw:
                    rec = [r for r in records if r["product"]==p and r["arm"]==alias]
                    assert [r["id"] for r in rec]==[r["id"] for r in dev]
                    assert np.array_equal([int(r["alert"]) for r in rec],decision[index])
                    assert np.array_equal([int(r["called"]) for r in rec],call[index])
                    assert np.array_equal([float(r["cover2048"]) for r in rec if r["tiny"]=="1"],covered/truth)
                variants.append(dict(product=p,arm=arm,tiny=len(pos),**dct))
                b[arm] = (hit,half,capture,pos)
    pairs = []
    for candidate in ("mean.need.shape50.median.a2048","mean.positive.shape50.median.a2048"):
        for ref in ("504b12","588b12","588b12f","672b12","672b12f","784b12f"):
            baseline = ref+".fixed."+ref+".median.a2048"
            rec = dict(product=p,candidate=candidate,reference=ref)
            for label,v,w in zip(("joint","half","capture","tp"),b[candidate],b[baseline],strict=True):
                rec.update({label+"_up":int((v>w).sum()),label+"_loss":int((v<w).sum()),
                            label+"_delta":float(v.mean()-w.mean())})
            pairs.append(rec)
    return variants,pairs


def overlap(p):
    a,c,d = parents()[:3]
    out = []
    with np.load(parent_file(a,p+".npz")) as old,np.load(parent_file(c,p+".npz")) as edits, np.load(parent_file(d,p+".npz")) as ref:
        tiny = old["tiny"]
        assert np.array_equal(tiny,ref["tiny"])
        s = old["mean.bound.s"]
        cut = s[:16].max()
        live = old["mean.bound.call"][tiny]&(s[tiny]>cut)
        where = old["high.pos"][tiny]
        orig = old["high.hit"]>0
        original = ref["high"][:,2]>0
        for report in ("high","shape25","shape50"):
            peak = old[report+".pos"][tiny]
            h1 = old[report+".hit"]>0
            h2 = ref[report][:,2]>0
            for r in (0,32,64):
                d = (peak[:,None,:]//56-where[:,:,None]//56)**2+(peak[:,None,:]%56-where[:,:,None]%56)**2
                touch = ((d.min(2)*1024**2)<=(56*r)**2).sum(1)
                after = edits[f"mean.{report}.r{r}.own.score"][tiny]
                moved = np.abs(after-s[tiny])>1e-12
                assert not ((touch==0)&moved).any()
                for name,mask in (("all",live),("grid_gained",live&h1&~orig),("area_gained",live&h2&~original),
                                  ("grid_lost",live&~h1&orig),("area_lost",live&~h2&original)):
                    out.append(dict(product=p,report=report,radius=r,subset=name,n=mask.sum(),
                        touched=(mask&(touch>0)).sum(),both=(mask&(touch==2)).sum(),
                        score_changed=(mask&moved).sum(),revoked=(mask&(after<=cut)).sum(),
                        both_gains=(mask&h1&~orig&h2&~original).sum()))
    return out


def scenario(records,p):
    modes = {}
    for mode in ("positive","uniform","need"):
        d = [r for r in records if r["product"]==p and r["arm"]=="mean.shape50."+mode]
        modes[mode] = np.array([float(r["called"]) for r in d])
    assert modes["positive"].sum()==modes["uniform"].sum()
    y = np.array([r["positive"]=="1" for r in d])
    for fraction in (.01,.05):
        w = np.where(y,fraction/y.sum(),(1.-fraction)/(~y).sum())
        a = {k:float(w@v) for k,v in modes.items()}
        extra = (a["positive"]-a["need"])/(1.-a["need"])
        yield dict(product=p,prevalence=fraction,**a,equal_expected_add_rate=extra)


def main():
    a,c,d,e,f = parents()[:5]
    assert a==read(c)["source"]==read(d)["source"]==read(f)["prior"]
    raw = {r["arm"]:r for r in rows(e,"macro")}
    cases = rows(e,"all")
    expected = {(r["product"],r["arm"]):r for r in rows(f,"by")}
    products = list(dict.fromkeys(r["product"] for r in cases))
    assert len(products)==6
    allrows,pairs,changes,scenarios = [],[],[],[]
    for p in products:
        expired()
        arm,paired = quality(p,cases,expected,raw)
        allrows+=arm
        pairs+=paired
        changes+=overlap(p)
        scenarios+=list(scenario(cases,p))
    out = []
    for arm in dict.fromkeys(r["arm"] for r in allrows):
        data = [r for r in allrows if r["arm"]==arm]
        assert len(data)==6 and sum(r["tiny"] for r in data)==213
        macro = {k:(np.mean if k.startswith("m14") or k=="capture" else np.sum)([r[k] for r in data])
                for k in data[0] if k not in ("product","arm")}
        out.append(dict(arm=arm,**macro,pooled=sum(r["capture"]*r["tiny"] for r in data)/213))
    edit = []
    for report,radius,group in dict.fromkeys((r["report"],r["radius"],r["subset"]) for r in changes):
        batch = [r for r in changes if (r["report"],r["radius"],r["subset"])==(report,radius,group)]
        edit.append(dict(report=report,radius=radius,subset=group,**{k:sum(r[k] for r in batch)
                         for k in batch[0] if k not in ("product","report","radius","subset")}))
    paired = []
    for cand,ref in dict.fromkeys((r["candidate"],r["reference"]) for r in pairs):
        data = [r for r in pairs if (r["candidate"],r["reference"])==(cand,ref)]
        agg = {k:(np.mean if k.endswith("_delta") else np.sum)([r[k] for r in data])
               for k in data[0] if k not in ("product","candidate","reference")}
        v = np.array([r["capture_delta"] for r in data])
        paired.append(dict(candidate=cand,reference=ref,**agg,better=(v>0).sum(),worse=(v<0).sum(),
                        loo_lo=(v.sum()-v.max())/5,loo_hi=(v.sum()-v.min())/5))
    for file,stats in zip(("Q5-quality","Q5-touched","Q5-paired","Q5-mix","by","overlap","pairs"),
                        (out,edit,paired,scenarios,allrows,changes,pairs),strict=True):
        table(file+".csv",stats)
    save("summary.json",dict(sources=parents()[:5],products=products,checked=len(allrows),
         exposure="No image access, prior dev records only",stats="capture macro, pooled count weighted",
         paired="candidate minus fixed. Counts pooled, ratios and leave-one-product macro."))


if __name__=="__main__":
    main()
