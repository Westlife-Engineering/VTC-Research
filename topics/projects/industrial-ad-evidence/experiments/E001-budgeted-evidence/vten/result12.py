"""V12c. Reuse V11 denominators and break down the missed cases on the locked first patches."""
from collections import defaultdict
import csv
import numpy as np
from common import parent_file,save
from scorecard import parents,read,table,dump_metrics,metric
from crossdata.records import CATS,LOCK,V03,samples
from vten.subscore import KEY,evaluate,summarize,groups


DEFAULT_CONTROLS = ("zero","median","away","scramble")


def comparisons(product,controls=DEFAULT_CONTROLS):
    ix = groups(product,KEY)
    for key,x in ix.items():
        fields = dict(zip(KEY,key,strict=True))
        if fields["move"]!="linear":
            continue
        for k in controls:
            fields["move"] = k
            ref = ix[tuple(fields[j] for j in KEY)]
            d = dict(**{j:v for j,v in fields.items() if j!="move"},versus=k)
            for j,den in (("coverage","n"),("e_coverage","early"),("t_coverage","tp"),
                          ("t_major","n"),("m4_coverage",None)):
                a = np.array([v[j]-r[j] for v,r in zip(x,ref,strict=True)])
                b = np.array([v[den] for v in x]) if den else np.ones(len(x))
                assert (b.sum()-b>0).all()
                loo = (a.sum()-a)/(b.sum()-b)
                d.update({j:a.sum()/b.sum(),j+"_better":(a>1e-12).sum(),
                          j+"_worse":(a< -1e-12).sum(),j+"_lo":loo.min(),j+"_hi":loo.max()})
                for p,m in zip(CATS,loo,strict=True):
                    d[j+"_omit_"+p] = m
            yield d


def misses(p,job,info,previous,controls=DEFAULT_CONTROLS):
    _,rows = samples(p)
    dev = rows[16:]
    with np.load(parent_file(job,p+".npz")) as f:
        idx,areas = f["idx"],f["cover"]
    with np.load(parent_file(previous,p+".npz")) as f:
        assert np.array_equal(idx,f["idx"])
        for k in ("zero","median","values3"):
            if k in controls:
                prev = "linear" if k=="values3" else k
                assert np.array_equal(areas[:,:,:,info["keys"].index(k)],f["cover"][:,:,:,read(previous)["keys"].index(prev)])
    lights = np.array([dev[i]["source_lighting"] for i in idx])
    group = np.array([dev[i]["group"] for i in idx])
    pixels = np.array([dev[i]["mask_pixels"] for i in idx])
    for s,(low,high) in enumerate(info["scales"]):
        with np.load(parent_file(info["source"],f"{p}.{low}.npz")) as f:
            early = f["flag"][16:][idx]&~f["need"][16:][idx]
            alarm = f["flag"][16:][idx]
        a = areas[info["geometry"].index("native"),s,:,:,info["budget"].index(2048)]
        allv = {k:a[:,i]/pixels for i,k in enumerate(info["keys"])}
        result = allv["linear"]
        for light in sorted(set(lights)):
            where = lights==light
            base = lights=="regular"
            assert set(group[where])==set(group[base])
            for name,scope in (("full",where),("alert",where&alarm),("early",where&early)):
                for k in controls:
                    v = allv[k][scope]
                    w = result[scope]
                    delta = w-v
                    yield dict(low=low,condition="regular" if light=="regular" else "shifted",
                               scope=name,versus=k,product=p,light=light,n=len(v),old_hit=(v>0).sum(),
                               hit=(w>0).sum(),rescued=((w>0)&(v==0)).sum(),missed=((w==0)&(v>0)).sum(),
                               both_miss=((w==0)&(v==0)).sum(),up=(delta>0).sum(),down=(delta<0).sum(),
                               half_up=((w>=.5)&(v<.5)).sum(),half_down=((w<.5)&(v>=.5)).sum(),
                               gain=delta.sum(),gain_on_rescued=w[v==0].sum(),loss_on_missed=v[w==0].sum())


def merge(rows):
    keys = ("low","condition","scope","versus")
    prod,overall = [],[]
    for values,block in groups(rows,(*keys,"product")).items():
        rec = dict(zip((*keys,"product"),values,strict=True))
        for k in block[0]:
            if k not in rec and k!="light":
                rec[k] = np.mean([r[k] for r in block])
        prod.append(rec)
    for values,block in groups(prod,keys).items():
        rec = dict(zip(keys,values,strict=True))
        for k in block[0]:
            if k not in rec and k!="product":
                rec[k] = sum(r[k] for r in block)
        assert np.isclose(rec["old_hit"]+rec["rescued"]-rec["missed"],rec["hit"])
        assert np.isclose(rec["old_hit"]+rec["rescued"]+rec["both_miss"],rec["n"])
        overall.append(rec)
    return overall,prod


def main(version="V12"):
    assert version in ("V12","V13")
    controls = DEFAULT_CONTROLS+(("values3",) if version=="V13" else ())
    job,score,old,baseline,manifest = parents()[:5]
    info = read(job)
    assert manifest==V03 and read(baseline)["source" if version=="V12" else "job"]==old and info["original"]==read(score)["masks"]
    assert info["manifest"]==LOCK and read(old)["manifest"]==LOCK
    truth = defaultdict(dict)
    for r in csv.DictReader(parent_file(score,"lights.csv").open()):
        if r["subset"]=="tiny":
            key = tuple(r[k] for k in ("product","light","low","geom","area"))
            truth[key][r["mode"],r["report"]] = r
    lights = [
        r for p in CATS for r in evaluate(p,info,job,truth)]
    by,totals = summarize(lights)
    ref = {tuple(r[k] for k in KEY):r for r in csv.DictReader(parent_file(baseline,"totals.csv").open())}
    checked = 0
    for r in totals:
        if r["move"] in ("zero","median","values3"):
            expected = dict(r,move="linear") if r["move"]=="values3" else r
            oldrow = ref[tuple(str(expected[k]) for k in KEY)]
            assert all(str(v)==oldrow[k] for k,v in expected.items())
            checked+=1
    comparisons_all = list(comparisons(by,controls))
    shifts = [r for p in CATS for r in misses(p,job,info,old,controls)]
    effects,products = merge(shifts)
    for label,result in (("totals",totals),("by",by),("loo",comparisons_all)):
        table(version+"-"+label+".csv",[r for r in result if r["area"]==2048 and r["geom"]=="native"])
        table(label+".csv",result)
    table("lights.csv",lights)
    table(version+"-misses.csv",effects)
    table(version+"-pairs.csv",products)
    table("events.csv",shifts)
    dump_metrics([metric(version+"c",r["condition"],".".join(str(r[k]) for k in KEY),"geometry",
                 r["geometry"],"ratio","totals.csv") for r in totals if r["mode"]=="never"])
    save("summary.json",dict(job=job,control=baseline,prior=score,matches=checked,manifest=LOCK,
         exposure="V03 approved dev; all extra lights are paired repetitions. No new fit.",
         report="V11 conventions. Predictions use six equal source heads only at low peaks.",
         deltas="linear minus each control. misses table always refers to first positions, never composites."))


if __name__=="__main__":
    main()
