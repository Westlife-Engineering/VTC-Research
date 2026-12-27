"""D96. Counterfactual selective inference with observed feature and Qwen scores. No B."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
from action_matrix import P, FULL
import early_fields
import handoff_band as hb
import paired as p
import study as st
from tables import output

CUES = ("PKB_p","PKB_m","d8","d16","d24","d8d16")
READS = (P, FULL, "uniform")
RULES = {
    "pkb_p61": ("PKB_p", P),
    "pkb_uniform": ("PKB_p", "uniform"),
    "pkb_merger": ("PKB_p", "PKB_m"),
    "d16_p61": ("d16", P),
    "d16_uniform": ("d16", "uniform"),
    "d16_pkb": ("d16", "PKB_p"),
    "d8_uniform": ("d8", "uniform"),
    "d8_d16": ("d8", "d16"),
    "d8_pkb": ("d8", "PKB_p"),
    "d24_uniform": ("d24", "uniform"),
    "d8d16_uniform": ("d8d16", "uniform"),
}
END = ("tiny_recall","recall","fpr","macro_auroc")
PARENTS = ["D95","D08","Q09","R00a1","R01"]
FILES = ["summary.json","scores.npz","cutoffs.json","quality.csv","pairs.csv","cost.csv",
         "bounds.csv","transitions.csv","products.csv","audit.json","grouped.csv"]


def config():
    return dict(name="D96",program="handoff_review.py",kind="analysis",decision="records/R96.md",
                parents=PARENTS,pred=[],samples=["support","A","calibration","latency_A"],
                outputs=FILES,seed=42,resamples=2000,reserve_bytes=150_000_000,
                rules={k:list(v) for k,v in RULES.items()},cues=list(CUES),control=list(READS),
                code=["handoff_band.py","test_handoff_band.py","test_handoff_review.py","early_fields.py","test_early_fields.py",
                      "EARLY_FIELDS.md","map_store.py","gate_replay.py","paired.py","action_matrix.py","tables.py"])


def base_series(x, cal, wc):
    t = p.thresholds(cal, wc)
    assert np.isfinite(t).all() and t[0] == am.cut(cal)
    return x>t[:,None]


def maskinfo(data, latency):
    y = np.array([r["label"] for r in data],bool)
    t = np.array([r["tiny"] for r in data],bool)
    g = np.array([r["group_id"] for r in data])
    sizes = {"normal":~y,"tiny":t,"other":y&~t}
    scope = {"all":np.ones(len(data),bool), "latency":latency}
    masks = (t,y,~y)
    return y,g,sizes,scope,masks


def seen_calls(name, bucket, key, chosen, groups, y, sizes, scopes, baseline, predictions):
    """Counterfactuals are scored only after a rule has made real binary decisions."""
    active = bucket == 1
    assert np.array_equal(chosen,(key[0]==1)&active)
    assert np.array_equal(predictions[~chosen],baseline[~chosen])
    first, second = RULES[name]
    base = dict(arm=name,first=first,second=second)
    info = defaultdict(list)
    fixed = predictions & ~chosen
    active_z = hb.shuffled(predictions,chosen,groups)
    active_x = hb.shuffled(baseline,chosen,groups)
    oracle = fixed | (chosen&y)
    o = am.count(oracle, y, sizes["tiny"])
    assert all(a<=b for a,b in zip((o[0],*am.count(predictions,y,sizes["tiny"])[1:]),
                                  (int(predictions[~y].sum()),*o[1:]),strict=True))
    info["bounds"].append(dict(arm=first, normal=int((~y).sum()), positive=int(y.sum()),
                tiny=int(sizes["tiny"].sum()), threshold_in_band=int(active), min_fp=o[0],max_tp=o[1],
                max_tiny=o[2],fixed_fp=int(fixed[~y].sum()), eligible=int(chosen.sum()),
                fixed_miss=int((~fixed&~chosen&y).sum()),fixed_tiny_miss=int((~fixed&~chosen&sizes["tiny"]).sum())))
    for size, subset in {**sizes,**scopes}.items():
        info["cost"].append(dict(**base, size=size,n=int(subset.sum()),
            in_band=int((subset&(key[0]==1)).sum()),calls=int((subset&chosen).sum()),
            inactive_product=int(not active), reviewed_pos=int((subset&chosen&baseline).sum()),
            reviewed_neg=int((subset&chosen&~baseline).sum()), alerts=int(predictions[subset].sum())))
        if size=="latency":
            continue
        rose = predictions&~baseline&subset
        fell = ~predictions&baseline&subset
        ok = predictions==y
        was = baseline==y
        good = subset&ok&~was
        bad = subset&~ok&was
        expected = np.where(y,active_z,1.-active_z)
        before = np.where(y,active_x,1.-active_x)
        match_old = int((subset&was).sum())-float(before[subset].sum())
        match_new = int((subset&ok).sum())-float(expected[subset].sum())
        info["transitions"].append(dict(**base,size=size,n=int(subset.sum()),rescued=int(good.sum()),
                 lost=int(bad.sum()),both_wrong=int((subset&~ok&~was).sum()),both_right=int((subset&ok&was).sum()),
                 promoted=int(rose.sum()),suppressed=int(fell.sum()),missed=int((subset&chosen&~ok).sum()),
                 original_alerts=int((subset&chosen&baseline).sum()),
                 reviewed_alerts=int((subset&chosen&predictions).sum()),
                 matched_gain=match_new,original_matched_gain=match_old,match_change=match_new-match_old,
                 shuffled_correct=float(expected[subset].sum()),correct=int(ok[subset].sum())))
    return info


def score_product(rows, data, sup, ai, ci, latency, ra, rc):
    query = [rows[j] for j in ai]
    cal = [rows[j] for j in ci]
    w = p.weights(query,ra)[0][:p.BASE]
    wc = p.weights(cal,rc)[0][:p.BASE]
    y,g,sizes,scopes,masks = maskinfo(query,latency[ai])
    den = np.column_stack([w[:,m].sum(1) for m in masks])
    result, alarms, cutoffs = {}, {}, {}
    notes = defaultdict(list)
    def attach(name,alert,score,active=None,original=None):
        assert alert.shape==w.shape and alert.dtype==bool
        num = np.stack([(w[:,m]*alert[:,m]).sum(1) for m in masks],axis=1)
        auc, valid = p.auc(score,y,w)
        if active is not None:
            # A product whose decision never needs z also uses x for score ranking.
            # Recompute activity for every calibration resample.
            baseline,defined = p.auc(original,y,w)
            assert np.array_equal(defined,valid)
            auc = np.where(active,auc,baseline)
        result[name] = (np.column_stack([num,np.nan_to_num(auc)]),np.column_stack([den,valid]))
        alarms[name] = alert[0].copy()
        n = num[0].tolist()
        notes["products"].append(dict(arm=name,tiny_tp=n[0],tp=n[1],fp=n[2],tiny=int(den[0,0]),
                                positive=int(den[0,1]),normal=int(den[0,2]),auc=float(auc[0]) if valid[0] else None))
    edges, thresholds = {}, {}
    for name, score in data.items():
        alert = base_series(score[ai],score[ci],wc)
        attach(name,alert,score[ai])
        if name in CUES:
            edges[name] = hb.bounds(sup[name])
            base = hb.keys(score[ci],score[ci],edges[name])
            thresholds[name] = hb.fit(base,wc)
            q = hb.keys(score[ai],score[ai],edges[name])
            assert np.array_equal(hb.alarm(q,thresholds[name]),alert)
    common = {}
    for name,(x,z) in RULES.items():
        e = edges[x]
        a = hb.keys(data[x][ai],data[z][ai],e)
        c = hb.keys(data[x][ci],data[z][ci],e)
        cut = hb.fit(c,wc)
        assert np.array_equal(cut[0],thresholds[x][0])
        binary = hb.alarm(a,cut)
        bucket, value = int(cut[0][0]),float(cut[1][0])
        lazy, use = hb.decide(data[x][ai],e,bucket,value,lambda ids:data[z][ai[ids]])
        assert np.array_equal(lazy,binary[0])
        outside = (cut[0]!=1)[:,None] | (a[0]!=1)[None,:]
        assert np.array_equal(binary[outside],(data[x][ai]>p.thresholds(data[x][ci],wc)[:,None])[outside])
        attach(name,binary,hb.ranks(a),active=cut[0]==1,original=data[x][ai])
        cutoffs[name] = dict(lo=e[0],hi=e[1],bucket=bucket,threshold=value,
                           n_cal=len(ci),band_cal=int((c[0]==1).sum()),active_boot=int((cut[0][1:]==1).sum()),
                           tied=int(((c[0]==bucket)&(c[1]==value)).sum()),
                           cal_above=int(hb.alarm(c,(np.array([bucket]),np.array([value]))).sum()))
        assert cutoffs[name]["cal_above"]<=len(ci)//20
        info = seen_calls(name,bucket,a,use,g,y,sizes,scopes,alarms[x],lazy)
        bound = info.pop("bounds")[0]
        assert common.setdefault(x,bound)==bound
        for k,items in info.items():
            notes[k].extend(items)
        count = int((c[0]==1).sum())
        notes["cost"].append(dict(arm=name,first=x,second=z,size="calibration",n=len(ci),
                  in_band=count,calls=count if bucket==1 else 0,inactive_product=int(bucket!=1),
                  reviewed_pos=None,reviewed_neg=None,alerts=cutoffs[name]["cal_above"]))
    notes["bounds"] = list(common.values())
    return result, alarms, notes, cutoffs


def checks():
    pairs = []
    for name,(a,b) in RULES.items():
        pairs.extend([(name,a),(name,b),(name,P),(name,FULL)])
    pairs.extend((name,P) for name in CUES)
    pairs.extend([("pkb_p61","pkb_uniform"),("pkb_p61","pkb_merger"),("d16_p61","d16_uniform"),
                  ("d16_p61","d16_pkb"),("d8_pkb","d8_d16"),("d8_pkb","d8_uniform")])
    return list(dict.fromkeys(pairs))


def pooled(items, defined):
    """One denominator per estimand, including the number of defined product AUCs."""
    rates = {}
    for name in defined:
        num = sum(z[name][0] for z in items)
        den = sum(z[name][1] for z in items)
        rates[name] = (num,den,100*p.divide(num,den))
    return rates


def regroup(tables):
    dims = {"bounds":("dataset","arm"),"cost":("dataset","arm","first","second","size"),
            "transitions":("dataset","arm","first","second","size")}
    for key,fields in dims.items():
        data = tables[key]
        groups = p.bucket(data,lambda r:tuple(r[k] for k in fields))
        merged = []
        for ident,rr in groups.items():
            total = dict(zip(fields,ident,strict=True),product="*")
            for field in rr[0]:
                if field not in total:
                    values = [r[field] for r in rr]
                    if all(v is not None for v in values):
                        total[field] = sum(values)
            if key=="cost":
                total["fraction"] = total["calls"]/total["n"] if total["n"] else None
            elif key=="transitions":
                assert total["rescued"]+total["lost"]+total["both_right"]+total["both_wrong"]==total["n"]
            else:
                assert total["normal"]+total["positive"] in (1516,865)
            merged.append(total)
        data.extend(merged)


def analyze(rows, fields, support, latency):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    totals = defaultdict(list)
    tables = defaultdict(list)
    names = [*fields,*RULES]
    seen = {a:np.zeros(len(rows),np.int8) for a in names}
    cuts = defaultdict(dict)
    for d,b,ai,ci in am.grouped(rows):
        st.check_stop()
        result,alarms,notes,current = score_product(rows,fields,support[d,b],ai,ci,latency,*rng)
        assert set(result)==set(names)
        for k,values in notes.items():
            tables[k].extend(dict(dataset=d,product=b,**r) for r in values)
        for name,v in alarms.items():
            seen[name][ai] = 2*v.astype(np.int8)-1
        cuts[d][b] = current
        totals[d].append(result)
        for j in ai:
            assert rows[j]["dataset"]==d and rows[j]["product"]==b
    for d in am.DS:
        items = totals[d]
        result = pooled(items,names)
        pick = np.array([r["dataset"]==d and r["role"]=="A" for r in rows])
        assert pick.sum()==sum(am.COUNTS[d][:2])
        y = np.array([r["label"] for r in rows])[pick].astype(bool)
        tiny = np.array([r["tiny"] for r in rows],bool)[pick]
        for name in names:
            n,den,v = result[name]
            assert tuple(den[0,[2,1,0]].astype(int)) == am.COUNTS[d]
            assert am.count(seen[name][pick]==1,y,tiny)==tuple(n[0,[2,1,0]].astype(int))
            for j,m in enumerate(END):
                tables["quality"].append(dict(dataset=d,arm=name,metric=m,numerator=float(n[0,j]),
                                              denominator=int(den[0,j]),**p.interval(v[:,j])))
        for a,b in checks():
            diff = result[a][2]-result[b][2]
            pa,pb = (seen[k][pick]==1 for k in (a,b))
            for j,m in enumerate(END):
                meta = dict(dataset=d,candidate=a,reference=b,metric=m,**p.interval(diff[:,j]))
                if j<3:
                    mask = (tiny,y,~y)[j]
                    good = (pa==y)&(pb!=y)&mask
                    bad = (pa!=y)&(pb==y)&mask
                    gap = (int(good.sum())-int(bad.sum()))*(1 if j!=2 else -1)
                    assert gap == int(result[a][0][0,j]-result[b][0][0,j])
                    meta.update(rescued=int(good.sum()),lost=int(bad.sum()),n=int(mask.sum()))
                tables["pairs"].append(meta)
        # Recompute after dropping whole products. No tuning on either retained or omitted examples.
        records = [r for r in tables["products"] if r["dataset"]==d]
        by = p.bucket(records,lambda r:r["product"])
        for omit in by:
            for a in names:
                stay = [r for r in records if r["arm"]==a and r["product"]!=omit]
                t = {key:sum(r[key] for r in stay) for key in ("fp","tp","tiny_tp","normal","positive","tiny")}
                tables["grouped"].append(dict(dataset=d,omitted=omit,arm=a,**t))
    regroup(tables)
    return tables, cuts, seen


def verify_past(tables):
    source = st.get(st.path_for("D08","out/summary.json"))
    earlier = {(r["dataset"],r["arm"]):r for r in source["rates"]}
    products = {(r["dataset"],r["product"],r["arm"]):r for r in source["products"]}
    n_products = 0
    for row in tables["products"]:
        key = row["dataset"],row["product"],row["arm"]
        if key in products:
            prev = products[key]
            assert prev["numerator"][:3] == [row["tiny_tp"],row["tp"],row["fp"]]
            assert prev["denominator"][:3] == [row["tiny"],row["positive"],row["normal"]]
            n_products += 1
    assert n_products == 3*27
    checks = 0
    for r in tables["quality"]:
        d,a,m = r["dataset"],r["arm"],r["metric"]
        if (d,a) in earlier:
            orig = earlier[d,a]
            assert r["denominator"]==orig["denominator"][m]
            assert orig[m]["valid"]==r["valid"]
            for key in ("point","lo","hi"):
                assert abs(r[key]-orig[m][key])<1.e-8
            checks += 1
    assert checks == 3*len(END)*2
    return checks


def main(file):
    s = st.get(file)
    assert s["config"]==config() and s["samples"]=={k:st.sha(st.manifest(k)) for k in config()["samples"]}
    parent = st.info("D95")[1]
    for k in ("action_matrix.py","paired.py"):
        assert parent["code"][k]==s["code"][k]
    rows,data=am.reload()
    fields,support,notes=early_fields.build(s,rows,data)
    assert set(fields)==set(CUES) and len(support)==27
    for c in CUES:
        assert fields[c].shape==(len(rows),) and np.isfinite(fields[c]).all()
    for a in READS:
        fields[a] = data["scores"][:,am.INDEX[a]]
    latency = {q["id"]:q for q in p.records([st.manifest("latency_A")])}
    flags = np.array([q["id"] in latency for q in rows])
    assert len(latency)==int(flags.sum())==200
    for i in np.flatnonzero(flags):
        assert rows[i]["role"]=="A" and rows[i]["sha256"]==latency[rows[i]["id"]]["sha256"]
    tables,cuts,seen = analyze(rows,fields,support,flags)
    matched = verify_past(tables)
    folder = file.parent/"out"
    folder.mkdir()
    np.savez(folder/"scores.npz",ids=data["ids"],scorers=np.array(list(fields)),methods=np.array(list(seen)),
             readings=np.column_stack(list(fields.values())),alarms=np.column_stack(list(seen.values())))
    p.write(folder/"cutoffs.json",cuts)
    for name,items in tables.items():
        output(folder,name,items)
    p.write(folder/"summary.json",dict(diagnostic_only=True,arms=list(seen),pairs=checks(),
            counts={k:len(v) for k,v in tables.items()},matched=matched,seed=42,resamples=p.REPS))
    p.write(folder/"audit.json",dict(fields=notes,receipts=s["receipts"],samples=s["samples"],
                                    outputs={f.name:st.sha(f) for f in folder.iterdir()}))
    assert {f.name for f in folder.iterdir()}==set(FILES)
    print(len(rows),len(seen),matched,"D08 metrics verified")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
