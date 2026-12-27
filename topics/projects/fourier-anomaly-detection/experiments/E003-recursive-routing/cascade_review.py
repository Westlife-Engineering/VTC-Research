"""D117. Conditional versus marginal calibration of three ordered exits before P61."""
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
import cascade_exit as ex
import detector_score as ds
import paired as p
import study as st
import tail_review as tr
from tables import output, render

AXES = ("d8", "d16", "PKB_p")
SURV, UNION = "e117_survivor", "e117_union"
SINGLES = ("e112_p8_both", "e112_p16_both", "e112_p32_both")
RULES = {SURV: AXES, UNION: AXES, **{a:(x,) for a,x in zip(SINGLES,AXES,strict=True)}}
METHODS = (am.P, am.M, *RULES)
PAIRS = ([(a,b) for a in RULES for b in (am.P,am.M)] +
         [(a,b) for a in (SURV,UNION) for b in SINGLES] + [(SURV,UNION)])
TABLES = ("quality","pairs","products","omitted","cost","cuts","admission","conflicts","work")


def config(name="D117"):
    return dict(name=name, program="cascade_review.py", kind="analysis",
                parents=["D95","D96","D112"], samples=["A","calibration","latency_A"],
                decision="records/D117.md", seed=p.SEED, resamples=p.REPS,
                code=["cascade_exit.py","test_cascade_exit.py","test_cascade_review.py",
                      "tail_review.py","tail_exit.py","action_matrix.py","detector_score.py",
                      "paired.py","tables.py","reference_tables.py","review_tables.py","STATS.md"],
                reserve_bytes=100_000_000,
                outputs=["summary.json","alarms.npz",*(a+".csv" for a in TABLES)],
                rules={a:list(v) for a,v in RULES.items()}, pairs=[list(pair) for pair in PAIRS])


def inputs(state):
    assert state["samples"] == {k:st.sha(st.manifest(k)) for k in state["config"]["samples"]}
    parent = {a:st.info(a)[1] for a in state["config"]["parents"]}
    assert parent["D112"]["samples"] == state["samples"]
    assert parent["D96"]["receipts"]["D95"] == state["receipts"]["D95"]
    for a in ("D95","D96"):
        assert parent["D112"]["receipts"][a] == state["receipts"][a]
    for key in ("tail_review.py","tail_exit.py","detector_score.py","action_matrix.py","paired.py"):
        assert parent["D112"]["code"][key] == state["code"][key]
    rows,data = am.reload()
    assert len(rows) == 12221 and all(r["role"] in ("A","calibration") for r in rows)
    fields = ds.early(data, AXES)
    assert np.array_equal(fields["PKB_p"], data["cues"][:,am.CUES.index("PKB_p")])
    fields = {a:ds.array(fields[a],len(rows)) for a in (am.P,am.M,*AXES)}
    timed = list(p.records([st.manifest("latency_A")]))
    index = {r["id"]:r for r in timed}
    selected = np.array([r["id"] in index for r in rows])
    assert len(index) == len(timed) == int(selected.sum()) == 200
    for i in np.flatnonzero(selected):
        r = rows[i]
        assert r["role"] == "A" and index[r["id"]] == r
    return rows,fields,selected,data["ids"]


def normal(rule, xs, y, wc, groups, axes):
    """Every positive-weight calibration row is checked, including every held-in boundary tie."""
    assert len(groups) > 1 and len(wc) == p.BASE+len(groups)
    ix = np.empty(len(y),int)
    for j,g in enumerate(sorted(groups)):
        ix[groups[g]] = p.BASE+j
    col = np.arange(len(y))
    assert not wc[ix,col].any() and (wc[0] == 1).all()
    # The kernel checks the stronger invariant at each prefix on every draw.
    alert,stage = ex.apply(rule.take(slice(0,1)),xs,y)
    t = rule.cut[0]
    k = len(xs)
    assert t == am.cut(y) and np.array_equal(alert[0],y>t)
    assert (stage[0,y==t] == k).all()
    # Every member of one original group uses the same fit excluding the whole group.
    dropped = rule.take(ix)
    level = np.full(len(y),k,np.int8)
    for j,x in enumerate(xs):
        level[(level == k) & (x < dropped.lower[j])] = j
        level[(level == k) & (x > dropped.upper[j])] = 2*k-j
    parent = y > dropped.cut
    pred = (level > k) | ((level == k) & parent)
    out = dict(cut=float(t),cal_n=len(y),cal_fp=int(alert.sum()),cal_ties=int((y==t).sum()),
               cal_low=int((stage<k).sum()),cal_high=int((stage>k).sum()),groups=len(groups),
               loo_low=int((level<k).sum()),loo_high=int((level>k).sum()),
               loo_fp=int(pred.sum()),loo_parent=int(parent.sum()),
               loo_added=int((pred & ~parent).sum()),loo_removed=int((~pred & parent).sum()))
    for j,axis in enumerate(axes):
        out[axis+"_lower"] = float(rule.lower[j,0])
        out[axis+"_upper"] = float(rule.upper[j,0])
        out[axis+"_live"] = int(((stage>=j) & (stage<=2*k-j)).sum())
        out[axis+"_low"] = int((stage==j).sum())
        out[axis+"_high"] = int((stage==2*k-j).sum())
        out[axis+"_loo_added"] = int(((level==2*k-j) & ~parent).sum())
        out[axis+"_loo_removed"] = int(((level==j) & parent).sum())
    return out


def global_level(level,axes):
    """Use the same seven visible levels for the single- and three-exit control paths."""
    idx = [AXES.index(x) for x in axes]
    return np.asarray([*idx,3,*(6-i for i in reversed(idx))],np.int8)[level]


def load_counts(lev,axes):
    # d16-only can defer the d8 lookup until an actual P61 call. All paths
    # preserve any required earlier states. Each field is looked up at most once.
    n = len(lev)
    exit8,exit16,exit32,calls = map(int,np.bincount(np.minimum(lev,6-lev),minlength=4))
    d8 = n if "d8" in axes or "PKB_p" in axes else calls
    d16 = n-exit8 if "d16" in axes or "PKB_p" in axes else calls
    full = exit32+calls
    return dict(exit8=exit8,exit16=exit16,exit32=exit32,
                vision_layers=32*n-24*exit8-16*exit16,
                field8=d8,field16=d16,field24=full,field_merger=full,
                lm_rows=229*calls,lm_layer_rows=28*229*calls)


def masks(y,tiny,timed):
    return dict(normal=~y,tiny=tiny,other=y & ~tiny,all=np.ones(len(y),bool),timed=timed)


def diagnostics(query,flag,lev,late,y,tiny,timed,axes):
    # The exact expectation under a permutation of the full exit schedule depends
    # only on its low/continue/high marginal: all lows and all highs agree.
    side = np.sign(lev-3)+1
    groups = p.bucket(range(len(query)),lambda i:query[i]["group_id"])
    varied = np.zeros(len(y),bool)
    for family in p.bucket(groups.values(),len).values():
        positions = sum(family,[])
        varied[positions] = len(np.unique(lev[positions]))>1
    for row in tr.per_cost(query,flag,side,late,y,tiny,timed):
        m = masks(y,tiny,timed)[row["size"]]
        detail = load_counts(lev[m],axes)
        assert row["calls"]+sum(detail[k] for k in ("exit8","exit16","exit32")) == row["n"]
        yield dict(**row,**detail,pattern_varied=int(varied[m].sum()))


def conflicts(xs,rule,lev,y,tiny,timed):
    """Post hoc only. Evaluate *all* unseen cues to find the first opposite instruction."""
    z = np.stack(xs)
    low,high = z < rule.lower[:,0,None], z > rule.upper[:,0,None]
    first = np.full(len(y),3,int)
    opposite = np.full(len(y),3,int)
    for j in range(3):
        first[(first==3) & (low[j] | high[j])] = j
        opposition = (low[j] & (lev>3)) | (high[j] & (lev<3))
        opposite[(opposite==3) & opposition] = j
    assert np.array_equal(first,np.minimum(lev,6-lev))
    assert ((opposite == 3) | (opposite > first)).all()
    for size,m in masks(y,tiny,timed).items():
        out = dict(size=size,n=int(m.sum()),exits=int((m & (lev!=3)).sum()))
        for i,j in ((0,1),(0,2),(1,2)):
            conflict = m & (first==i) & (opposite==j)
            out[AXES[i]+"_vs_"+AXES[j]] = int(conflict.sum())
        c = m & (opposite<3)
        out.update(conflicts=int(c.sum()),low_first=int((c & (lev<3)).sum()),
                   high_first=int((c & (lev>3)).sum()),first_correct=int((c & ((lev>3)==y)).sum()))
        yield out


def product(d,name,rows,ai,ci,fields,timed,rng):
    query,cal = ([rows[i] for i in ix] for ix in (ai,ci))
    assert all(r["role"]=="A" for r in query)
    assert all(r["role"]=="calibration" and not r["label"] for r in cal)
    w = p.weights(query,rng[0])[0][:p.BASE]
    wc,groups,_ = p.weights(cal,rng[1])
    y = np.asarray([r["label"] for r in query],bool)
    tiny = np.asarray([r["tiny"] for r in query],bool)
    assert not (tiny & ~y).any()
    target = tiny,y,~y
    den = np.column_stack([w[:,m].sum(1) for m in target])
    valid = (den[:,1]>0) & (den[:,2]>0)
    common = dict(dataset=d,product=name)
    result,alarms,levels,work = {},{},{},{}
    tables = defaultdict(list)

    def add(arm,flag,auc):
        assert flag.dtype == bool and flag.shape == w.shape and arm not in result
        assert np.array_equal(np.isfinite(auc),valid)
        num = np.column_stack([(w[:,m]*flag[:,m]).sum(1) for m in target])
        alarms[arm] = flag[0].copy()
        result[arm] = np.column_stack((num,np.nan_to_num(auc))),np.column_stack((den,valid))
        tables["products"].append(dict(**common,arm=arm,**dict(zip(ds.STATS,num[0].tolist())),
                                       **dict(zip(ds.DEN,den[0].tolist())),auc=float(auc[0]) if valid[0] else None))

    b = fields[am.P]
    threshold = p.thresholds(b[ci],wc)
    for arm in (am.P,am.M):
        x = fields[arm]
        q = threshold if arm == am.P else p.thresholds(x[ci],wc)
        add(arm,x[ai] > q[:p.BASE,None],p.auc(x[ai],y,w)[0])

    for arm,axes in RULES.items():
        xs = tuple(fields[x][ai] for x in axes)
        cs = tuple(fields[x][ci] for x in axes)
        rule = ex.fit(cs,b[ci],wc,survivor=arm==SURV)
        assert np.array_equal(rule.cut,threshold)
        meta = dict(**common,arm=arm)
        tables["cuts"].append(dict(**meta,**normal(rule,cs,b[ci],wc,groups,axes)))
        fit = rule.take(slice(None,p.BASE))
        flag,level = ex.apply(fit,xs,b[ai])
        auc = ex.auc(xs,b[ai],level,y,w)
        # Independent scalar read barrier: no later stage or LM callback on an exited image.
        fixed = fit.take(slice(0,1))
        for j in range(len(ai)):
            touched = []
            def get(i):
                touched.append(i)
                return b[ai[j]] if i==len(xs) else xs[i][j]
            k = len(xs)
            ok,key = ex.decide(fixed,[lambda i=i:get(i) for i in range(k)],lambda:get(k))
            assert ok == flag[0,j] and key[0] == level[0,j] and ok == (key>(k,threshold[0]))
            assert touched == list(range(min(key[0],2*k-key[0])+1))
        if arm in SINGLES:
            cuts = tr.ex.bounds(cs[0],b[ci],wc)
            assert all(np.array_equal(u,v) for u,v in zip((rule.cut,rule.lower[0],rule.upper[0]),cuts))
            old,s = tr.ex.apply(xs[0],b[ai],*(v[:p.BASE] for v in cuts),"both")
            assert np.array_equal(flag,old) and np.array_equal(level,s)
            assert np.array_equal(auc,tr.ex.auc(xs[0],b[ai],s,y,w),equal_nan=True)
        add(arm,flag,auc)
        lev = global_level(level,axes)
        levels[arm] = lev
        tables["cost"].extend(dict(**meta,**r) for r in diagnostics(
            query,flag[0],lev[0],alarms[am.P],y,tiny,timed[ai],axes))
        if arm in (SURV,UNION):
            tables["conflicts"].extend(dict(**meta,**r) for r in conflicts(
                xs,rule,lev[0],y,tiny,timed[ai]))
        depth = np.minimum(lev,6-lev)
        work[arm] = np.column_stack((w.sum(1),(w*(depth<3)).sum(1),
                                     (w*(24*(depth==0)+16*(depth==1))).sum(1)))

    # Independent exits are exactly the first firing single. Shrinking a fit
    # population cannot move either bound outwards. Directions can still disagree.
    combined = np.full_like(levels[UNION],3)
    for a in SINGLES:
        use = combined == 3
        combined[use] = levels[a][use]
    assert np.array_equal(combined,levels[UNION])
    assert (np.abs(levels[SURV]-3) >= np.abs(combined-3)).all()
    return result,alarms,{a:s[0].copy() for a,s in levels.items()},work,tables


def totals(table):
    for (d,a,size),rows in p.bucket(table,lambda r:(r["dataset"],r["arm"],r["size"])).items():
        item = dict(dataset=d,arm=a,size=size,product="*")
        item.update({k:sum(r[k] for r in rows) for k in rows[0] if k not in item})
        table.append(item)


def aggregate(parts,work,rows,tables,seen):
    for key in ("cost","conflicts"):
        totals(tables[key])
    cost = {(r["dataset"],r["arm"],r["size"]):r for r in tables["cost"] if r["product"]=="*"}
    for d in am.DS:
        full = ds.amounts(parts[d],METHODS)
        take = [i for i,r in enumerate(rows) if r["role"]=="A" and r["dataset"]==d]
        y = np.array([rows[i]["label"] for i in take],bool)
        tiny = np.array([rows[i]["tiny"] for i in take],bool)
        for a in METHODS:
            num,den,v = full[a]
            assert tuple(den[0,[2,1,0]]) == am.COUNTS[d]
            assert am.count(seen[a][take]==1,y,tiny) == tuple(num[0,[2,1,0]])
            for j,key in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=key,numerator=float(num[0,j]),
                    denominator=int(den[0,j]),**p.interval(v[:,j])))
        for a,b in PAIRS:
            delta = full[a][2]-full[b][2]
            for j,key in enumerate(ds.END):
                row = dict(dataset=d,candidate=a,reference=b,metric=key,**p.interval(delta[:,j]))
                if j<3:
                    change = ds.outcome((tiny,y,~y)[j],y,seen[a][take]==1,seen[b][take]==1)
                    assert (change["rescued"]-change["lost"])*(-1 if j==2 else 1) == (
                        full[a][0][0,j]-full[b][0][0,j])
                    row.update(change)
                tables["pairs"].append(row)
        tables["omitted"].extend(ds.omit_rows(parts[d],METHODS,d))
        metrics = {}
        for a in RULES:
            n,skip,layers = sum(batch[a] for batch in work[d].values()).T
            ref = cost[d,a,"all"]
            assert n[0] == ref["n"] and skip[0] == ref["n"]-ref["calls"]
            assert 32*n[0]-layers[0] == ref["vision_layers"]
            metrics[a] = {"lm_skip_pct":100*skip/n, "saved_vision_layers_per_image":layers/n}
        for a,b in [(a,am.P) for a in RULES]+[(a,b) for a,b in PAIRS if b in RULES]:
            for unit,v in metrics[a].items():
                delta = v if b==am.P else v-metrics[b][unit]
                tables["work"].append(dict(dataset=d,candidate=a,reference=b,metric=unit,**p.interval(delta)))
    comparisons = {(r["dataset"],r["candidate"],r["metric"]):r for r in tables["pairs"] if r["reference"]==am.P}
    for a in RULES:
        for d in am.DS:
            def guard(ci):
                for key,limit in p.LIMIT.items():
                    row = comparisons[d,a,key]
                    value = row[("hi" if limit>0 else "lo") if ci else "point"]
                    if value is None or (value>limit+1e-10 if limit>0 else value<limit-1e-10):
                        return False
                return True
            all_a,sub = cost[d,a,"all"],cost[d,a,"timed"]
            assert sub["n"]==100
            saved = sub["n"]-sub["calls"]
            good = guard(False)
            quarter = saved*4 >= sub["n"]
            advantage = all_a["net_correct"] > 1e-9
            tables["admission"].append(dict(dataset=d,arm=a,teacher=am.P,
                p61_ok=good, ci_ok=guard(True), skipped=all_a["n"]-all_a["calls"],n=all_a["n"],
                timed_n=sub["n"],timed_skip=saved,net_correct=all_a["net_correct"],quarter=quarter,
                majority=2*sub["calls"]<sub["n"],advantage=advantage,potential=good and quarter and advantage))
    return {a:all(r["potential"] for r in tables["admission"] if r["arm"]==a) for a in RULES}


def check_previous(seen,ids,tables):
    """Verify every original control bit including calibration sentinels, plus D112 CSVs."""
    controls = (am.P,am.M,*SINGLES)
    with np.load(st.path_for("D112","out/alarms.npz"),allow_pickle=False) as parent:
        assert np.array_equal(parent["ids"],ids)
        names = list(parent["methods"])
        old = parent["alarms"]
        assert len(names)==len(set(names)) and old.shape==(len(ids),len(names))
        for arm in controls:
            assert np.array_equal(seen[arm],old[:,names.index(arm)])
    checked = {}
    for name,keys in (("quality",("dataset","arm","metric")),
                      ("pairs",("dataset","candidate","reference","metric")),
                      ("cuts",("dataset","product","arm")),
                      ("cost",("dataset","product","arm","size")),
                      ("admission",("dataset","arm"))):
        def key(row):
            return tuple(row[k] for k in keys)
        with st.path_for("D112","out/"+name+".csv").open() as f:
            rows = list(csv.DictReader(f))
        by_key = {key(r):r for r in rows}
        assert len(by_key)==len(rows)
        covered = set()
        expected = {k for k, row in by_key.items() if row.get("arm",row.get("candidate")) in controls
                    and (name != "pairs" or row["reference"] in (am.P,am.M))}
        for r in tables[name]:
            arm = r.get("arm",r.get("candidate"))
            if arm not in controls:
                continue
            assert key(r) not in covered
            covered.add(key(r))
            old = by_key[key(r)]
            extras = {}
            if name in ("cost","cuts"):
                axis, = RULES[arm]
                extras.update(first=axis,second=am.P,rule="both")
            if name=="cuts":
                extras.update(lower=r[axis+"_lower"],upper=r[axis+"_upper"])
            if name=="admission":
                extras.update(mode="both",parent_ok=r["p61_ok"])
            fields = {**r,**extras}
            for col,stored in old.items():
                # D112 leaves transition cells blank for AUROC.
                if col not in fields:
                    assert name=="pairs" and r["metric"]=="macro_auroc" and stored==""
                    continue
                assert stored == str(render(fields[col])), (name,key(r),col,stored,fields[col])
        count = len(covered)
        assert covered == expected, (name,count,len(expected),list(covered ^ expected)[:3])
        # Per control, 27 products and two dataset totals, with five strata each.
        assert count == {"quality":40,"pairs":48,"cuts":81,"cost":3*(27+2)*5,"admission":6}[name],(name,count)
        checked[name] = count
    return checked


def main(path):
    path = Path(path)
    state = st.get(path)
    assert state["config"] == config(state["name"])
    rows,fields,timed,ids = inputs(state)
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    tables,parts,work = defaultdict(list),defaultdict(dict),defaultdict(dict)
    seen = {a:np.zeros(len(rows),np.int8) for a in METHODS}
    steps = {a:np.full(len(rows),-1,np.int8) for a in RULES}
    for d,b,ai,ci in am.grouped(rows):
        st.check_stop()
        result,flags,stages,effort,block = product(d,b,rows,ai,ci,fields,timed,rng)
        assert b not in parts[d] and set(result)==set(flags)==set(METHODS)
        assert set(stages)==set(effort)==set(RULES)
        parts[d][b],work[d][b] = result,effort
        for a,f in flags.items():
            seen[a][ai] = 2*f.astype(np.int8)-1
        for a,s in stages.items():
            steps[a][ai] = s
        for k,v in block.items():
            tables[k].extend(v)
        print(d,b,len(ai),len(ci),flush=True)
    active = np.array([r["role"]=="A" for r in rows])
    assert active.sum()==2381 and all(np.array_equal(v!=0,active) for v in seen.values())
    assert all(np.array_equal(v>=0,active) for v in steps.values())
    passed = aggregate(parts,work,rows,tables,seen)
    checked = check_previous(seen,ids,tables)
    assert set(tables)==set(TABLES)
    out = path.parent/"out"
    out.mkdir()
    for name in TABLES:
        output(out,name,tables[name])
    np.savez(out/"alarms.npz",ids=ids,methods=np.array(METHODS),alarms=np.column_stack(list(seen.values())),
             rules=np.array(list(RULES)),levels=np.column_stack(list(steps.values())))
    p.write(out/"summary.json",dict(rows={k:len(v) for k,v in tables.items()},
        controls=checked,alarm_columns_verified=5,images=len(ids),seed=p.SEED,resamples=p.REPS,
        methods=list(METHODS),potential_both=passed))


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    obj = Export(tag)
    obj.source(tag,"summary.json")
    for key in ("quality","pairs","omitted","cuts","admission","work"):
        subset(obj,tag,key)
    for key in ("cost","conflicts"):
        subset(obj,tag,key,lambda r:r["product"]=="*")
    obj.end()


if __name__ == "__main__":
    if sys.argv[1]=="export":
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
