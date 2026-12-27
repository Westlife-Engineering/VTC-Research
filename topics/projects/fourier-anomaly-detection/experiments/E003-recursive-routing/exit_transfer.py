"""D119. Fixed normal calibration, two query sources, no refitting or selection."""
from __future__ import annotations

from collections import defaultdict
import csv
from fractions import Fraction
import os
from pathlib import Path
import re
import sys

import numpy as np

import paired as p
from paired import check
import source_gap as sg


P = sg.ne.P
AXES = ("d8", "d16", "PKB_p")
RAW = (P, *AXES)
SURV, UNION = "e117_survivor", "e117_union"
SINGLES = ("e112_p8_both", "e112_p16_both", "e112_p32_both")
CASCADE = {SURV: AXES, UNION: AXES, **{a:(x,) for a,x in zip(SINGLES,AXES,strict=True)}}
L, REV, TOP, HIGH = "e116_d16_L", "e116_d16_rev", "e116_d16_top", "e113_p16"
QUANT = (L, REV, TOP)
ARMS = (P, *CASCADE, *QUANT, HIGH)
PAIRS = tuple((a,P) for a in ARMS[1:]) + ((SURV,UNION),)
PATHS = ("d8_low","d16_low","PKB_p_low","P61","PKB_p_high","d16_high",
         "d8_high","d16_proxy","d16_top")
PARENTS = ("R106","D106","D116","D117")
TABLES = ("compact","products","leave_one","paths","cuts")


def config(name="D119", *, aliases=None):
    names = {t:t for t in PARENTS}
    names.update(aliases or {})
    check(set(names)==set(PARENTS) and all(re.fullmatch(t+r"[a-zA-Z0-9_-]*",v)
          for t,v in names.items()),"explicit parent aliases only")
    return dict(name=name, retry_of=None if name=="D119" else "D119", aliases=names,
                kind="analysis", program="exit_transfer.py", decision="records/D119.md",
                parents=[names[t] for t in PARENTS], pred=[names["R106"]],
                samples=["A","calibration",sg.ROLE], arms=list(ARMS),
                pairs=[list(v) for v in PAIRS], primary=[SURV,P], seed=p.SEED, resamples=p.REPS,
                direction="A-normal_dev", weight="fixed A common-product normals",
                code=["source_gap.py","normal_exchange.py","paired.py","action_matrix.py",
                      "cascade_exit.py","cascade_review.py","quantile_route.py","quantile_review.py",
                      "one_branch.py","tail_exit.py","tables.py","reference_tables.py",
                      "test_exit_transfer.py","STATS.md"],
                outputs=["summary.json",*(t+".csv" for t in TABLES)], reserve_bytes=50_000_000)


def replay(cal, query):
    """Independent point replay. All arrays use RAW order. Calibration is the prefix."""
    for v in (cal,query):
        check(v.shape==(len(v),len(RAW)) and v.dtype==np.float64 and np.isfinite(v).all(),
              "invalid four-channel input")
    n = len(cal)
    check(n>0,"missing calibration")
    full = np.vstack((cal,query))
    y = full[:,0]
    k = n-n//20-1
    t = float(np.sort(y[:n])[k])
    calls = {P:y>t}
    steps = {P:np.full(len(y),3,np.int8)}
    visible = {}
    cuts = {P:dict(cut=t)}
    for arm,axes in CASCADE.items():
        level = np.full(len(y),3,np.int8)
        meta = dict(cut=t)
        for axis in axes:
            j = AXES.index(axis)
            x = full[:,1+j]
            live = level==3
            pool = live[:n] if arm==SURV else np.ones(n,bool)
            lo = float(x[:n][pool & (y[:n]>=t)].min())
            hi = float(x[:n][pool & (y[:n]<=t)].max())
            check(lo<=hi,"lost a boundary witness")
            level[live & (x<lo)] = j
            level[live & (x>hi)] = 6-j
            meta.update({axis+"_lower":lo,axis+"_upper":hi,axis+"_live":int(live[:n].sum()),
                         axis+"_low":int((level[:n]==j).sum()),axis+"_high":int((level[:n]==6-j).sum())})
        calls[arm] = (level>3) | ((level==3) & calls[P])
        steps[arm] = level
        check(np.array_equal(calls[arm][:n],calls[P][:n])
              and (level[:n][y[:n]==t]==3).all(),"calibration drift")
        cuts[arm] = dict(**meta,cal_low=int((level[:n]<3).sum()),cal_high=int((level[:n]>3).sum()))
    first = np.full(len(y),3,np.int8)
    for arm in SINGLES:
        first = np.where(first==3,steps[arm],first)
    check(np.array_equal(first,steps[UNION]) and (abs(steps[SURV]-3)>=abs(first-3)).all(),
          "cascade ordering")

    x = full[:,RAW.index("d16")]
    gate = float(np.sort(x[:n])[(n-1)//2])
    upper = float(x[:n].max())
    low = x<gate
    use = low & bool(low[:n].any())
    early = x>upper
    calls[HIGH] = early | calls[P]
    steps[HIGH] = np.where(early,8,3)
    cuts[HIGH] = dict(cut=t,top=upper)
    for arm in QUANT:
        # Right ranks and both sorted columns come only from the same calibration side.
        u = -x if arm==REV else x
        value = np.empty_like(y)
        stage = np.full(len(x),3,np.int8)
        stage[use] = 7
        if use.any():
            ranks = np.searchsorted(np.sort(u[:n][low[:n]]),u[use],side="right")
            value[use] = np.sort(y[:n][low[:n]])[np.maximum(0,ranks-1)]
        if arm==TOP:
            stage[early] = 8
            value[early] = x[early]
        value[stage==3] = y[stage==3]
        cut = float(np.sort(value[:n])[k])
        calls[arm] = (stage==8) | (value>cut)
        visible[arm] = value
        steps[arm] = stage
        cuts[arm] = dict(cut=cut,parent_cut=t,gate=gate,top=upper if arm==TOP else None,
                         cal_l=int(low[:n].sum()),replaced=int(use[:n].sum()))
    check(np.array_equal(calls[TOP],early | calls[L]) and cuts[L]["cut"]==cuts[TOP]["cut"],
          "upper-tail intervention")
    for arm in ARMS:
        scores = visible.get(arm,y)[:n]
        old, new = calls[P][:n],calls[arm][:n]
        cuts[arm].update(cal_n=n,cal_fp=int(new.sum()),cal_up=int((new & ~old).sum()),
                         cal_down=int((old & ~new).sum()),cal_ties=int((scores==cuts[arm]["cut"]).sum()))
        check(cuts[arm]["cal_fp"]<=n//20,"calibration quota")
    return calls,steps,visible,cuts


def parent_arrays(z, rows, tag):
    """Index complete parent axes by name. Calibrators carry no query decisions."""
    names = list(z["methods"])
    active = np.array([r["role"]=="A" for r in rows])
    needed = (P,*CASCADE) if tag=="D117" else (P,"d16",*QUANT,HIGH)
    a = z["alarms"]
    check(np.array_equal(z["ids"],[r["id"] for r in rows]) and len(set(names))==len(names)
          and set(needed)<=set(names) and a.shape==(len(rows),len(names))
          and np.isin(a[active],[-1,1]).all() and (a[~active]==0).all(),"parent alarm axes")
    alarms = {arm:a[:,names.index(arm)]==1 for arm in needed}
    if tag=="D117":
        axes = list(z["rules"])
        s = z["levels"]
        check(len(axes)==len(set(axes)) and set(axes)==set(CASCADE)
              and s.shape==(len(rows),len(axes)) and (s[~active]==-1).all()
              and np.isin(s[active],np.arange(7)).all(),"cascade levels")
        return alarms,dict(zip(axes,s.T,strict=True)),{}
    check(tag=="D116","unknown parent")
    s,v = z["stage"],z["visible"]
    mask = active[:,None] & np.array([k.startswith("e116_") for k in names])
    check(s.shape==v.shape==a.shape and (s[~mask]==-1).all() and np.isnan(v[~mask]).all()
          and np.isin(s[mask],[0,1,2]).all() and np.isfinite(v[mask]).all(),"visible quantile axes")
    steps = {arm:np.where(active,np.array([7,3,8])[s[:,names.index(arm)]],-1) for arm in QUANT}
    return alarms,steps,{arm:v[:,names.index(arm)] for arm in QUANT}


def verify_a(parents, ai, q, calls, steps, visible):
    for name,(alarms,levels,values) in parents.items():
        for actual,old in ((calls,alarms),(steps,levels),(visible,values)):
            for arm,axis in old.items():
                check(np.array_equal(actual[arm][q],axis[ai]),f"{name} replay mismatch {arm}")


def read_table(path, names):
    index = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] in names:
                key = r["dataset"],r["product"],r["arm"]
                check(key not in index,"duplicate parent row")
                index[key] = r
    return index


def inputs(st,am,state):
    cfg = state["config"]
    names = cfg["aliases"]
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
          cfg==config(state["name"],aliases=names),"CPU study scope")
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in cfg["samples"]},"manifest drift")
    meta = {}
    for j,key in enumerate(PARENTS):
        tag = names[key]
        root,f,status,_ = st.info(tag)
        check(root.name==state["parents"][j] and status["receipt"]==state["receipts"][tag],"parent")
        meta[key] = f
        if key=="R106":
            continue
        check(f["name"]==tag and f["run_id"]==root.name and f["config_hash"]==
              st.digest([f["config"],f["samples"],f["code"],f["receipts"]])==
              st.get(root/"receipt.json")["config_hash"],"parent study signature")
        check(all(f["samples"][k]==state["samples"][k] for k in ("A","calibration")),"parent cohort")
        keys = {"D106":("source_gap.py","normal_exchange.py"),
                "D116":("quantile_review.py","quantile_route.py","one_branch.py"),
                "D117":("cascade_review.py","cascade_exit.py","tail_exit.py")}[key]
        check(all(f["code"][k]==state["code"][k] for k in (*keys,"paired.py","action_matrix.py")),
              "parent code drift")
    origin = meta["D106"]
    check(origin["samples"]==state["samples"] and
          origin["receipts"].get(names["R106"])==state["receipts"][names["R106"]],"R106 lineage")
    for tag in ("D116","D117"):
        check(all(meta[tag]["receipts"][k]==origin["receipts"][k] for k in ("D95","D96")),
              "D95/D96 lineage")
    check(meta["D116"]["receipts"]["D112"]==meta["D117"]["receipts"]["D112"],"single exits")
    check(meta["D117"]["config"]["rules"]=={a:list(v) for a,v in CASCADE.items()} and
          all(meta["D116"]["config"]["rules"][a]==["d16",P,"L",a==REV,a==TOP]
              for a in QUANT),"registered rules")
    # D106 itself must have accepted the selected R106, including any retry.
    rows,scores,dev,z,prior,d103,excluded = sg.load(st,am,origin)
    manifest = st.get(st.path_for(names["D106"],"out/summary.json"))
    check(excluded==manifest["exclusions"] and manifest["receipts"]==origin["receipts"],
          "D106 source exclusions")
    parents, old = {},{}
    for key in ("D116","D117"):
        with np.load(st.path_for(names[key],"out/alarms.npz"),allow_pickle=False) as h:
            parents[key] = parent_arrays(h,rows,key)
        old[key] = read_table(st.path_for(names[key],"out/cuts.csv"),QUANT if key=="D116" else CASCADE)
    old["D106"] = read_table(st.path_for(names["D106"],"out/products.csv"),RAW)
    old["D103"] = {k:r for k,r in d103.items() if k[2] in RAW}
    idx = [sg.ARM.index(a) for a in RAW]
    return rows,scores[:,idx],dev,z[:,idx],prior[:,idx],parents,old,manifest["support"],excluded


def check_origin(key,old,cal,query,prior,ai,ci,normal,dev,groups):
    """Recreate all four raw cuts and alarm bits. Abnormal rows are witnesses only."""
    cut = np.sort(cal,axis=0)[len(cal)-1-len(cal)//20]
    flags = query>cut
    check(np.array_equal(prior[ai],flags[:len(ai)].astype(np.int8)*2-1) and not prior[ci].any(),
          "D102a original A mismatch")
    for j,arm in enumerate(RAW):
        a = old["D103"].pop((*key,arm))
        b = old["D106"].pop((*key,arm))
        check(float(a["cut"])==cut[j]==float(b["first_cut"]),"original cut")
        for col,v in (("cal_n",len(cal)),("cal_fp",(cal[:,j]>cut[j]).sum()),
                      ("cal_ties",(cal[:,j]==cut[j]).sum())):
            check(int(a[col])==v==int(b["first_ties" if col=="cal_ties" else col]),"calibration source")
        check(int(a["groups"])==groups==int(b["a_groups"]) and
              int(b["included"])==int(bool(len(normal) and len(dev))),"common products")
        for name,ix in (("a",normal),("dev",dev)):
            u,v = flags[ix,j],flags[ix,0]
            for column,legacy,value in (("n","n",len(ix)),("fp","fp",u.sum()),("both","both_fp",(u&v).sum()),
                    ("only","arm_only",(u&~v).sum()),("p61_only","p61_only",(v&~u).sum())):
                check(value==int(b[name+"_"+column]) and (name!="a" or value==int(a[legacy])),
                      "D106/D103 paired counts")
    return flags


def check_cuts(key,old,cuts):
    # Parent CSV fields are rendered to seven significant digits. Never feed
    # displayed cuts into a decision. Exact alarm and stage checks are separate.
    for tag,arms in (("D117",CASCADE),("D116",QUANT)):
        for arm in arms:
            r = old[tag].pop((*key,arm))
            for col,value in cuts[arm].items():
                if tag=="D117" and col in ("cal_up","cal_down"):
                    continue
                text = "" if value is None else format(value,".7g") if isinstance(value,float) else str(value)
                check(text==r[col],f"{tag} cut mismatch {key} {arm} {col}")


CHANNELS = ("fp","ref_fp","added","removed","net")


def movements(a,b):
    up,down = a & ~b,b & ~a
    return np.stack((a,b,up,down,up.astype(np.int8)-down),axis=-1).astype(np.int32)


def draw(rows,events,rng):
    """Draw complete physical groups, including mixed ones, then retain normal members."""
    keep = np.array([not r["label"] for r in rows],bool)
    check(keep.any() and events.shape[0]==len(rows),"empty source")
    w = p.weights(rows,rng)[0][:p.BASE,keep]
    mass = w.sum(axis=1)
    check((mass>0).all() and (w[0]==1).all(),"empty normal resample")
    obs = events[keep]
    hits = w.astype(np.int64) @ obs.reshape(len(obs),-1)
    return hits.reshape((p.BASE,*events.shape[1:]))/mass[:,None,None]


def path_counts(meta,source,idx,calls,steps):
    """Counts of complete first-stop pairs. The reference can stop earlier or later."""
    for a,b in PAIRS:
        levels = steps[a][idx]*len(PATHS)+steps[b][idx]
        for code in np.unique(levels):
            u,v = divmod(int(code),len(PATHS))
            take = idx[levels==code]
            left,right = calls[a][take],calls[b][take]
            yield dict(**meta,source=source,candidate=a,reference=b,first=PATHS[u],
                       ref_first=PATHS[v],n=len(take),normal=int((~left).sum()),
                       **dict(zip(CHANNELS,movements(left,right).sum(0).tolist(),strict=True)))


def cells(arm,ref,counts):
    out = dict(candidate=arm,reference=ref)
    for prefix,values in zip(("a","dev"),counts,strict=True):
        for k,v in zip(CHANNELS,values,strict=True):
            out[prefix+"_"+k] = None if v is None else int(v)
    return out


def interval(a,d):
    """Rates in percent. Effect and difference of effects in percentage points."""
    series = {}
    for i,k in enumerate(CHANNELS):
        series["a_"+k] = a[:,i]
        series["dev_std_"+k] = d[:,i]
        series["did" if k=="net" else "gap_"+k] = a[:,i]-d[:,i]
    keys = list(series)
    z = np.column_stack(list(series.values()))*100
    lo,hi = np.percentile(z[1:],[2.5,97.5],axis=0)
    return {key+"_"+label:float(value) for label,arr in (("pp",z[0]),("lo",lo),("hi",hi))
            for key,value in zip(keys,arr,strict=True)}


def rollup(dataset,parts):
    """Fix product composition at original A. Deletion signs use exact rational counts."""
    check(len(parts)>1,"need multiple common products")
    n = sum(v[0] for v in parts.values())
    m = sum(v[1] for v in parts.values())
    counts = sum(v[2] for v in parts.values())
    rates = sum(v[0]*v[3] for v in parts.values())/n
    compact,leave = [],[]
    for j,(a,b) in enumerate(PAIRS):
        row = dict(dataset=dataset,common=len(parts),a_n=n,dev_n=m,
                   **cells(a,b,counts[:,j]),**interval(*rates[:,:,j]))
        aa = int(counts[0,j,-1])
        dd = sum(Fraction(int(c[1,j,-1])*na,nd) for na,nd,c,_ in parts.values())
        check(abs(row["did_pp"]-100*float(aa-dd)/n)<1e-10,"standardization mismatch")
        row.update(a_net_pp=100*aa/n,dev_std_net_pp=100*float(dd)/n,did_pp=100*float(aa-dd)/n)
        compact.append(row)
        for prod,(na,nd,c,_) in parts.items():
            u = aa-int(c[0,j,-1])
            v = dd-Fraction(int(c[1,j,-1])*na,nd)
            factor = 100/(n-na)
            leave.append(dict(dataset=dataset,candidate=a,reference=b,omitted=prod,a_n=n-na,dev_n=m-nd,
                a_net_pp=factor*u,dev_std_net_pp=factor*float(v),did_pp=factor*float(u-v),
                all_did_pp=100*float(aa-dd)/n,reversed=int((u-v)*(aa-dd)<0),
                a_reversed=int(u*aa<0),dev_reversed=int(v*dd<0),zero=int(u==v)))
    return compact,leave


def analyze(rows,scores,dev,z,prior,parents,old,support,products,stop):
    groups = p.bucket(range(len(dev)),lambda i:p.product(dev[i]))
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    by_ds = defaultdict(dict)
    tables = defaultdict(list)
    for d,b,ai,ci in products:
        stop()
        key = d,b
        ix = groups.pop(key,[])
        q,c,new = ([pool[i] for i in loc] for pool,loc in ((rows,ai),(rows,ci),(dev,ix)))
        check(all(p.product(r)==key and r["role"]==role and (role=="A" or not r["label"])
                  for role,rs in (("A",q),("calibration",c),(sg.ROLE,new)) for r in rs),"product mismatch")
        left = np.flatnonzero([not r["label"] for r in q])
        right = np.arange(len(new))+len(q)
        n,m = len(left),len(right)
        g = len({q[i]["group_id"] for i in left})
        check(n>0 and (m==0)==(key==("MVTec","toothbrush")),"common product drift")
        cal = scores[ci]
        query = np.vstack((scores[ai],z[ix]))
        original = check_origin(key,old,cal,query,prior,ai,ci,left,right,g)
        calls,steps,visible,cuts = replay(cal,query)
        check(np.array_equal(original[:,0],calls[P][len(c):]),"P61 source drift")
        calls["d16"] = np.r_[cal[:,2]>np.sort(cal[:,2])[len(c)-1-len(c)//20],original[:,2]]
        verify_a(parents,ai,slice(len(c),len(c)+len(q)),calls,steps,visible)
        check_cuts(key,old,cuts)
        meta = dict(dataset=d,product=b,included=int(m>0))
        for arm in ARMS:
            tables["cuts"].append(dict(**meta,arm=arm,**cuts[arm]))
        for source,idx in (("A",len(c)+left),(sg.ROLE,len(c)+right),("calibration",np.arange(len(c)))):
            tables["paths"].extend(path_counts(meta,source,idx,calls,steps))
        events = np.stack([movements(calls[a],calls[ref]) for a,ref in PAIRS],axis=1)[len(c):]
        total = events[left].sum(0)
        if m:
            raw = np.stack((total,events[right].sum(0)))
            rate = np.stack((draw(q,events[:len(q)],rng[0]),draw(new,events[right],rng[1])))
            check(b not in by_ds[d],"duplicate common product")
            by_ds[d][b] = n,m,raw,rate
        for j,(a,ref) in enumerate(PAIRS):
            pair = raw[:,j] if m else (total[j],[None]*len(CHANNELS))
            tables["products"].append(dict(**meta,a_n=n,dev_n=m,a_groups=g,dev_groups=m,
                 **cells(a,ref,pair),**(interval(*rate[:,:,j]) if m else {})))
    check(not groups and not any(old.values()) and set(by_ds)==set(support),"unmatched evidence")
    for d,parts in by_ds.items():
        rows_d = [r for r in tables["products"] if r["dataset"]==d]
        cohort = [r for r in rows_d if (r["candidate"],r["reference"])==(SURV,P)]
        den = sum(a[0] for a in parts.values())
        expected = dict(excluded=[r["product"] for r in cohort if not r["included"]],
                        common=len(parts),a_total=sum(r["a_n"] for r in cohort),a_used=den,
                        dev_used=sum(v[1] for v in parts.values()))
        check(all(support[d][k]==v for k,v in expected.items()),"D106 support drift")
        for r in rows_d:
            r["weight"] = r["a_n"]/den if r["included"] else 0.
        summary,leave = rollup(d,parts)
        tables["compact"].extend(summary)
        tables["leave_one"].extend(leave)
    return tables


def main(path):
    import study as st
    import action_matrix as am
    from tables import output
    path = Path(path)
    state = st.get(path)
    rows,scores,dev,z,prior,parents,old,support,excluded = inputs(st,am,state)
    tables = analyze(rows,scores,dev,z,prior,parents,old,support,am.grouped(rows),st.check_stop)
    check(set(tables)==set(TABLES) and len(tables["products"])==27*len(PAIRS),"output coverage")
    out = path.parent/"out"
    out.mkdir()
    for key in TABLES:
        output(out,key,tables[key])
    p.write(out/"summary.json",dict(name=state["name"],retrospective=True,primary=[SURV,P],
            seed=p.SEED,resamples=p.REPS,fixed_calibration=True,support=support,exclusions=excluded,
            parents=state["parents"],receipts=state["receipts"],samples=state["samples"],
            verified_A=sum(r["role"]=="A" for r in rows),sources=list(RAW),dev_images=len(dev),
            tables={k:len(v) for k,v in tables.items()},
            outputs={f.name:st.sha(f) for f in sorted(out.iterdir())}))
    check({f.name for f in out.iterdir()}==set(state["config"]["outputs"]),"output names")
    print(support,flush=True)


def export(tag):
    from reference_tables import Export
    check(re.fullmatch(r"D119[a-zA-Z0-9_-]*",tag),"D119 exports only")
    obj = Export(tag)
    meta = obj.source(tag,"summary.json")
    check(meta["name"]==tag and meta["primary"]==[SURV,P],"wrong study")
    for key in TABLES:
        obj.add(key,obj.source(tag,key+".csv"))
    obj.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        import study as st
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
