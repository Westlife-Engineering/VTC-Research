"""Pure final-screen checks for one complete, accepted paired.py summary."""
from __future__ import annotations

import math
from numbers import Real


DATA = ("VisA","MVTec")
LIMITS = {"tiny_recall":-2.0,"recall":-2.0,"fpr":1.0}
TIMES = ("p50","p95")
PROGRESS = ("tiny","fpr","p50","structure")
EPS = 1e-10


class Missing(ValueError):
    """Absent evidence cannot support a decision."""


def _require(test,why):
    if not test:
        raise ValueError(why)


def _value(x,key):
    if x is None or key not in x or x[key] is None:
        raise Missing(str(key))
    return x[key]


def _number(v):
    _require(isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v),"invalid number")
    return v


def _count(v):
    _require(_number(v)>=0 and int(v)==v,"invalid count")
    return int(v)


def _same(a,b,label):
    _require(math.isclose(_number(a),_number(b),rel_tol=0.,abs_tol=EPS),label)


def _index(summary,table,*keys):
    out = {}
    for row in _value(summary,table):
        index = tuple(_value(row,k) for k in keys)
        _require(index not in out,f"duplicate {table} {index}")
        out[index] = row
    return out


def _pass(v,limit,lower,ratio=False):
    return v>=limit-EPS if lower else v<=limit+(0. if ratio else EPS)


def _criterion(cell,limit,lower,*,ratio=False):
    """Keep numerical bounds and evidence sufficiency separate."""
    point = _number(_value(cell,"point"))
    lo,hi,valid = cell.get("lo"),cell.get("hi"),cell.get("valid")
    flags = []
    if valid is None or _count(valid)!=2000:
        flags.append("incomplete_resamples")
    if lo is None or hi is None:
        flags.append("missing_interval")
    else:
        _require(_number(lo)<=_number(hi),"reversed interval")
        if lo==hi:
            flags.append("degenerate_interval")
    if ratio:
        _require(point>0 and all(x is None or _number(x)>0 for x in (lo,hi)),"nonpositive time")
    extreme = lo if lower else hi
    return dict(point=point,lo=lo,hi=hi,valid=valid,limit=limit,direction="min" if lower else "max",
                point_pass=_pass(point,limit,lower,ratio),
                ci_pass=extreme is not None and _pass(_number(extreme),limit,lower,ratio),
                flags=flags,warnings=[])


def _deletions(row,low,high):
    row.update(delete_min=low,delete_max=high)
    if low is None or high is None:
        row["flags"].append("missing_group_deletion")
        return
    _require(_number(low)<=_number(high),"reversed deletion range")
    if any(_pass(z,row["limit"],row["direction"]=="min")!=row["point_pass"] for z in (low,high)):
        row["flags"].append("delete_group_unstable")


def _quality(q,support,ds,arm,m):
    entry = _value(q,(ds,arm))
    n = _count(_value(_value(entry,"denominator"),m))
    hits = _count(_value(_value(entry,"numerator"),m))
    info = _value(_value(support,(ds,)),m)
    _require(n==info["images"] and hits<=n,"quality denominator")
    if not n:
        raise Missing(f"{ds}/{m} absent")
    groups = _count(_value(info,"groups"))
    _require(0<groups<=n,"quality support")
    _same(_value(info,"step_pp"),100/n,"endpoint step")
    _same(_value(_value(entry,m),"point"),100*hits/n,"quality count and rate")
    return hits,n,groups


def _pair(pair,m,left,right):
    hits,n,groups = left
    _require((n,groups)==right[1:],"different denominators")
    limit = LIMITS[m]
    row = _criterion(_value(pair,m),limit,limit<0)
    _same(row["point"],100*(hits-right[0])/n,"paired point")
    tr = _value(_value(pair,"transitions"),m)
    won,lost = (_count(_value(tr,k)) for k in ("rescued","lost"))
    up,down = (lost,won) if m=="fpr" else (won,lost)
    _require(_value(tr,"n")==n and up-down==hits-right[0] and up<=hits and down<=n-hits,
             "inconsistent paired transitions")
    guard = _value(_value(pair,"guard"),m)
    changed = _count(_value(guard,"changed_groups"))
    _require(won+lost-(n-groups)<=changed<=min(groups,won+lost)
             and (changed>0)==(won+lost>0),"changed groups")
    _require(_value(guard,"point_pass")==row["point_pass"],"point guard")
    if row["valid"]==2000 and not any(k is None for k in (row["lo"],row["hi"])):
        _require(_value(guard,"ci_pass")==row["ci_pass"],"interval guard")
    row.update(n=n,groups=groups,step_pp=100/n,changed_groups=changed,rescued=won,lost=lost)
    _deletions(row,guard.get("delete_min"),guard.get("delete_max"))
    if changed<2:
        row["warnings"].append("few_changed_groups")
    if 100/n>abs(limit):
        row["flags"].append("coarse")
    for flag in _value(guard,"flags"):
        if flag!="few_changed_groups" and flag not in row["flags"]:
            row["flags"].append(flag)
    return row


def _equal_progress(pair,metric,partial):
    limit = 2. if metric=="tiny_recall" else -1.
    row = _criterion(_value(pair,metric),limit,limit>0)
    x,y = partial
    _same(row["point"],(x["point"]+y["point"])/2,"equal-weight point")
    # Delete ONE group globally. The other dataset is unchanged.
    def bound(key,extreme):
        if x.get(key) is None or y.get(key) is None:
            return None
        return extreme(x[key]+y["point"],x["point"]+y[key])/2
    _deletions(row,bound("delete_min",min),bound("delete_max",max))
    return row


def _clock(times,arm):
    a,b,mix = (_value(times,(ds,arm)) for ds in (*DATA,"mixed"))
    for r in (a,b,mix):
        images,groups,obs,tail = (_count(_value(r,k)) for k in
                                  ("images","groups","observations","p95_tail_groups"))
        _require(0<tail<=groups<=images and obs==2*images,"time support")
        _require(0<_number(_value(r["p50"],"point"))<=_number(_value(r["p95"],"point")),"quantiles")
    _require(max(a["images"],b["images"])<=100 and
             all(a[k]+b[k]==mix[k] for k in ("images","groups","observations")),"fixed mixture")
    return mix


def _ratio(pair,metric,left,right,cap):
    row = _criterion(_value(pair,metric),cap,False,ratio=True)
    _same(row["point"],left[metric]["point"]/right[metric]["point"],"paired ratio")
    unstable = (pair.get("delete_unstable") or {}).get(metric)
    if unstable is None:
        row["flags"].append("missing_group_deletion")
    else:
        _require(isinstance(unstable,list) and set(unstable)<={.9,.95,1.05},"ratio deletion flags")
        if cap in unstable:
            row["flags"].append("delete_group_unstable")
    row.update(images=left["images"],groups=left["groups"],candidate_ms=left[metric]["point"],
               reference_ms=right[metric]["point"],delete_unstable=unstable,
               candidate_tail_groups=left["p95_tail_groups"],reference_tail_groups=right["p95_tail_groups"])
    return row


def _structure(proof,clocks,candidate,parent):
    if not proof or proof.get("verified") is not True:
        raise Missing("verified structural comparison")
    before,after = _value(proof,"parent"),_value(proof,"candidate")
    keys = ("branches","layers","parameters","resident_bytes")
    for item,arm in ((before,parent),(after,candidate)):
        for k in keys:
            _count(_value(item,k))
        _require(item["resident_bytes"]==_value(clocks[arm],"resident_bytes"),"resident bytes")
    removed = _value(proof,"removed")
    _require(isinstance(removed,list) and all(type(s) is str and s.strip() for s in removed),"removal proof")
    hits = [k for k in keys[:3] if after[k]<before[k]]
    increases = [k for k in keys if after[k]>before[k]]
    if hits and not removed:
        raise Missing("removed path or parameter")
    passed = bool(hits) and not increases
    return dict(point_pass=passed,ci_pass=None,flags=[],warnings=[],decreased=hits,increased=increases,
                evidence=proof)


def _missing(reason):
    return dict(point_pass=None,ci_pass=None,flags=["missing: "+str(reason)],warnings=[])


def _grade(row):
    row["robust"] = bool(row["point_pass"] and not row["flags"] and row["ci_pass"] is not False)
    return row


def _assess(summary,*,candidate,parent,anchors,static,resize,scale_matched,parent_progress,
            structure,merger,p61,full,merger_progress):
    split = _value(summary,"split")
    _require(split in ("A","B") and _value(summary,"seed")==42 and _value(summary,"resamples")==2000,
             "paired protocol")
    _require(parent_progress in (*PROGRESS,None) and merger_progress in PROGRESS[:3],"progress rule")
    if split=="B" and parent_progress is None:
        raise Missing("frozen parent progress")
    _require(candidate not in (parent,p61,full,merger,resize) and len({p61,full,merger})==3,"invalid comparison")
    _require(not isinstance(anchors,str) and not isinstance(static,str),"arm lists")
    anchors,static = set(anchors),set(static)
    if "AP192" not in anchors:
        raise Missing("AP192 anchor")
    _require(bool(static) and candidate not in static and static<=(anchors|{parent}),"static arms")
    _require(type(scale_matched) is bool,"normal scale match required")
    required = anchors|{candidate,parent,p61,full,merger,resize}
    design = _value(summary,"design")
    for key in ("arms","timed_arms"):
        roster = _value(design,key)
        _require(len(set(roster))==len(roster),"duplicate arms")
        if not required<=set(roster):
            raise Missing(f"{key}: {sorted(required-set(roster))}")
    q = _index(summary,"quality","dataset","arm")
    support = _index(summary,"support","dataset")
    times = _index(summary,"timing","dataset","arm")
    pairs = _index(summary,"pairs","dataset","candidate","reference")
    ratios = _index(summary,"ratios","dataset","candidate","reference")
    clocks = {a:_clock(times,a) for a in sorted(required)}
    base = clocks[candidate]
    scores = {(d,a,m):_quality(q,support,d,a,m) for d in DATA for a in required for m in LIMITS}
    for row in clocks.values():
        _require(all(row[k]==base[k] for k in ("images","observations","groups")),"timing support drift")
    refs = list(dict.fromkeys((parent,p61,merger)))
    declared = {tuple(x) for x in _value(design,"pairs")}
    for a in (*refs,full):
        if (candidate,a) not in declared:
            raise Missing(f"undeclared pair {candidate}/{a}")
    checks = []
    evidence = {}

    def guarded(f,*args):
        try:
            return _grade(f(*args))
        except (Missing,KeyError) as error:
            return _grade(_missing(error))

    def quality(ref,d,m):
        pair = _value(pairs,(d,candidate,ref))
        return _pair(pair,m,scores[d,candidate,m],scores[d,ref,m])

    def clock(ref,m,cap):
        pair = _value(ratios,("mixed",candidate,ref))
        return _ratio(pair,m,base,clocks[ref],cap)

    for a in refs:
        for d in DATA:
            for metric in LIMITS:
                r = guarded(quality,a,d,metric)
                evidence[a,d,metric] = r
                checks.append(dict(kind="quality",reference=a,dataset=d,metric=metric,**r))
    for a in dict.fromkeys((parent,merger,full)):
        for metric in TIMES:
            limit = .9 if a==full and metric=="p50" else 1.05
            r = guarded(clock,a,metric,limit)
            checks.append(dict(kind="time",reference=a,dataset="mixed",metric=metric,**r))

    def improvement(ref,key):
        if key=="structure":
            return _structure(structure,clocks,candidate,parent)
        if key=="p50":
            return clock(ref,key,.95)
        metric = "tiny_recall" if key=="tiny" else "fpr"
        return _equal_progress(_value(pairs,("equal",candidate,ref)),metric,
                               [evidence[ref,d,metric] for d in DATA])

    progress = []
    alternatives = []
    for role,a,selected in (("parent",parent,parent_progress),("merger",merger,merger_progress)):
        keys = PROGRESS if role=="parent" else PROGRESS[:3]
        options = {}
        for key in keys:
            r = guarded(improvement,a,key)
            progress.append(dict(role=role,reference=a,metric=key,selected=selected==key,**r))
            if selected is None or selected==key:
                options[key] = r
        alternatives.append(list(options.values()))

    # A frozen scale which is only a neighbor remains visible, even if unmatched.
    ratio = clocks[resize]["p50"]["point"]/base["p50"]["point"]
    matched = scale_matched and abs(ratio-1)<=.05+1e-12
    dominance = []
    for a in sorted(static|{resize}):
        comparable = a!=resize or matched
        wins,losses = [],[]
        deltas = {}
        for d in DATA:
            for m in LIMITS:
                v,n,_ = scores[d,a,m]
                x = v-scores[d,candidate,m][0]
                deltas[d+"_"+m] = 100*x/n
                signed = -x if m=="fpr" else x
                if signed:
                    (wins if signed>0 else losses).append(d+"_"+m)
        for m in TIMES:
            x = clocks[a][m]["point"]-base[m]["point"]
            deltas[m+"_ms"] = x
            if x:
                (wins if x<0 else losses).append(m)
        dominance.append(dict(arm=a,comparable=comparable,strictly_better=wins,strictly_worse=losses,
                              dominates=bool(comparable and wins and not losses),anchor_minus_candidate=deltas))
    dominated = any(r["dominates"] for r in dominance)
    requirements = [[r] for r in checks]+alternatives
    # A disjunction is false only if every eligible alternative is demonstrably false.
    failed = any(all(r["point_pass"] is False for r in opts) for opts in requirements)
    point = all(any(r["point_pass"] for r in opts) for opts in requirements)
    conservative = all(any(r["point_pass"] and r["ci_pass"] is not False for r in opts)
                       for opts in requirements)
    stable = all(any(r["robust"] for r in opts) for opts in requirements)
    if dominated or failed:
        status = "failed"
    elif not point:
        status = "incomplete"
    elif split=="A":
        status = "screen_pass"
    else:
        status = "confirmed" if stable else "unconfirmed"
    worst = [evidence[p61,d,"tiny_recall"].get("point") for d in DATA]
    return dict(split=split,candidate=candidate,parent=parent,merger=merger,p61=p61,full=full,
                anchors=sorted(anchors),status=status,point_pass=point and not dominated,
                conservative_pass=conservative and not dominated,robust=stable and not dominated,
                confirmed=status=="confirmed",parent_progress=parent_progress,merger_progress=merger_progress,
                checks=checks,progress=progress,dominance=dominance,dominated=dominated,
                resize=resize,scale_matched=scale_matched,resize_ratio=ratio,resize_matched=matched,
                worst_tiny_pp=min(worst) if None not in worst else None,mixed_p50_ms=base["p50"]["point"])


def assess(summary,*,candidate,parent,anchors,static,resize,scale_matched,
           parent_progress=None,structure=None,merger="merger-only",p61="P61-160510",
           full="Full",merger_progress="tiny"):
    """One already-accepted paired.py summary. No file access or candidate selection.

    A can expose all four parent alternatives. B must name the precommitted one.
    Missing evidence never confirms. Contradictory inputs raise ValueError.
    """
    try:
        return _assess(summary,candidate=candidate,parent=parent,anchors=anchors,static=static,
                       resize=resize,scale_matched=scale_matched,parent_progress=parent_progress,
                       structure=structure,merger=merger,p61=p61,full=full,merger_progress=merger_progress)
    except (Missing,KeyError) as error:
        return dict(split=summary.get("split"),candidate=candidate,parent=parent,status="incomplete",
                    point_pass=False,conservative_pass=False,robust=False,confirmed=False,
                    missing=str(error),checks=[],progress=[],dominance=[])


def ranking(reports,parameters):
    """Development only. Caller must supply the entire frozen roster and parameter ledger."""
    _require(reports and all(r["split"]=="A" for r in reports),"development only")
    _require(len({r["candidate"] for r in reports})==len(reports),"duplicate candidate")
    if any(r["status"]=="incomplete" for r in reports):
        raise Missing("incomplete comparison")
    keys = []
    for r in reports:
        if r["status"]=="screen_pass":
            arm = r["candidate"]
            keys.append((-r["worst_tiny_pp"],r["mixed_p50_ms"],_count(_value(parameters,arm)),arm))
    return [x[-1] for x in sorted(keys)]
