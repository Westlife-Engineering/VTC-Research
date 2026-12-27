"""S122. Paired task scores on two native grids. No masks or cross-grid cell arithmetic."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

from control import E, get, put, sha
from designs import FULL, P, M, AP, OUTPUTS
import paired as p
import study as st
import tables


R, V = "r69_mad", "resize616"
LF, UB = "X_RO_2_FO", "X_OO_8_FO"
ACTION = {"L":LF,"H":UB}
MATCH, FRACTION, CROSS = "r122_match","r122_fraction","r122_cross"
LOW, HIGH, STATIC = "r122_L","r122_H","r122_A"
G672, G616 = "r122_gate672","r122_gate616"
RAW = (MATCH,FRACTION,CROSS,LOW,HIGH,STATIC)
NEW = (*RAW,G672,G616)
ORIGINAL = (FULL,P,M,"ag","A192",AP,"uniform",LF,UB)
BASE = (*ORIGINAL,R,V)
ALL = (*NEW,*BASE)
SMALL = (*RAW,G672,V)
FIXED = {LF:"L",UB:"H",LOW:"L",HIGH:"H"}
FACTORS = {
    "resolution_gate":[R,G672,G616,MATCH],
    "resolution_r69_full":[FULL,V,R,MATCH],
    "resolution_lf_ub":[LF,LOW,UB,HIGH],
    "resolution_r69_A192":["A192",STATIC,R,MATCH],
}
GATE_PAIRS = ((MATCH,R),(G672,R),(G616,R),(MATCH,G672),(MATCH,G616),
              (FRACTION,MATCH),(CROSS,MATCH),(FRACTION,R),(CROSS,R))
CHECKS = {"S01":ORIGINAL,"S66":(R,),"SV00":(V,)}
PROVEN = {R:"r66_typical_uen_mad"}
COVER = p.METRICS[4:]
MASK_EVENTS = ("all_missed","ref_all_missed","gained_all","lost_all","all_gain_loss")


def budget(a):
    return 0 if a in (FULL,V) else 161 if a==FRACTION else 192


def design():
    pairs = [(a,b) for a in NEW for b in ALL if a!=b]
    pairs += [(R,b) for b in (FULL,"A192",LF,UB,P,M,AP,"ag","uniform",V)]
    pairs += [(V,FULL),(UB,LF),(LF,UB)]
    obj = dict(arms=list(ALL),pairs=[list(t) for t in pairs],
               budgets={a:budget(a) for a in ALL},factorials={k:list(v) for k,v in FACTORS.items()})
    p.design(obj)
    assert set(GATE_PAIRS)<=set(pairs)
    return obj


def config(name="S122",parent="R122"):
    pred = ["R01","R69","V00",parent]
    assert len(set(pred))==4
    return dict(name=name,kind="score-only",program="resolution_score.py",
                decision="records/R122.md",design="configs/"+name+"_design.json",
                parents=[*pred,*CHECKS],pred=pred,samples=["A","calibration"],
                code=["designs.py","paired.py","test_paired.py","STATS.md","tables.py",
                      "test_resolution_score.py","RESOLUTION_SCORE.md"],
                outputs=[*OUTPUTS,"gate_flow.csv","transfer.csv"],reserve_bytes=3_000_000_000)


class Reading(NamedTuple):
    signature: tuple
    order: bytes                 # validated uint16 priority, independent of LM order
    selected: bytes              # ascending uint16 source cell IDs
    position: bytes
    active: bytes | None
    score: float
    yes: float
    no: float
    branch: str
    action: str
    gate: str | None
    pool: float | None
    cut: float | None

    def readout(self):
        return (self.position,self.score,self.yes,self.no)


def _hash(s):
    assert isinstance(s,str) and len(s)==64
    x = bytes.fromhex(s)
    assert len(x)==32
    return x


def verify(sample,row):
    """Check an authenticated source row without loading target cells or using any coverage."""
    a = row["arm"]
    assert a in (*RAW,*BASE)
    assert all(sample[k]==row[k] for k in ("id","role","sha256"))
    assert all(sample[k]==row[k] for k in ("dataset","product","group_id","label","tiny") if k in row)
    side = 22 if a in SMALL else 24
    k = budget(a)
    assert row["n"]==side**2 and row["grid"]==[side,side] and row["text_rows"]==37
    assert type(row["k"]) is int and row["k"]==(k or side**2)
    order,sel = row["order"],row["selected"]
    for ids in (order,sel):
        assert type(ids) is list and len(ids)==k and all(type(i) is int and 0<=i<side**2 for i in ids)
    assert len(set(order))==k and sel==sorted(order)
    sig = tuple(_hash(row[f]) for f in ("visual_hash","position_hash_full","ids_hash","mask_hash"))
    pos = _hash(row["position_hash"])
    active = _hash(row["active_sha"]) if "active_sha" in row else None
    if k==0:
        assert pos==sig[1]
    score,yes,no = (row[x] for x in ("score","yes","no"))
    assert all(type(x) in (int,float) and math.isfinite(x) for x in (score,yes,no))
    assert score==yes-no and max(yes,no)<=0
    branch,action = row["branch"],row["action"]
    assert isinstance(branch,str) and branch and isinstance(action,str) and action
    gate = pool = cut = None
    if a in RAW:
        gate,pool,cut = row["gate"],row["gate_pool"],row["gate_cut"]
        assert all(type(x) in (int,float) and math.isfinite(x) for x in (pool,cut))
        assert gate==("H" if pool>=cut else "L")
        if a==STATIC:
            assert (branch,action)==("single","A192")
        else:
            assert branch==FIXED.get(a,gate) and action==ACTION[branch]
    elif a==R:
        z = row["signals"]
        assert all(math.isfinite(z[v]) for v in ("pool","cut"))
        pool,cut = z["pool"]/8,z["cut"]/8
        gate = "H" if pool>=cut else "L"
        assert branch==gate and action==ACTION[gate]
    elif a not in (P,M):
        assert branch=="single" and action==a
    pack = lambda ids:np.asarray(ids,dtype="<u2").tobytes()
    return Reading(sig,pack(order),pack(sel),pos,active,score,yes,no,branch,action,gate,pool,cut)


def assemble(records):
    """Validate both real gates. Only the choice bit is allowed to cross grids."""
    assert set(records)==set((*BASE,*RAW))
    prompts,inputs,content = {},{},{}
    for a,r in records.items():
        grid = 22 if a in SMALL else 24
        assert prompts.setdefault(grid,r.signature)==r.signature
        key = grid,r.selected
        assert inputs.setdefault(key,r.readout())==r.readout()
        if r.active is not None:
            assert content.setdefault(key,r.active)==r.active
    old,small,cross = (records[a].gate for a in (R,MATCH,CROSS))
    assert all(g in ACTION for g in (old,small,cross))
    assert records[R].cut==records[CROSS].cut
    for a in (FRACTION,LOW,HIGH,STATIC):
        assert records[a][-3:]==records[MATCH][-3:]
    new_fixed = {"L":LOW,"H":HIGH}
    for gate,source in ((R,ACTION[old]),(MATCH,new_fixed[small])):
        chosen,fixed = records[gate],records[source]
        assert chosen.action==fixed.action and chosen.order==fixed.order and chosen.selected==fixed.selected
        assert chosen.readout()==fixed.readout() and chosen.signature==fixed.signature
        assert chosen.active==fixed.active
    short,matched = records[FRACTION],records[MATCH]
    assert short.action==matched.action and short.order==matched.order[:2*budget(FRACTION)]
    arms = {a:(r.score,FIXED.get(a,r.branch)) for a,r in records.items()}
    arms[G672] = (records[new_fixed[old]].score,old)
    arms[G616] = (records[ACTION[small]].score,small)
    # At the two matching corners all four scores reduce to two verified readings.
    if old==small:
        assert arms[G672]==arms[MATCH] and arms[G616]==arms[R]
    return arms,(old,small,cross)


def load(tags,samples):
    assert tags[:3]==["R01","R69","V00"] and len(tags)==4
    by_id = {sid:{} for sid in samples}
    ignored = Counter()
    for tag,allowed in zip(tags,(ORIGINAL,(R,),(V,),RAW),strict=True):
        for path in st.select_paths([tag]):
            st.check_stop()
            for row in p.records([path]):
                sid,a = row["id"],row["arm"]
                assert sid in samples
                if a not in allowed:
                    assert tag in ("R01","R69") and a not in ALL
                    ignored[a] += 1
                    continue
                assert a not in by_id[sid]
                by_id[sid][a] = verify(samples[sid],row)
    pred = {a:{} for a in ALL}
    gates,cuts = {},{}
    for sid,s in samples.items():
        rec = by_id.pop(sid)
        arms,gates[sid] = assemble(rec)
        value = rec[R].cut,rec[MATCH].cut
        assert cuts.setdefault(p.product(s),value)==value
        for a,(score,branch) in arms.items():
            pred[a][sid] = score if s["role"]=="calibration" else (score,branch,None,None,None)
    assert not by_id and all(set(row)==set(samples) for row in pred.values())
    return pred,gates,dict(ignored)


def _drop_mask_events(r):
    for name in MASK_EVENTS:
        # paired emits false indicators for missing measurements. None is explicit.
        assert r[name]==0
        r[name] = None
    assert all(k not in r for k in ("selection_change","comparable_selection","added","displaced"))


class Cases:
    def __init__(self,stream):
        self.stream = stream

    def write(self,text):
        r = json.loads(text)
        _drop_mask_events(r)
        self.stream.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")


def task_only(summary,details):
    """Distinguish a missing grid-based quantity from an observed zero."""
    for batch in (summary,*details["products"]):
        for key in ("quality","pairs","effects"):
            for row in batch[key]:
                for m in COVER:
                    assert row[m]==dict(point=None,lo=None,hi=None,valid=0)
                    if key=="quality":
                        assert row["numerator"][m]==row["denominator"][m]==0
                        row["numerator"][m] = row["denominator"][m] = None
        for row in batch.get("branches",()):
            _drop_mask_events(row)
    for r in details["leave_product"]:
        assert all(r[m] is None for m in COVER)
    summary.update(coverage=None,hit=None,defect=None,selection_comparison=None)


def controls(summary,details):
    """Original registered outputs are the authority on all unmodified readouts."""
    data = {(r["dataset"],r["arm"]):r for r in summary["quality"]}
    assert set(data)=={(d,a) for d in ("VisA","MVTec") for a in ALL}
    current = {p.product(r):r for r in details["products"]}
    assert len(current)==len(details["products"])==27
    verified = {}
    for tag,arms in CHECKS.items():
        previous = get(st.path_for(tag,"out/summary.json"))
        assert previous["split"]=="A" and previous["seed"]==p.SEED and previous["resamples"]==p.REPS
        historical = {(r["dataset"],r["arm"]):r for r in previous["quality"]}
        for d in ("VisA","MVTec"):
            for a in arms:
                u,v = data[d,a],historical[d,PROVEN.get(a,a)]
                for metric in p.METRICS[:4]:
                    assert u[metric]==v[metric],(d,a,metric)
                    assert all(u[k][metric]==v[k][metric] for k in ("numerator","denominator"))
        products = get(st.path_for(tag,"out/details.json"))["products"]
        assert len(products)==len(current) and {p.product(z) for z in products}==set(current)
        for old in products:
            now = current[p.product(old)]
            a0 = {r["arm"]:r for r in old["quality"]}
            a1 = {r["arm"]:r for r in now["quality"]}
            for a in arms:
                source = PROVEN.get(a,a)
                assert old["thresholds"][source]==now["thresholds"][a],(tag,a,p.product(old))
                for metric in p.LIMIT:
                    assert a0[source]["numerator"][metric]==a1[a]["numerator"][metric]
        verified[tag] = dict(arms=list(arms),products=len(products),dataset_rows=2*len(arms))
    return verified


def threshold_index(details):
    return {p.product(z):{a:r["point"] for a,r in z["thresholds"].items()} for z in details["products"]}


def gate_flow(samples,pred,gates,summary,details):
    """Transitions for the two real gates, on A and separately in-sample calibration."""
    thresholds = threshold_index(details)
    groups = defaultdict(list)
    for sid,s in samples.items():
        old,new,_ = gates[sid]
        groups[s["dataset"],s["role"],p.label(s),old,new].append(sid)
    pairs = {(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    result = []
    for d in sorted({s["dataset"] for s in samples.values()}):
        for a,b in GATE_PAIRS:
            start = len(result)
            for role in ("A","calibration"):
                for kind in (("normal","tiny","other") if role=="A" else ("normal",)):
                    for old in ACTION:
                        for new in ACTION:
                            ids = groups[d,role,kind,old,new]
                            v = Counter()
                            for sid in ids:
                                s = samples[sid]
                                t = thresholds[p.product(s)]
                                x,z = pred[a][sid],pred[b][sid]
                                if role=="A":
                                    x,z = x[0],z[0]
                                parent,fixed,own = z>t[b],x>t[b],x>t[a]
                                # A gate-only substitution on the same branch cannot
                                # affect the common-threshold decision on that image.
                                if old==new and (a,b) in ((G616,R),(MATCH,G672)):
                                    assert x==z and parent==fixed
                                y = bool(s["label"])
                                v["ref_alarm"] += int(parent)
                                v["same_score"] += int(x==z)
                                v["cross_H"] += int(gates[sid][2]=="H")
                                v["cross_disagrees_match"] += int(gates[sid][2]!=new)
                                for prefix,base,now in (("fixed",parent,fixed),("own",parent,own),
                                                        ("recal",fixed,own)):
                                    v[prefix+"_rescued"] += int(base!=y and now==y)
                                    v[prefix+"_lost"] += int(base==y and now!=y)
                                v["fixed_alarm"] += int(fixed)
                                v["own_alarm"] += int(own)
                                v["cancelled"] += int(parent!=fixed and parent==own)
                            cols = ("ref_alarm","fixed_alarm","own_alarm","same_score","cross_H",
                                    "cross_disagrees_match","fixed_rescued","fixed_lost","own_rescued",
                                    "own_lost","recal_rescued","recal_lost","cancelled")
                            row = dict(dataset=d,role=role,size=kind,candidate=a,reference=b,
                                       gate672=old,gate616=new,n=len(ids),
                                       groups=len({samples[i]["group_id"] for i in ids}),
                                       **{k:v[k] for k in cols})
                            assert v["own_rescued"]-v["own_lost"] == (
                                v["fixed_rescued"]-v["fixed_lost"]+v["recal_rescued"]-v["recal_lost"])
                            result.append(row)
            pair = pairs[d,a,b]
            for metric,sizes in (("tiny_recall",("tiny",)),("recall",("tiny","other")),("fpr",("normal",))):
                rows = [r for r in result[start:] if r["role"]=="A" and r["size"] in sizes]
                total = lambda k:sum(r[k] for r in rows)
                assert pair["transitions"][metric]==dict(n=total("n"),rescued=total("own_rescued"),
                                                        lost=total("own_lost"))
                for k,record in (("own",pair),("fixed",pair["fixed_threshold"])):
                    if total("n"):
                        gap = 100*(total(k+"_alarm")-total("ref_alarm"))/total("n")
                        assert abs(record[metric]["point"]-gap)<1e-10
    return result


def transfer(samples,pred,summary,details):
    """Paired interval for retained tiny gain. No ratio or subtraction of marginal CIs."""
    arms = (MATCH,V,R,FULL)
    cuts = threshold_index(details)
    grouped = p.bucket(sorted(samples.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    rng,normal_rng = [np.random.default_rng(x) for x in np.random.SeedSequence(p.SEED).spawn(2)]
    count = defaultdict(dict)
    for d,k,role in sorted(grouped):
        if role!="A":
            continue
        query,cal = grouped[d,k,"A"],grouped[d,k,"calibration"]
        tiny = np.array([s["tiny"] for s in query],bool)
        w = p.weights(query,rng)[0][:p.BASE,tiny]
        wc = p.weights(cal,normal_rng)[0][:p.BASE]
        n = w.sum(1)
        hits = []
        for a in arms:
            raw = np.array([pred[a][s["id"]] for s in cal],float)
            t = p.thresholds(raw,wc)
            assert t[0]==cuts[d,k][a]
            scores = np.array([pred[a][s["id"]][0] for s in query if s["tiny"]],float)
            hits.append((w*(scores>t[:,None])).sum(1))
        count[d][k] = np.column_stack([n,*hits])
    pairs = {(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    effects = {r["dataset"]:r for r in summary["effects"] if
               r["factorial"]=="resolution_r69_full" and r["effect"]=="interaction"}
    result = []
    for d,parts in count.items():
        joint = sum(parts.values())
        values = 100*p.divide(joint[:,1:],joint[:,:1])
        small,old = values[:,0]-values[:,1],values[:,2]-values[:,3]
        assert p.interval(small)==pairs[d,MATCH,V]["tiny_recall"]
        assert p.interval(old)==pairs[d,R,FULL]["tiny_recall"]
        # Preserve the evaluator's arithmetic order in the exact regression.
        interaction = (values[:,0]-values[:,2])-(values[:,1]-values[:,3])
        assert p.interval(interaction)==effects[d]["tiny_recall"]
        margin = small-0.5*old
        for removed in ("*",*parts):
            point = joint[0] if removed=="*" else joint[0]-parts[removed][0]
            n,m,v,r,f = map(int,point)
            diff = 2*(m-v)-(r-f)
            info = p.interval(margin) if removed=="*" else dict(
                point=50*diff/n if n else None,lo=None,hi=None,valid=None)
            if n:
                assert abs(info["point"]-50*diff/n)<1e-10
            result.append(dict(dataset=d,removed=removed,n=n,gain672=r-f,gain616=m-v,
                               gain672_pp=100*(r-f)/n if n else None,
                               gain616_pp=100*(m-v)/n if n else None,
                               twice_margin=diff,half_point_ok=diff>=0 if n else None,**info))
    return result


def main(path):
    path = Path(path)
    state = get(path)
    cfg = state["config"]
    assert cfg==config(state["name"],cfg["pred"][-1])
    d = get(E/cfg["design"])
    assert d==design()
    assert state["samples"]=={k:sha(st.manifest(k)) for k in cfg["samples"]}
    samples = p.manifests(st.manifest("A"),st.manifest("calibration"))
    assert len(samples)==12221 and sum(r["role"]=="A" for r in samples.values())==2381
    pred,gates,ignored = load(cfg["pred"],samples)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    with (out/"cases.jsonl").open("x") as stream:
        summary,details = p.quality(samples,pred,d,Cases(stream))
    task_only(summary,details)
    summary.update(split="A",seed=p.SEED,resamples=p.REPS,design=d,timing=[],ratios=[],
                   selected_counts=d["budgets"],ignored_prediction_rows=ignored)
    verified = controls(summary,details)
    st.check_stop()
    flow = gate_flow(samples,pred,gates,summary,details)
    margins = transfer(samples,pred,summary,details)
    tables.output(out,"gate_flow",flow)
    tables.output(out,"transfer",margins)
    p.write(out/"details.json",details)
    p.write(out/"summary.json",summary)
    put(out/"audit.json",dict(samples=state["samples"],parents=state["receipts"],
        evaluator=state["code"]["paired.py"],scorer=state["code"]["resolution_score.py"],
        outputs=[p.digest(out/k) for k in cfg["outputs"] if k!="audit.json"],
        rows=len(samples),control_checks=verified,real_arms=len(RAW)+len(BASE),
        replays=[G672,G616],flow_rows=len(flow),margin_rows=len(margins),
        ignored_prediction_rows=ignored,summary=p.digest(out/"summary.json")),new=True)


def export(tag):
    with st.lock("timing",shared=True):
        tables.exports(tag)
        folder = E/"results"/tag
        checks = get(folder/"source.json")
        for key in ("gate_flow","transfer"):
            path = st.path_for(tag,"out/"+key+".csv")
            target = folder/path.name
            target.write_bytes(path.read_bytes())
            assert sha(path)==sha(target)
            checks[key] = checks["tables"][target.name] = sha(path)
        put(folder/"source.json",checks)


if __name__=="__main__":
    if sys.argv[1]=="export":
        export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
