"""C08 paired readout x calibration-threshold diagnostic. Crossed cells are artificial."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

import match_gate as m
import paired as p
from paired import check

CELLS = ("rr","gr","rg","gg")  # readout first, threshold second
EDGES = ((0,1),(0,2),(0,3),(1,3),(2,3))
CHECKS = ("results/S06/pairs.csv","results/S07/pairs.csv")
PATTERN_FIELDS = ("dataset","product","gate","reference","endpoint","branch","same_set","bitmap",
                  "images","groups","rescued","lost","stratum_images","stratum_groups",
                  "endpoint_images","endpoint_groups")


@dataclass(slots=True)
class Reading:
    value: m.Value
    selected: str
    row_sha: str

    @classmethod
    def parse(cls, row, line):
        v = m.Value.parse(row)
        selection = hashlib.sha256(struct.pack("<192H",*row["selected"])).hexdigest()
        return cls(v,selection,hashlib.sha256(line.rstrip(b"\r\n")).hexdigest())


def load(ids, sources, comparisons):
    """One streaming pass. Keep the selection fingerprint distinct from the priority order."""
    wanted = m.design(comparisons)
    fixed = {c[k] for c in comparisons for k in ("high","low")}
    check(fixed <= m.R01_ACTIONS, "expected R01 fixed actions")
    data = {a:{} for a in wanted}
    owners, skipped, inputs = {}, Counter(), defaultdict(list)
    for tag, files in sources.items():
        for path in files:
            sha = hashlib.sha256()
            with open(path,"rb") as stream:
                for line in stream:
                    sha.update(line)
                    row = json.loads(line)
                    sid, arm = row["id"], row["arm"]
                    check(sid in ids and row["role"]==ids[sid]["role"] and row["sha256"]==ids[sid]["sha256"],
                          f"unknown ID or image mismatch {sid}")
                    if arm not in wanted:
                        skipped[tag,arm] += 1
                        continue
                    check(owners.setdefault(arm,tag)==tag and sid not in data[arm],f"duplicate {arm} {sid}")
                    expected = "R01" if arm in fixed else "G06" if arm.startswith("b6_") else "G07"
                    check(tag == expected, "unexpected source")
                    x = Reading.parse(row,line)
                    if arm in fixed:
                        check(x.value.action == arm,"wrong fixed action")
                    data[arm][sid] = x
            inputs[tag].append(dict(path=str(path),sha256=sha.hexdigest()))
    check(all(len(d)==len(ids) for d in data.values()), "missing readout")
    for sid in ids:
        check(len({d[sid].value.signature for d in data.values()})==1, f"prompt mismatch {sid}")
        seen = {}
        for by_id in data.values():
            r = by_id[sid]
            # Reordering the same selected cells does not change the actual LM input.
            key = (r.value.score, r.value.reading[0], *r.value.reading[2:])
            check(seen.setdefault(r.selected,key)==key,f"same-set mismatch {sid}")
        for spec in comparisons:
            gate = data[spec["gate"]][sid]
            check(gate.value.branch in ("H","L"),"unexpected binary branch")
            target = spec["high"] if gate.value.branch in spec["branch_high"] else spec["low"]
            ref = data[target][sid]
            check(gate.value.action==target and gate.value.reading==ref.value.reading
                  and gate.selected==ref.selected, f"invalid fixed readout {sid} {target}")
    return data, dict(owners=owners,inputs=dict(inputs),verified=len(ids)*len(comparisons),
                      ignored=[dict(tag=t,arm=a,rows=n) for (t,a),n in sorted(skipped.items())])


def effects(rates):
    rr,gr,rg,gg = rates.T
    values = dict(readout_first=gr-rr, threshold_first=rg-rr, full=gg-rr,
                  readout_last=gg-rg, threshold_last=gg-gr,
                  interaction=(gg-rg)-(gr-rr))
    for key in ("readout","threshold"):
        values[key+"_mean"] = (values[key+"_first"]+values[key+"_last"])/2
    values["mean_sum"] = values["readout_mean"]+values["threshold_mean"]
    check(np.allclose(values["full"],values["mean_sum"],rtol=0,atol=1e-12,equal_nan=True),
          "equal-weight identity failed")
    return {key:p.interval(x) for key,x in values.items()}


def direction(delta):
    return "up" if delta>0 else "down" if delta<0 else "same"


def case(row, gate, ref, data, cuts, calls):
    sid = row["id"]
    g, r = data[gate][sid], data[ref][sid]
    gd, rd = g.value.score, r.value.score
    tg, tr = float(cuts[gate][0]),float(cuts[ref][0])
    bitmap = "".join("1" if bit else "0" for bit in calls)
    same = g.selected==r.selected
    # Check strict comparison and both monotonicities independently of vectorized counts.
    check(list(calls)==[rd>tr,gd>tr,rd>tg,gd>tg],"wrong alarm bitmap")
    if same:
        check(rd==gd and bitmap[0]==bitmap[1] and bitmap[2]==bitmap[3],"same-set alarm drift")
    return dict(dataset=row["dataset"],product=row["product"],id=sid,group_id=row["group_id"],
                sha256=row["sha256"],size=p.label(row),gate=gate,reference=ref,branch=g.value.branch,
                same_set=same,bitmap=bitmap,gate_score=gd,ref_score=rd,gate_cut=tg,ref_cut=tr,
                score_direction=direction(gd-rd),cut_direction=direction(tg-tr),
                gate_prediction_sha=g.row_sha,ref_prediction_sha=r.row_sha,
                gate_set_sha=g.selected,ref_set_sha=r.selected)


def count_cells(rows, data, gate, ref, cuts, scores, w, masks):
    hits, first = [], []
    names = dict(r=ref,g=gate)
    for entry in CELLS:
        arm, calibration = (names[k] for k in entry)
        calls = scores[arm] > cuts[calibration][:,None]
        first.append(calls[0].copy())
        hits.append((w*calls) @ masks)
    events = [case(row,gate,ref,data,cuts,bits) for row,bits in zip(rows,zip(*first),strict=True)]
    return np.stack(hits,axis=2),events


def transitions(events, positive, i, j):
    chosen = [x for x in events if x["bitmap"][i] != x["bitmap"][j]]
    rescues = [x for x in chosen if (x["bitmap"][j]=="1")==positive]
    same = sum(x["same_set"] for x in chosen)
    rescued_same = sum(x["same_set"] for x in rescues)
    return dict(rescued=len(rescues),lost=len(chosen)-len(rescues),
                changed_groups=len({x["group_id"] for x in chosen}),
                rescued_same_set=rescued_same,lost_same_set=same-rescued_same)


def patterns(meta, events, positive):
    blocks = defaultdict(list)
    for x in events:
        blocks[x["branch"],x["same_set"]].append(x)
    groups = len({x["group_id"] for x in events})
    for branch in ("H","L"):
        for same in (True,False):
            block = blocks[branch,same]
            grouped = p.bucket(block,lambda x:x["bitmap"])
            n_groups = len({x["group_id"] for x in block})
            for k in range(16):
                bitmap = format(k,"04b")
                items = grouped[bitmap]
                changed = bitmap[0]!=bitmap[3]
                rescue = (bitmap[3]=="1")==positive
                yield dict(**meta,branch=branch,same_set=int(same),bitmap=bitmap,images=len(items),
                           groups=len({x["group_id"] for x in items}),
                           rescued=len(items) if changed and rescue else 0,
                           lost=len(items) if changed and not rescue else 0,
                           stratum_images=len(block),stratum_groups=n_groups,
                           endpoint_images=len(events),endpoint_groups=groups)


def summarize(ds, prod, gate, ref, den, hits, events, writer):
    result = []
    for j,endpoint in enumerate(m.ENDPOINTS):
        meta = dict(dataset=ds,product=prod,gate=gate,reference=ref,endpoint=endpoint)
        positive = endpoint!="fpr"
        sizes = (("tiny",),("tiny","other"),("normal",))[j]
        rows = [x for x in events if x["size"] in sizes]
        check(len(rows)==den[0,j],"endpoint denominator mismatch")
        rates = 100*p.divide(hits[:,j],den[:,j,None])
        numerators = dict(zip(CELLS,hits[0,j].astype(int).tolist()))
        edges = {f"{CELLS[a]}_{CELLS[b]}":transitions(rows,positive,a,b) for a,b in EDGES}
        for name, moves in edges.items():
            start, end = name.split("_")
            net = moves["rescued"]-moves["lost"]
            check(numerators[end]-numerators[start]==(net if positive else -net),"transition drift")
        for c, cell in enumerate(CELLS):
            check(sum(x["bitmap"][c]=="1" for x in rows)==numerators[cell],"count drift")
        full = edges["rr_gg"]
        # Start with the reference threshold. The final recalibration can create or cancel a change.
        gross = Counter()
        for x in rows:
            rr,gr,rg,gg = x["bitmap"]
            if gr!=gg:
                kind = "created" if gr==rr else "canceled"
                changed_to = gg if kind=="created" else gr
                outcome = "rescue" if (changed_to=="1")==positive else "loss"
                gross[f"{kind}_{outcome}"] += 1
        recal = {f"{a}_{b}":gross[f"{a}_{b}"] for a in ("created","canceled") for b in ("rescue","loss")}
        for outcome, key in (("rescue","rescued"),("loss","lost")):
            check(full[key]==edges["rr_gr"][key]+recal["created_"+outcome]-recal["canceled_"+outcome],
                  "recalibration identity failed")
        writer.writerows(patterns(meta,rows,positive))
        result.append(dict(**meta,images=len(rows),groups=len({x["group_id"] for x in rows}),
                           **full,alarms=numerators,cells={k:p.interval(v) for k,v in zip(CELLS,rates.T)},
                           effects=effects(rates),transitions=edges,recalibration=recal))
    return result


def analyze(ids, data, comparisons, pattern_file, case_file, stop=lambda:None):
    rng, cal_rng = map(np.random.default_rng,np.random.SeedSequence(p.SEED).spawn(2))
    grouped = p.bucket(sorted(ids.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    check({k[:2] for k in grouped if k[2]=="A"}=={k[:2] for k in grouped if k[2]=="calibration"},
          "product coverage differs")
    pairs = [(spec["gate"],spec[side]) for spec in comparisons for side in ("low","high")]
    arms = sorted({arm for pair in pairs for arm in pair})
    summary = dict(split="A",seed=p.SEED,resamples=p.REPS,diagnostic=True,comparisons=comparisons,
                   bitmap=list(CELLS),artificial=["gr","rg"],rows=[])
    details = dict(rows=[],thresholds=[])
    writer = csv.DictWriter(pattern_file,fieldnames=PATTERN_FIELDS)
    writer.writeheader()
    for ds in sorted({key[0] for key in grouped}):
        all_hits = defaultdict(list)
        all_events = defaultdict(list)
        denominators = []
        for dataset,prod,role in sorted(grouped):
            if dataset!=ds or role!="A":
                continue
            stop()
            rows, cal = grouped[ds,prod,"A"],grouped[ds,prod,"calibration"]
            w = p.weights(rows,rng)[0][:p.BASE].astype(float)
            wc = p.weights(cal,cal_rng)[0][:p.BASE].copy()
            masks = m.indicators(rows)
            den = w @ masks
            denominators.append(den)
            def matrix(part):
                return {arm:np.array([data[arm][r["id"]].value.score for r in part],float) for arm in arms}
            scores, normal = matrix(rows),matrix(cal)
            cuts = {a:p.thresholds(v,wc) for a,v in normal.items()}
            for gate, ref in pairs:
                hits, events = count_cells(rows,data,gate,ref,cuts,scores,w,masks)
                all_hits[gate,ref].append(hits)
                all_events[gate,ref].extend(events)
                for event in events:
                    case_file.write(json.dumps(event,allow_nan=False,separators=(",",":"))+"\n")
                details["rows"].extend(summarize(ds,prod,gate,ref,den,hits,events,writer))
                tg, tr = cuts[gate],cuts[ref]
                details["thresholds"].append(dict(dataset=ds,product=prod,gate=gate,reference=ref,
                    calibration=len(cal),calibration_groups=len({r["group_id"] for r in cal}),
                    gate_cut=p.interval(tg),ref_cut=p.interval(tr),cut_difference=p.interval(tg-tr),
                    direction=direction(tg[0]-tr[0]),gate_ties=int((normal[gate]==tg[0]).sum()),
                    ref_ties=int((normal[ref]==tr[0]).sum()),gate_exceeds=int((normal[gate]>tg[0]).sum()),
                    ref_exceeds=int((normal[ref]>tr[0]).sum())))
        for gate,ref in pairs:
            summary["rows"].extend(summarize(ds,"ALL",gate,ref,sum(denominators),
                                   sum(all_hits[gate,ref]),all_events[gate,ref],writer))
    return summary,details


def check_pairs(rows, published):
    """S06/S07 are read only after all crossed estimates have been computed independently."""
    check(len(published)==len({(x["dataset"],x["candidate"],x["reference"]) for x in published}),
          "duplicate contrast")
    index = {(x["dataset"],x["candidate"],x["reference"]):x for x in published}
    for r in rows:
        key = r["dataset"],r["gate"],r["reference"]
        record = index[key]
        ep = r["endpoint"]
        for prefix, effect in (("","full"),("fixed_","readout_first")):
            for field,value in r["effects"][effect].items():
                exact = "" if value is None else str(value) if field=="valid" else format(value,".7g")
                check(record[prefix+ep+"_"+field]==exact,f"{key} {ep} {effect} {field} mismatch")
        for col,s in (("rescued","rescued"),("lost","lost"),("changed_groups","changed_groups"),("n","images")):
            check(int(record[ep+"_"+col])==r[s], f"{key} {ep} {col} mismatch")
    return len(rows)


def main(path):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    from study import get,info,E,manifest,sha,check_stop
    state = get(path)
    cfg = state["config"]
    check(cfg["program"]=="gate_cross.py" and cfg["pred"]==cfg["parents"]==["R01","G06","G07"]
          and cfg["samples"]==["A","calibration"] and cfg["seed"]==p.SEED,"wrong study")
    prior = "configs/M07.json"
    check(all(sha(E/k)==state["code"][k] for k in (prior,*CHECKS)),"frozen checks changed")
    comps = cfg["comparisons"]
    check(comps==get(E/prior)["comparisons"] and len(comps)==6,"M07 gates required")
    paths = [manifest(k) for k in cfg["samples"]]
    check({x.stem:sha(x) for x in paths}==state["samples"],"manifest drift")
    ids = p.manifests(*paths)
    sources = {}
    for tag in cfg["pred"]:
        check_stop()
        root,frozen,status,files = info(tag)
        check(root.name in state["parents"] and status["receipt"]==state["receipts"][tag]
              and frozen["samples"]==state["samples"] and files
              and all(Path(x).name=="predictions.jsonl" for x in files),"wrong source")
        src = frozen["config"]
        if tag=="R01":
            check(src["model"]==m.MODEL and src["size"]==672 and src["k"]==192 and src["backend"]=="sdpa"
                  and src["dtype"]=="BF16" and not src["tf32"]
                  and src["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","wrong model")
        else:
            check(src["program"]=={"G06":"binary_gate.py","G07":"switches.py"}[tag]
                  and frozen["receipts"]["R01"]==state["receipts"]["R01"],"wrong action source")
        sources[tag] = files
    data,audit = load(ids,sources,comps)
    out = Path(path).parent/"out"
    out.mkdir()
    with (out/"patterns.csv").open("x",newline="") as patterns_file, (out/"cases.jsonl").open("x") as cases:
        summary,details = analyze(ids,data,comps,patterns_file,cases,check_stop)
    verified = {}
    for i,filename in enumerate(CHECKS):
        rows = [x for x in summary["rows"] if x["gate"].startswith(("b6_","g7_")[i])]
        with (E/filename).open(newline="") as f:
            verified[filename] = check_pairs(rows,list(csv.DictReader(f)))
    check(sum(verified.values())==len(summary["rows"])==72,"incomplete cross-check")
    summary["verified_endpoints"] = verified
    p.write(out/"summary.json",summary)
    p.write(out/"details.json",details)
    audit.update(code=state["code"],config_hash=state["config_hash"],samples=state["samples"],
                 receipts=state["receipts"],checks=verified,
                 outputs=[p.digest(out/k) for k in ("summary.json","details.json","patterns.csv","cases.jsonl")])
    p.write(out/"audit.json",audit)
    print("verified",audit["verified"],"readouts and",sum(verified.values()),"endpoint contrasts")


if __name__=="__main__":
    main(sys.argv[1])
