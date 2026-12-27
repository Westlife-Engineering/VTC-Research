"""D12. Descriptive checks on verified A192 and R12 selections. No thresholds or fitting."""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

import match_gate as m
import paired as p
from paired import check


BASE = "A192"
JOINT, FROZEN, DIVERSE = ARMS = ("j12_joint", "j12_frozen", "j12_diverse")
LIMIT = ("a_lt_d", "a_eq_d", "a_gt_d")
PAIRS = ((JOINT,BASE), (FROZEN,BASE), (DIVERSE,BASE),
         (JOINT,FROZEN), (JOINT,DIVERSE), (FROZEN,DIVERSE))
OUTPUTS = ("summary.json", "products.csv", "cases.jsonl", "audit.json")
K = 192
STEPS = K-1


def fingerprint(row):
    # The order of selection need not agree for the same compacted LM input.
    rows = row["selected"]
    h = hashlib.sha256(struct.pack(f"<{len(rows)}H", *rows))
    h.update(struct.pack("<ddd", row["yes"], row["no"], row["score"]))
    h.update(bytes.fromhex(row["position_hash"]))
    return h.digest()


@dataclass(slots=True)
class Selection:
    order: array
    bits: int
    output: bytes
    signature: tuple
    score: float
    hit: int | None
    defect: int | None
    coverage: float | None

    @classmethod
    def parse(cls, sample, row):
        v = m.Value.parse(row)
        arm = row["arm"]
        check(v.action==arm and v.branch=="single" and row["x"] is None, "wrong action")
        check(row["steps"]==({BASE:0, FROZEN:2}.get(arm,K)), "invalid steps")
        h, d, c = row["hit"], row["defect"], row["coverage"]
        if sample["label"]:
            check(type(h) is int and type(d) is int and 0 <= h <= min(K,d) and d > 0
                  and d-h <= 576-K and math.isfinite(c) and 0 <= c <= 1, "invalid evidence")
        else:
            check(h is None and d is None and c is None, "evidence on a normal image")
        return cls(array("H",row["order"]),sum(1<<i for i in row["selected"]),fingerprint(row),
                   v.signature,v.score,h,d,c)


def compare(a, b):
    overlap = (a.bits & b.bits).bit_count()
    prefix = next((i for i,(x,y) in enumerate(zip(a.order,b.order)) if x!=y),K)
    check(a.signature==b.signature and prefix>=1 and a.defect==b.defect, "different input or seed")
    check(prefix<=overlap<=K, "invalid prefix or intersection")
    if overlap==K:
        check(a.output==b.output and a.hit==b.hit and a.coverage==b.coverage, "same-set drift")
    return dict(same_set=overlap==K, same_order=prefix==K, prefix=prefix,
                first_difference=None if prefix==K else prefix+1, common=overlap,
                replaced=K-overlap, score_delta=a.score-b.score,
                hit_delta=None if a.hit is None else a.hit-b.hit,
                coverage_delta=None if a.coverage is None else a.coverage-b.coverage)


def diagnose(sample, base, rows, sources, maps_sha):
    selections = {BASE:base}
    details = {}
    for arm in ARMS:
        x = rows[arm]
        selected = selections[arm] = Selection.parse(sample,x)
        owner = x["readout_arm"]
        if owner.startswith("@R01/"):
            check(sources.get(owner[5:])==selected.output, "wrong R01 readout")
        else:
            check(owner in selections and owner!=BASE and selections[owner].output==selected.output
                  and rows[owner]["readout_arm"]==owner, "wrong local readout")
        check(x["maps_sha"]==maps_sha and x["gram_sha"]==rows[JOINT]["gram_sha"]
              and all(len(x[key])==64 and int(x[key],16)>=0 for key in ("maps_sha","gram_sha")),
              "distance input drift")
        check(x["nonincreasing"] is True and x["first_score"]==rows[JOINT]["first_score"]
              and 0<=x["first_score"]<=2 and 0<=x["last_score"]<=2, "score trace drift")
        check(all(type(x[k]) is int and 0<=x[k]<=STEPS for k in LIMIT)
              and sum(x[k] for k in LIMIT)==STEPS, "invalid winner counts")
        details[arm] = dict(first_score=x["first_score"],last_score=x["last_score"],readout=owner,
                            **{k:x[k] for k in LIMIT}, **{k+"_rate":x[k]/STEPS for k in LIMIT})
    pairs = [compare(selections[a],selections[b]) for a,b in PAIRS]
    joint, frozen, diverse = (rows[a] for a in ARMS)
    jf, jd = pairs[3], pairs[4]
    check(jf["prefix"]>=2 and joint["last_score"]<=frozen["last_score"]<=joint["first_score"],
          "joint/frozen score bound or prefix failed")
    # On any common winner D_joint <= D_first. Unshared rows bound count reversals.
    check(joint["a_lt_d"] <= frozen["a_lt_d"]+jf["replaced"]
          and frozen["a_gt_d"] <= joint["a_gt_d"]+jf["replaced"], "joint/frozen count bound")
    for i,x in enumerate((joint,frozen)):
        if not x["a_gt_d"] and pairs[i]["same_set"]:
            check(pairs[i]["same_order"], "unclipped co-selected rows must retain A order")
    if not diverse["a_lt_d"]:
        check(jd["same_order"], "uncapped D winners must also win joint")
    if jd["same_order"]:
        check(all(joint[k]==diverse[k] for k in LIMIT)
              and joint["last_score"]<=diverse["last_score"], "same prefix D trace mismatch")
    return dict(id=sample["id"],dataset=sample["dataset"],product=sample["product"],
                role=sample["role"],size=p.label(sample),group_id=sample["group_id"],
                sha256=sample["sha256"], trace=details, pairs=pairs,
                set_mask="".join(str(int(x["same_set"])) for x in pairs[:3]),
                order_mask="".join(str(int(x["same_order"])) for x in pairs[:3]))


def summarize(ds, product, role, size, events):
    n = len(events)
    groups = len({e["group_id"] for e in events})
    meta = dict(dataset=ds,product=product,role=role,size=size,images=n,groups=groups)
    result = []
    for i,(arm,ref) in enumerate(PAIRS):
        traces = [e["trace"][arm] for e in events]
        pairs = [e["pairs"][i] for e in events]
        common = np.array([x["common"] for x in pairs])
        same = sum(x["same_set"] for x in pairs)
        ordered = sum(x["same_order"] for x in pairs)
        count = dict(**meta,arm=arm,reference=ref,winners=STEPS*n,
                     same_set=same,same_set_rate=same/n,same_order=ordered,same_order_rate=ordered/n,
                     same_set_reordered=same-ordered,changed_set=n-same,
                     changed_groups=len({e["group_id"] for e,x in zip(events,pairs) if not x["same_set"]}),
                     common_rows=int(common.sum()),overlap_rate=float(common.mean()/K),
                     replaced_rows=int(K*n-common.sum()),mean_replaced=float(K-common.mean()),
                     common_min=int(common.min()),common_median=float(np.median(common)),
                     common_max=int(common.max()),mean_prefix=sum(x["prefix"] for x in pairs)/n,
                     same_score_different_set=sum(not x["same_set"] and x["score_delta"]==0 for x in pairs))
        for k in LIMIT:
            values = np.array([t[k] for t in traces])
            count[k] = int(values.sum())
            count[k+"_rate"] = count[k]/count["winners"]
            count[k+"_images"] = int(np.count_nonzero(values))
            count[k+"_all_steps"] = int((values==STEPS).sum())
        check(sum(count[k] for k in LIMIT)==count["winners"],"denominator drift")
        count["zero_gt_changed_set"] = sum(not t["a_gt_d"] and not x["same_set"]
                                          for t,x in zip(traces,pairs))
        count["gt_same_order"] = sum(t["a_gt_d"]>0 and x["same_order"] for t,x in zip(traces,pairs))
        for key in ("score","hit","coverage"):
            v = [x[key+"_delta"] for x in pairs if x[key+"_delta"] is not None]
            count[key+"_n"] = len(v)
            count[key+"_up"] = sum(z>0 for z in v)
            count[key+"_down"] = sum(z<0 for z in v)
            count[key+"_equal"] = sum(z==0 for z in v)
            count[key+"_mean_delta"] = math.fsum(v)/len(v) if v else None
        result.append(count)
    return result,dict(**meta,set_mask=dict(Counter(e["set_mask"] for e in events)),
                       order_mask=dict(Counter(e["order_mask"] for e in events)))


def blocks(paths, ids, arms, audit, tag, stop):
    seen = set()
    for file in paths:
        check(Path(file).name=="predictions.jsonl","wrong file")
        stop()
        audit[tag].append(p.digest(file))
        for sid,group in groupby(p.records([file]),key=lambda x:x["id"]):
            check(sid in ids and sid not in seen, "unknown or duplicate ID")
            seen.add(sid)
            rows = list(group)
            check([r["arm"] for r in rows]==arms and all(
                r["sha256"]==ids[sid]["sha256"] and r["role"]==ids[sid]["role"] for r in rows),
                "incorrect image, arm order or role")
            if len(seen)%500==0:
                stop()
            yield sid,{r["arm"]:r for r in rows}
    check(seen==set(ids),"incomplete image coverage")


def analyze(ids, paths, r01_arms, cases, products, stop=lambda:None):
    check(len(r01_arms)==len(set(r01_arms)) and {BASE,"merger-only"}<=set(r01_arms),"bad R01 arms")
    check(all(r["role"] in ("A","calibration") for r in ids.values()),"unsupported role")
    audit = {"R01":[], "R12":[]}
    parent = {}
    for sid,group in blocks(paths["R01"],ids,r01_arms,audit,"R01",stop):
        base = Selection.parse(ids[sid],group[BASE])
        sources = {a:fingerprint(r) for a,r in group.items() if a==r["readout_arm"]}
        check(sources.get(group[BASE]["readout_arm"])==base.output, "wrong A192 readout")
        parent[sid] = base,sources,group["merger-only"]["maps_sha"]
    buckets = defaultdict(list)
    for sid,group in blocks(paths["R12"],ids,list(ARMS),audit,"R12",stop):
        base,sources,maps_sha = parent.pop(sid)
        event = diagnose(ids[sid],base,group,sources,maps_sha)
        cases.write(json.dumps(event,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
        for prod in ("ALL",event["product"]):
            key = (event["dataset"],prod,event["role"])
            buckets[(*key,"all")].append(event)
            if event["role"]=="A":
                buckets[(*key,event["size"])].append(event)
    check(not parent,"unpaired R01 rows")
    result = dict(arms=list(ARMS), pairs=[list(pair) for pair in PAIRS], images=len(ids),
                  budget=K, post_seed=STEPS, rows=[], coincidence=[])
    writer = None
    for key,events in sorted(buckets.items()):
        rows,patterns = summarize(*key,events)
        if key[1]=="ALL":
            result["rows"].extend(rows)
            result["coincidence"].append(patterns)
        else:
            if writer is None:
                writer = csv.DictWriter(products,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
    check(sum(r["images"] for r in result["coincidence"] if r["size"]=="all")==len(ids),
          "dataset aggregation mismatch")
    return result,dict(inputs=audit,paired_images=len(ids),verified_rows=len(ids)*4)


def main(path, api=None):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    if api is None:
        import study as api
    state = api.get(path)
    cfg = state["config"]
    check(cfg["kind"]=="analysis" and cfg["program"]=="joint_diagnostics.py"
          and cfg["parents"]==cfg["pred"]==["R01","R12"] and cfg["samples"]==["A","calibration"]
          and sorted(cfg["outputs"])==sorted(OUTPUTS), "wrong D12 protocol")
    manifests = [api.manifest(k) for k in cfg["samples"]]
    check({x.stem:api.sha(x) for x in manifests}==state["samples"],"manifest drift")
    ids = p.manifests(*manifests)
    sources = {}
    for i,tag in enumerate(cfg["pred"]):
        api.check_stop()
        parent,frozen,status,files = api.info(tag)
        src = frozen["config"]
        check(parent.name==state["parents"][i] and status["receipt"]==state["receipts"][tag]
              and frozen["samples"]==state["samples"] and files and src["model"]==m.MODEL
              and src["size"]==672 and src["k"]==K and src["backend"]=="sdpa"
              and src["dtype"]=="BF16" and not src["tf32"] and not src["audit"]
              and src["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","wrong parent")
        if tag=="R01":
            check(src["write_cache"] and not src["cache_run"],"unexpected R01")
            r01_arms = src["arms"]
        else:
            check(src["extension"]=="joint_router" and src["arms"]==list(ARMS)
                  and src["check_arms"] and src["cache_run"]==src["reuse_index"]["source"]==state["parents"][0],
                  "wrong R12 source")
        sources[tag] = files
    out = Path(path).parent/"out"
    out.mkdir(exist_ok=False)
    with (out/"cases.jsonl").open("x") as cases,(out/"products.csv").open("x",newline="") as products:
        result,audit = analyze(ids,sources,r01_arms,cases,products,api.check_stop)
    p.write(out/"summary.json",result)
    audit.update(code=state["code"],receipts=state["receipts"],samples=state["samples"],
                 config_hash=state["config_hash"],outputs=[p.digest(out/name) for name in OUTPUTS[:-1]])
    p.write(out/"audit.json",audit)
    print("verified",len(ids),"paired selections per arm")


if __name__=="__main__":
    main(sys.argv[1])
