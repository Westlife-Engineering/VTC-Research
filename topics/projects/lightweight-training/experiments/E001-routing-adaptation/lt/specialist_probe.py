"""A13 fixed-route replay. Keep A6's three-question forward and its independent gates separate."""
from collections import Counter
import gzip
import math
from pathlib import Path
import re
import time

import torch

from . import fit_probe as fp, specialist_train as st
from .exposure_audit import expect, read
from .fit_probe import HOLD, LOCK, SIZE
from .host import slot_info, tensor_hash
from .learn import frozen_init, inputs, model_hash, question_record
from .locks import digest
from .score_io import check
from .specialist_train import VERSION, ARCHES, ROUTES, STEPS, RATES, ANCHOR, ANCHOR_SHA, PLAN_SHA, TRAIN_SHA
from .worker import SINGLES, dump, note, task_ce


def plan(stage, arch, route, mode, step):
    check(stage in HOLD and arch in ARCHES and route in ROUTES and type(step) is int and
          ((mode=="start" and step==0) or (mode in RATES and step in STEPS)), "invalid A13 replay")
    owner = fp.source(arch,"original",384) if mode=="start" else f"A13-{arch}-{route}-{mode}"
    return dict(action="eval",label=f"A13-{stage}-{arch}-{route}-{mode}-{step}",arch=arch,
                adapter=f"a13_{arch}_{route}_{mode}_{step}",specialist_probe=VERSION,
                fit_step=step,fit_stage=stage,fit_owner=owner,specialist_mode=mode,
                panels=[HOLD[stage]]+([ANCHOR] if stage=="select" else []),
                fields=list(SINGLES),k=16,deterministic=True,require_cache=True,
                routes=[route],micro_eval=3,seed=42)


def cache_parents(ids, stage):
    check(len(ids)==6 and len(set(ids))==6, "six cache shards")
    name = HOLD[stage]
    for i,rid in enumerate(ids):
        check(re.fullmatch(r"\d{8}T\d{6}Z-gpu41-[0-9a-f]{32}",rid), "cache ID")
        run = st.RUNS/rid
        card = read(st.REGISTER/(rid+".json"))
        expect(card,run_id=rid,label=f"A6-cache-{stage}-{i}",action="prepare",status="passed",
               config_hash=digest(run/"config.json"),artifact_uri=str(run))
        expect(read(run/"config.json"),action="prepare",label=card["label"],start=i,stride=6,stop=None,
               panels=[name],manifests={str(st.manifest(name)):LOCK[name]},slots=[0],taps=[16],side=448)
        check(card["evidence"][0]["sha256"]==digest(run/"evidence.json"), "cache evidence")


def candidate(c):
    a,r,m,t = c["arch"],c["routes"][0],c["specialist_mode"],c["fit_step"]
    return st.accepted()[a,r,m,t]


def precheck(c):
    stage = c["fit_stage"]
    route, = c["routes"]
    spec = plan(stage,c["arch"],route,c["specialist_mode"],c["fit_step"])
    st.roster()
    tags = dict(LOCK,**{ANCHOR:ANCHOR_SHA})
    manifests = {str(st.manifest(p)):tags[p] for p in spec["panels"]}
    ref = candidate(c)
    check(ref["owner"]==spec["fit_owner"] and len(c["parents"])==7,"owner or lineage")
    spec.update(st.COMMON,manifests=manifests,init=ref["init"],init_sha256=ref["sha256"],
                parents=[*c["parents"][:6],ref["run"]])
    if stage=="recheck":
        from .specialist_choice import audit_receipt
        check("fit_choice" in c and "fit_choice_sha256" in c,"missing selection receipt")
        path = Path(c["fit_choice"])
        choice = audit_receipt(path)
        check(choice["evaluations"].get(spec["label"])==ref["sha256"], "unselected A13 weight")
        spec.update(fit_choice=str(path),fit_choice_sha256=digest(path))
    st.exact(c,spec)
    cache_parents(c["parents"][:6],stage)
    path = Path(c["init"])
    folder = path.parent
    step = c["fit_step"] or 384
    check(path.resolve()==path and folder==st.RUNS/ref["run"] and path.name==f"step-{step:05d}.pt"
          and digest(folder/"evidence.json")==ref["evidence"] and digest(folder/"config.json")==ref["config"]
          and read(folder/"evidence.json")[path.name]["sha256"]==digest(path)==ref["sha256"],"A13 checkpoint")
    parent = read(folder/"config.json")
    expect(parent,label=c["fit_owner"],action="train",arch=c["arch"])
    if c["fit_step"]:
        st.precheck(parent)
    else:
        st.ft.config(parent,c["fit_owner"],c["arch"],"original")
        check(ref["sha256"]==st.PARENT_SHA[c["arch"]],"A13 warm parent")
    check(all(digest(file)==h for file,h in manifests.items()), "changed replay inputs")


def check_lock(c, rows):
    precheck(c)
    tags = []
    # The dispatcher sorts manifest keys on disk. Compare in the actual worker order.
    for file in c["manifests"]:
        panel = Path(file).stem
        size = SIZE if panel==HOLD[c["fit_stage"]] else 192
        current = rows[len(tags):len(tags)+size]
        source,h = st.fr.manifest(panel)
        check(h==c["manifests"][file] and len(source)==size and
              Counter(r["visibility"] for r in current)==Counter(visible=size//2,normal=size//4,invisible=size//4),
              "panel lock or balance")
        for i,(r,canonical) in enumerate(zip(current,source,strict=True)):
            # The CPU reader retains slot zero only. The worker keeps both available supports.
            actual = dict(r)
            for k in ("support_group_ids","support_view_ids","supports"):
                actual[k] = actual[k][:1]
            check(actual==canonical,"changed row, support, question or order")
            tags.append((panel,i))
    check(len(rows)==len(tags)==len({r["group_id"] for r in rows}) and
          all(r["role"]==r["support_role"]=="train" for r in rows) and
          not {r["group_id"] for r in rows}.intersection(r["support_group_ids"][0] for r in rows),
          "holdout identities")
    return tags


@torch.no_grad()
def evaluate(host, rows, c, out, start):
    tags = check_lock(c, rows)
    model = frozen_init(c, host).eval()
    weights = model_hash(model)
    check(weights==candidate(c)["weights"], "loaded model differs from training receipt")
    route, = c["routes"]
    anchors = st.anchors(route) if c["fit_stage"]=="select" else None
    versions = [p._version for p in host.model.parameters()]
    note(weights=weights, checkpoint=c["fit_step"], stage=c["fit_stage"], routes=c["routes"])
    cost = Counter()
    size = Counter()
    count = 0
    with (out/"pred.jsonl").open("x") as pred, gzip.open(out/"layouts.jsonl.gz","xt",compresslevel=1) as layouts:
        for row,(panel,i) in zip(rows,tags,strict=True):
            r = host.images(row, [0], must_hit=True)
            slots = inputs(r,route,16,c,model)
            features = slot_info(slots)
            st.sl.fingerprint(features[0],"pool",16)
            st.sl.fingerprint(features[1],route,16)
            examples = [(host.pack(slots,row["questions"][f],model),row["questions"][f]) for f in SINGLES]
            if panel==ANCHOR:
                h = st.fr.sha([row["view_id"],route,row["support_view_ids"][:1],
                               [q["question_id"] for p,q in examples],[len(p[0]) for p,q in examples],features])
                check(h==anchors[i],"training layout or features changed")
            logits = host.logits([p for p,q in examples])
            check(torch.isfinite(logits).all() and [len(x["z"]) for x in slots] == [16,16],
                  "nonfinite or visual budget")
            loss = task_ce(logits,examples).tolist()
            ids = logits.argmax(-1).tolist()
            dump(layouts,dict(id=count,panel=panel,index=i,view_id=row["view_id"],route=route,
                              slots=features,positions=[tensor_hash(p[1]) for p,q in examples]))
            for j,(field,(p,q)) in enumerate(zip(SINGLES,examples,strict=True)):
                z = logits[j,p[2]].tolist()
                rec = question_record(host,out,c,row,field,q,route,slots,ids[j],z,len(p[0]),count)
                check(p[3][-1][1]-p[3][-1][0] == rec["kq"] and math.isfinite(loss[j]), "sequence or loss")
                dump(pred,dict(**rec,panel=panel,index=i,ce=loss[j]))
            cost[panel] += sum(loss)/3
            size[panel] += 1
            count += 1
            del logits, examples
            if count == 1 or count % 64 == 0:
                note(processed=count, predictions=count*3, elapsed=time.monotonic()-start,
                     peak_bytes=torch.cuda.max_memory_allocated())
                pred.flush()
            if time.monotonic()-start >= c["soft_limit"]:
                break
    check(model_hash(model) == weights and versions == [p._version for p in host.model.parameters()]
          and host.hits == count*2 and host.writes == 0, "frozen model or cache")
    return dict(complete=count==len(rows),weights=weights,processed=count,predictions=3*count,
                checkpoint=c["fit_step"], panel_ce={p:cost[p]/n for p,n in size.items()},
                counts=dict(size), fit_probe=VERSION)
