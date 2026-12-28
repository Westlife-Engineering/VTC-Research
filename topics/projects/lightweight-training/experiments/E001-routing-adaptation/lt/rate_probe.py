"""A7/A8. Replay on a frozen query set and an optional fixed training cohort."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import time

import torch

from . import fit_probe as fp
from .fit_probe import ARCHES, ROUTES, LOCK, HOLD, SIZE
from .host import slot_info, tensor_hash
from .learn import frozen_init, inputs, model_hash, question_record
from .locks import REAL, REVISION, ROOT, digest
from .score_io import check
from .worker import SINGLES, dump, note, task_ce

VERSION = "rate-grid-v1"
RATES = dict(base=.0001, slow=.00005, fast=.0002)
STEPS = (96,192,384)
LOCK_DIR = ROOT/"scores/a7-rate-prereg"
PLAN_SHA = "993ab82f9b6ee21e2f3f3ee653e370d2c11adf1f7ddd6a22f594b76f11dcb950"
TRAIN_SHA = "9f73098d840a1095666049ef6e9f2726ad0910da24d1b90b80628e793e45ec40"


def owner(arch, mode, step):
    check(arch in ARCHES and mode in RATES and step in STEPS, "unsupported candidate")
    if mode=="base":
        return fp.source(arch, "shared" if step==96 else "original", step)
    return f"A7-{mode}-{arch}"


ANCHOR = "fit_anchor192"
ANCHOR_SHA = "651777d4cafd2fa9fe61835a487d178faba8fde5ad59b03a58c940fa6a5ff84b"
SCHEDULES = ("constant","tail_cosine","warm_constant","warm_cosine")
SCHEDULE_SHA = "0996651c5e763c18b3414e0dd944365bf10b21c5000cc4b7a770f203b9247a1c"
SCHEDULE_ARCHES = ("m512","t320")
SCHEDULE_STEPS = (96,192,288,384)
SCHEDULE_DIR = ROOT/"scores/a8-prereg"
SCHEDULE_HASHES = {
    "fork":"cf51e87eacca049fe3988c831f5517775d6fe71f21d41783f08875fdbbfbc65f",
    "warm":"c1a04daf9aa096576562a42461588c41af30c5ef885478a09d0ec9e7eef5df7a",
}


def schedule_owner(stage,arch,mode,step):
    check(arch in SCHEDULE_ARCHES and mode in (*SCHEDULES,"historic"),"invalid schedule")
    if mode=="historic":
        check(stage=="recheck" and step in (192,288),"historical terminal guard")
        return fp.source(arch,"original",step)
    if mode=="constant":
        check(stage=="select" and step==336,"constant trajectory reused")
    if mode=="tail_cosine":
        check(step==384 or (step==336 and stage=="select"),"tail trajectory prefix")
    if mode in SCHEDULES[2:]:
        check(step in SCHEDULE_STEPS,"warm step")
    return f"A8-{mode}-{arch}"


def plan(stage, arch, mode, step):
    check(stage in HOLD, "unsupported stage")
    if mode in RATES:
        study = "A7"
        name = owner(arch,mode,step)
        check(mode!="base" or (stage=="recheck" and step==192),"reuse A6")
    else:
        study = "A8"
        name = schedule_owner(stage,arch,mode,step)
    panels = [HOLD[stage]] + ([ANCHOR] if stage=="select" else [])
    return dict(action="eval",label=f"{study}-{stage}-{mode}-{arch}-{step}",arch=arch,
                adapter=f"{study.lower()}_{mode}_{arch}_{step}",rate_probe=VERSION,fit_step=step,
                fit_stage=stage,fit_owner=name,rate_mode=mode,panels=panels,fields=list(SINGLES),k=64,
                deterministic=True,require_cache=True,routes=list(ROUTES),micro_eval=3,seed=42)


def policy(mode):
    if mode in RATES:
        check(digest(LOCK_DIR/"RATE-GRID.md")==PLAN_SHA and digest(LOCK_DIR/"a7-train.json")==TRAIN_SHA,
              "changed rate preregistration")
        return "rate_choices.json", PLAN_SHA
    check(digest(SCHEDULE_DIR/"SCHEDULE-EVAL.md")==SCHEDULE_SHA and all(
        digest(SCHEDULE_DIR/f"a8-{name}.json")==h for name,h in SCHEDULE_HASHES.items()),
        "changed schedule preregistration")
    return "schedule_choices.json", SCHEDULE_SHA


def expected(stage):
    tag = HOLD[stage]
    manifests = {str(ROOT/"manifests"/(tag+".jsonl")):LOCK[tag]}
    if stage=="select":
        manifests[str(ROOT/"manifests"/(ANCHOR+".jsonl"))] = ANCHOR_SHA
    return manifests


def precheck(c):
    stage,mode,step = c["fit_stage"],c["rate_mode"],c["fit_step"]
    p = plan(stage,c["arch"],mode,step)
    receipt_name,prereg = policy(mode)
    check(set(c)<=fp.COMMON|p.keys()|{"init","init_sha256"} and all(c[k]==v for k,v in p.items())
          and c["manifests"]==expected(stage) and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and (c["side"],c["taps"],c["ref_k"],c["slots"])==(448,[16],[16],[0])
          and c["model_revision"]==REVISION and c["dataset_revision"]==REAL
          and c["precision"]=="BF16 host / FP32 adapter" and c["attention"]=="sdpa",
          "unexpected recipe or holdout set")
    init = Path(c["init"])
    check(init.parent.parent==ROOT/"runs" and init.parent.name in c["parents"]
          and init.name==f"step-{step:05d}.pt" and digest(init)==c["init_sha256"],"parent path")
    parent = json.loads((init.parent/"config.json").read_bytes())
    check(parent["label"]==p["fit_owner"] and parent["action"]=="train"
          and parent["lr"]==RATES.get(mode,.0001)
          and parent["panels"]==["a2_original_3072"] and parent["objects_per_step"]==8
          and parent.get("epochs",1)==1 and not any(parent.get(v) for v in ("init","resume","conditioning"))
          and all(c[k]==parent[k] for k in ("arch","routes","k","side","slots","ref_k","taps","fields",
                                            "seed","env_hash","dataset_revision","model_revision")),
          "unmatched training recipe")
    if mode in SCHEDULES:
        which = "warm" if mode.startswith("warm_") else "fork"
        spec = json.loads((SCHEDULE_DIR/f"a8-{which}.json").read_bytes())
        j, = (j for j in spec["jobs"] if j["label"]==p["fit_owner"])
        check(all(parent[k]==v for k,v in {**spec["common"],**j}.items()),"wrong schedule")
        if mode=="constant":
            check(json.loads((init.parent/"result.json").read_bytes())["replay_exact"] is True,
                  "unverified shared prefix")
    if stage=="recheck":
        path = Path(c["fit_choice"])
        check(path.parent.parent==ROOT/"scores" and path.name==receipt_name
              and digest(path)==c["fit_choice_sha256"], "selection path")
        receipt = json.loads((path.parent/"summary.json").read_bytes())
        choice = json.loads(path.read_bytes())
        check(receipt["stage"]=="select" and receipt["version"]==VERSION and
              receipt["outputs"][path.name]==digest(path) and choice["version"]==VERSION and
              choice["preregistration"]==prereg and choice["panels"]==LOCK and
              choice["evaluations"].get(c["label"])==c["init_sha256"],"unselected rate or step")
    else:
        check("fit_choice" not in c and "fit_choice_sha256" not in c,"unexpected receipt")


def check_lock(c, rows):
    precheck(c)
    tags = []
    name = HOLD[c["fit_stage"]]
    for file in c["manifests"]:
        panel = Path(file).stem
        n = SIZE if panel==name else 192
        group = rows[len(tags):len(tags)+n]
        if panel==name:
            check(Counter((i%3,r["visibility"]) for i,r in enumerate(group))==
                  Counter({(j,v):n*factor//12 for j in range(3)
                           for v,factor in (("normal",1),("visible",2),("invisible",1))}), "panel balance")
        else:
            check(panel==ANCHOR and Counter(r["visibility"] for r in group)==
                  Counter(visible=96,normal=48,invisible=48),"anchor balance")
        tags.extend((panel,i) for i in range(n))
    check(len(rows)==len(tags)==len({r["group_id"] for r in rows}) and
          all(r["role"]==r["support_role"]=="train" for r in rows) and
          not {r["group_id"] for r in rows}.intersection(r["support_group_ids"][0] for r in rows),
          "holdout identities")
    return tags


# Same B3 computation as A6. Static equality is tested, with distinct input gates and receipt version.
@torch.no_grad()
def evaluate(host, rows, c, out, start):
    tags = check_lock(c, rows)
    model = frozen_init(c, host).eval()
    weights = model_hash(model)
    versions = [p._version for p in host.model.parameters()]
    note(weights=weights, checkpoint=c["fit_step"], stage=c["fit_stage"], routes=c["routes"])
    cost = Counter()
    size = Counter()
    count = 0
    with (out/"pred.jsonl").open("x") as pred, gzip.open(out/"layouts.jsonl.gz","xt",compresslevel=1) as layouts:
        for row,(panel,i) in zip(rows,tags,strict=True):
            route = ROUTES[i % len(ROUTES)]
            r = host.images(row, [0], must_hit=True)
            slots = inputs(r,route,64,c,model)
            examples = [(host.pack(slots,row["questions"][f],model),row["questions"][f]) for f in SINGLES]
            logits = host.logits([p for p,q in examples])
            check(torch.isfinite(logits).all() and [len(x["z"]) for x in slots] == [16,64],
                  "nonfinite or visual budget")
            loss = task_ce(logits,examples).tolist()
            ids = logits.argmax(-1).tolist()
            dump(layouts,dict(id=count,panel=panel,index=i,view_id=row["view_id"],route=route,
                              slots=slot_info(slots),positions=[tensor_hash(p[1]) for p,q in examples]))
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
