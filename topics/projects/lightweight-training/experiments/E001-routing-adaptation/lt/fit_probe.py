"""A6. Frozen, per-object replay of the exact three-question training task."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import time

import torch

from .host import slot_info, tensor_hash
from .learn import frozen_init, inputs, model_hash, question_record
from .locks import ROOT, digest
from .score_io import check
from .worker import SINGLES, dump, note, task_ce


VERSION = "fit-curve-v1"
ARCHES = ("m128", "m512", "m1536", "t320")
ROUTES = ("global", "div", "pool")
SHARED = (0, 24, 48, 96)
LATE = (192, 288, 384)
DATA = {
    "warm": (768, "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"),
    "a2_original_3072": (3072, "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a"),
}
HOLD = {"select":"a6_select", "recheck":"a6_recheck"}


SIZE = 576
LOCK = {
    "a6_select":"46df531941b3d9990a877d1cdf3c593f7ed5b05cf24765bb9fad728c8a322f3d",
    "a6_recheck":"6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2",
}
COMMON = set(("action attention commit dataset_revision deterministic env_hash fields k label manifests "
              "model_revision panels parents precision ref_k seed side slots soft_limit source_dir source_hash "
              "start stop stride taps timeout_seconds fit_choice fit_choice_sha256").split())


def precheck(c):
    """Refuse misuse before the worker even materializes reserved rows."""
    paths = c["manifests"]
    held = {Path(f).stem for f,h in paths.items() if Path(f).stem in LOCK or h in LOCK.values()}
    check(len(held)==1 and held <= LOCK.keys(), "one canonical A6 holdout required")
    name = next(iter(held))
    stage = "select" if name=="a6_select" else "recheck"
    check(c["action"] in ("prepare","eval") and name in c["panels"] and
          paths.get(str(ROOT/"manifests"/(name+".jsonl")))==LOCK[name], "protected sample")
    if stage == "recheck":
        path = Path(c["fit_choice"])
        check(path.parent.parent==ROOT/"scores" and path.name=="choices.json"
              and digest(path)==c["fit_choice_sha256"],"choice receipt")
        receipt = json.loads((path.parent/"summary.json").read_bytes())
        choice = json.loads(path.read_bytes())
        check(receipt["stage"]=="select" and receipt["outputs"]["choices.json"]==digest(path)
              and choice["select"]==LOCK["a6_select"] and choice["recheck"]==LOCK[name]
              and choice["version"]==VERSION and choice["evaluations"], "selection not frozen")
        if c["action"]=="eval":
            check(choice["evaluations"].get(c["label"])==c["init_sha256"],"unselected checkpoint")
    else:
        check("fit_choice" not in c and "fit_choice_sha256" not in c,"unexpected choice")
    if c["action"]=="prepare":
        check(set(c)<=COMMON|{"routes"} and c["panels"]==[name] and len(paths)==1
              and c["side"]==448 and c["taps"]==[16] and c["slots"]==[0] and c["ref_k"]==[16]
              and c["label"]==f'A6-cache-{stage}-{c["start"]}' and c["stride"]==6
              and c["stop"] is None and 0<=c["start"]<6, "cache only")
    else:
        check(c.get("fit_probe")==VERSION and c.get("fit_stage")==stage
              and c["fit_sha256"]==LOCK[name] and c["fit_count"]==SIZE,"frozen model replay only")
        a=plan(stage,c["arch"],c["fit_phase"],c["fit_step"])
        expected={str(ROOT/"manifests"/(p+".jsonl")):LOCK[p] if p in LOCK else DATA[p][1]
                  for p in a["panels"]}
        check(paths==expected,"noncanonical panel set")
        check(set(c)<=COMMON|set(a)|{"routes","init","init_sha256","fit_count","fit_sha256","require_cache","micro_eval"}
              and all(c[k]==v for k,v in a.items()),"mixed replay controls")


def source(arch, phase, step):
    check(arch in ARCHES, "architecture")
    if phase == "shared":
        check(step in SHARED, "shared steps")
        return "A1-" + arch
    check(phase in ("original", "repeat") and step in LATE, "late steps")
    return "A2-" + phase if arch == "m512" else f"A6-{phase}-{arch}"


def plan(stage, arch, phase, step):
    owner = source(arch, phase, step)
    check(stage in HOLD, "A6 stage")
    panels = [HOLD[stage]]
    if stage == "select":
        panels.insert(0, "a2_original_3072" if phase == "original" else "warm")
    return dict(label=f"A6-{stage}-{phase}-{arch}-{step}", adapter=f"a6_{phase}_{arch}_{step}",
                arch=arch, fit_probe=VERSION, fit_step=step, fit_phase=phase, fit_stage=stage,
                fit_owner=owner, panels=panels)


def check_lock(c, rows):
    stage, step = c["fit_stage"], c["fit_step"]
    a = plan(stage,c["arch"],c["fit_phase"],step)
    check(all(c.get(k) == v for k,v in a.items()), "checkpoint identity")
    check(c["action"] == "eval" and c["fields"] == list(SINGLES) and c["micro_eval"] == 3
          and c["routes"] == list(ROUTES) and c["k"] == 64 and c["side"] == 448
          and c["taps"] == [16] and c["ref_k"] == [16] and c["slots"] == [0]
          and c["require_cache"] and c["seed"] == 42 and c["deterministic"]
          and (c["start"], c["stop"], c["stride"]) == (0,None,1)
          and not any(c.get(k) for k in ("key_access","pool","feature","route_k","conditioning",
                      "math_lm","core_context","receiver","pixel_mirror","resolution","pair_mode",
                      "contrast","policy","binding_signal","distractors","mass_base","resume")),
          "exact training task")
    check(c["fit_count"] == SIZE and c["fit_sha256"]==LOCK[HOLD[stage]], "release lock")
    locks = dict(DATA)
    locks[HOLD[stage]] = (c["fit_count"], c["fit_sha256"])
    expected = {str(ROOT/"manifests"/(p+".jsonl")):locks[p][1] for p in a["panels"]}
    check(c["manifests"] == expected and len(rows) == sum(locks[p][0] for p in a["panels"]),
          "fit manifest set")
    offset = 0
    tags = []
    for file in c["manifests"]:
        p = Path(file).stem
        n = locks[p][0]
        part = rows[offset:offset+n]
        if p == HOLD[stage]:
            check(Counter((i%3,r["visibility"]) for i,r in enumerate(part)) ==
                  Counter({(j,v):n*factor//12 for j in range(3)
                           for v,factor in (("normal",1),("visible",2),("invisible",1))}),
                  "holdout route by visibility")
        tags.extend((p,i) for i in range(n))
        offset += n
    check(all(r["role"] == r["support_role"] == "train" for r in rows)
          and len({r["group_id"] for r in rows}) == len(rows)
          and not {r["group_id"] for r in rows}.intersection(r["support_group_ids"][0] for r in rows),
          "holdout isolation")
    init = Path(c["init"])
    check(init.parent.parent == ROOT/"runs" and init.parent.name in c["parents"]
          and init.name == f"step-{step:05d}.pt", "parent")
    parent = json.loads((init.parent/"config.json").read_bytes())
    check(parent["label"] == a["fit_owner"] and parent["action"] == "train"
          and all(c[k] == parent[k] for k in ("arch","routes","k","side","slots","ref_k","taps","fields","seed"))
          and parent["objects_per_step"] == 8 and parent["lr"] == .0001, "fit recipe")
    if stage == "recheck":
        path = Path(c["fit_choice"])
        check(path.parent.parent == ROOT/"scores" and path.name == "choices.json"
              and digest(path) == c["fit_choice_sha256"], "frozen selection manifest")
        choice = json.loads(path.read_bytes())
        check(choice["version"] == VERSION and a["label"] in choice["evaluations"]
              and choice["evaluations"][a["label"]] == c["init_sha256"]
              and choice["recheck"] == c["fit_sha256"], "not a registered choice")
    else:
        check("fit_choice" not in c and "fit_choice_sha256" not in c, "selection path")
    return tags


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
