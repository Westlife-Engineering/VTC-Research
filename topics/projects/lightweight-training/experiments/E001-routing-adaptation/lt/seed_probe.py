"""A9. Frozen replay of the two new initializations, using A6's exact B3 path."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import time

import torch

from . import rate_probe as rp, seed_training as st
from .fit_probe import HOLD, ROUTES, SIZE, SINGLES
from .host import slot_info, tensor_hash
from .learn import frozen_init, inputs, model_hash, question_record
from .locks import REAL, REVISION, ROOT, digest
from .rate_probe import ANCHOR
from .schedule_train import identical
from .score_io import check
from .seed_training import MODES, NETS, NEW, STEPS, read
from .worker import dump, note, task_ce

VERSION = "seed-replay-v1"


def plan(stage, arch, mode, step, seed):
    check(stage in HOLD and arch in NETS and mode in MODES and type(step) is int and step in STEPS
          and (step != 96 or mode == "original") and type(seed) is int and seed in NEW, "A9 endpoint")
    return dict(action="eval", label=f"A9-{stage}-{mode}-{arch}-{step}-{seed}", arch=arch,
                adapter=f"a9_{mode}_{arch}_{step}_{seed}", seed_probe=VERSION, fit_step=step,
                fit_stage=stage, fit_owner=st.owner(arch,mode,seed), seed_mode=mode,
                panels=[HOLD[stage]] + ([ANCHOR] if stage == "select" else []),
                fields=list(SINGLES), k=64, deterministic=True, require_cache=True,
                routes=list(ROUTES), micro_eval=3, seed=seed)


def parent_snapshot(c, job):
    init = Path(c["init"])
    d = init.parent
    step = c["fit_step"]
    check(init.resolve() == init and d.parent == ROOT/"runs" and c["parents"] == [d.name]
          and init.name == f"step-{step:05d}.pt", "parent path")
    files = read(d/"evidence.json")
    for name in ("config.json", "result.json", "exit.json", init.name):
        check((d/name).resolve() == d/name and files[name]["sha256"] == digest(d/name), "parent "+name)
    parent = read(d/"config.json")
    st.validate(parent, job)
    result = read(d/"result.json")
    check(files[init.name]["sha256"] == c["init_sha256"]
          and result["initial_step"] < step <= result["step"] <= result["total_steps"] == 384
          and result["complete"] == (result["step"] == 384)
          and read(d/"exit.json")["status"] == ("passed" if result["complete"] else "incomplete"),
          "training snapshot")


def precheck(c):
    stage = c["fit_stage"]
    p = plan(stage, c["arch"], c["seed_mode"], c["fit_step"], c["seed"])
    expected = dict(p, manifests=rp.expected(stage), start=0, stop=None, stride=1, side=448, taps=[16],
                    ref_k=[16], slots=[0], model_revision=REVISION, dataset_revision=REAL,
                    precision="BF16 host / FP32 adapter", attention="sdpa", timeout_seconds=1740,
                    env_hash=st.ft.ENV)
    extra = {"init", "init_sha256", "parents", "commit", "source_dir", "source_hash", "soft_limit"}
    if stage == "recheck":
        extra.update(("fit_choice","fit_choice_sha256"))
    check(__debug__ and set(c) == expected.keys() | extra
          and identical({k:c[k] for k in expected}, expected)
          and list(c["manifests"]) == list(expected["manifests"]) and 0 < c["soft_limit"] <= 1580,
          "A9 protocol or holdout")
    parent_snapshot(c, st.roster()[1][p["fit_owner"]])
    if stage == "recheck":
        from .seed_choice import audit_receipt
        path = Path(c["fit_choice"])
        check(digest(path) == c["fit_choice_sha256"], "A9 choice digest")
        receipt = audit_receipt(path)
        check(receipt["evaluations"].get(c["label"]) == c["init_sha256"], "unselected checkpoint")


# Keep both worker functions source-identical to A7. Only precheck and VERSION differ.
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
