"""DScale9. Gate the fixed A6 three-question replay before opening any held-out rows."""
from collections import Counter
import gzip
import math
from pathlib import Path
import time

import torch

from . import balance_fork as bf, rate_probe as rp
from .fit_probe import HOLD, ROUTES, SIZE, SINGLES
from .host import slot_info, tensor_hash
from .learn import frozen_init, inputs, model_hash, question_record
from .locks import REAL, REVISION, ROOT, digest
from .rate_probe import ANCHOR
from .scale_probe import NETS, STEPS, read
from .score_io import check
from .worker import dump, note, task_ce

VERSION = "balance-probe-v1"
MODES = ("matched", "random")
PLAN_SHA = "b56b56f777e3dae43c0cc230553dea729173aa5173e58851d16fa862039ee00b"
BALANCE_SHA = "f660be1124b9312ba693dae04d1ae3650c1c58b9f7b7c473bfc6ae22922a4869"


def prereg():
    check(bf.PLAN_SHA == PLAN_SHA and bf.ARCHES == NETS
          and bf.PANELS == tuple(f"balance_{m}_2304" for m in MODES)
          and (bf.FORK, *bf.SAVES) == STEPS == (384,480,576,672)
          and bf.END == STEPS[-1] and bf.N == 8, "balance preregistration")
    manifests, receipt = bf.locks()
    check(receipt == BALANCE_SHA, "balance roster changed")
    return manifests


def plan(stage, arch, mode, step):
    check(stage in HOLD and arch in NETS and mode in MODES
          and type(step) is int and step in STEPS[1:], "unsupported balance endpoint")
    return dict(action="eval", label=f"DScale9-{stage}-{mode}-{arch}-{step}", arch=arch,
                adapter=f"dscale9_{mode}_{arch}_{step}", balance_probe=True, fit_step=step,
                fit_stage=stage, fit_owner=f"DScale9-{mode}-{arch}", balance_mode=mode,
                panels=[HOLD[stage]] + ([ANCHOR] if stage == "select" else []),
                fields=list(SINGLES), k=64, deterministic=True, require_cache=True,
                routes=list(ROUTES), micro_eval=3, seed=42)


def parent_snapshot(c):
    init = Path(c["init"])
    d, step = init.parent, c["fit_step"]
    check(init.resolve() == init and d.parent == ROOT/"runs" and isinstance(c["parents"],list)
          and d.name in c["parents"] and init.name == f"step-{step:05d}.pt", "balance parent path")
    files = read(d/"evidence.json")
    for name in ("config.json", "result.json", "exit.json", "fork_delta.json", init.name):
        check((d/name).resolve() == d/name and files[name]["sha256"] == digest(d/name), "parent "+name)
    parent = read(d/"config.json")
    result = read(d/"result.json")
    delta = read(d/"fork_delta.json")
    bf.precheck(parent)
    check(parent["label"] == c["fit_owner"] and parent["panels"] == [f"balance_{c['balance_mode']}_2304"]
          and all(parent[k] == c[k] for k in ("arch","seed","env_hash","fields","routes","k",
                                            "model_revision","dataset_revision","side","ref_k","taps","slots"))
          and bf.FORK <= result["initial_step"] < step <= result["step"] <= bf.END
          and result["historical_inputs_verified"] == (result["step"]-result["initial_step"])*bf.N
          and result["complete"] == (result["step"] == bf.END)
          and read(d/"exit.json")["status"] == ("passed" if result["complete"] else "incomplete")
          and delta["checkpoint"] == parent["balance_fork_sha256"], "unmatched balance branch")
    point, = (v for v in delta["saved"] if v["step"] == step)
    check(point["candidate"] is True and point["file"] == init.name
          and point["sha256"] == files[init.name]["sha256"] == c["init_sha256"], "snapshot")
    return point


def precheck(c):
    prereg()
    stage = c["fit_stage"]
    p = plan(stage, c["arch"], c["balance_mode"], c["fit_step"])
    expected = dict(p, manifests=rp.expected(stage), start=0, stop=None, stride=1,
                    side=448, taps=[16], ref_k=[16], slots=[0], model_revision=REVISION,
                    dataset_revision=REAL, precision="BF16 host / FP32 adapter", attention="sdpa",
                    timeout_seconds=1740)
    extras = {"init","init_sha256","parents","env_hash","commit","source_dir","source_hash","soft_limit"}
    if stage == "recheck":
        extras.update(("fit_choice","fit_choice_sha256"))
    check(__debug__ and set(c) == expected.keys() | extras
          and bf.st.identical({k:c[k] for k in expected}, expected)
          and list(c["manifests"]) == list(expected["manifests"])
          and 0 < c["soft_limit"] <= 1580, "balance protocol or panel")
    if stage == "recheck":
        from .balance_choice import audit_receipt
        path = Path(c["fit_choice"])
        check(digest(path) == c["fit_choice_sha256"], "balance choice digest")
        choice = audit_receipt(path)
        check(choice["evaluations"].get(c["label"]) == c["init_sha256"], "unselected checkpoint")
    return parent_snapshot(c)


# Verbatim DScale3 functions bind this module's precheck and VERSION. The scorer
# verifies both ASTs against the frozen source, without modifying any other study.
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
