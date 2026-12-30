"""K3. Keep J8 R1 and both common type menus. Pass Qwen coordinates only.

Each tower recomputes native merger rows from both images. SS is an exact
first-pair replay, excluded from the 12-row comparisons. Physical duplicates
within a question and menu share one answer, in declared arm order.
"""
from itertools import islice
import json
from pathlib import Path

import torch

from . import inc_label_grid as j8, inc_semtrace as k1
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, body_hash, inputs, read, require
from .inc_native import identity
from .inc_partition import ARMS, partition
from .inc_rank import TAPS, agree
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import topk_stable

SHORT = "0e56b7539fb0f89949d94c0945406d843ec86d55aa58a32680a32d9c3d7ed264"
FILES = k1.FILES + ["e002/"+n+".py" for n in ("inc_partition","inc_group","inc_rank","features")]
OUTPUT = ("input","answer","scores","margin")
MODELS = ("ad","qwen")


def metadata(sample,split,model,proof):
    common = k1.metadata(sample,split,model,proof)
    return {k:common[k] for k in ("model","source","manifest","pairs_sha","j8","selection","menus",
                                    "support","comparison","revisions","modeling_sha")} | dict(
        schema="e002/group-v1",kind="type",arms=list(ARMS),ref_rows=64,query_rows=12,
        replay="SS both sides and menus of first pair",short=SHORT if model=="qwen" else None,
        files={k:digest(EXP/k) for k in FILES})


def short_parents(sample):
    """Only the native R1, original-menu, 64+12 control can be identical."""
    root = sample.run.parent
    audit = root/"summary/short/audit.json"
    require(digest(audit)==SHORT,"short audit changed")
    info = read(audit)
    require(info["source"]==str(sample.run) and info["manifest"]==sample.manifest_sha256
            and info["n"]==360 and "core12.avg64" in info["arms"],"short source")
    found = {}
    for filename,check in info["shards"].items():
        path = Path(filename)
        folder = path.parents[1]
        if folder.parent!=root/"work/short01" or not folder.name.startswith("shortR1-"):
            continue
        meta = folder/"provenance/native.json"
        m,fp = read(meta),digest(meta)
        require(path.resolve()==path and digest(path)==check["sha256"] and m["source"]==str(sample.run)
                and m["support"]=="R1" and not m["shift"] and m["manifest"]==sample.manifest_sha256
                and m["pilot"]==digest(EXP/"pilot.json") and m["pairs_sha"]==digest(folder/"pairs.json")
                and "core12.avg64" in m["arms"],"short shard")
        with path.open("rb") as f:
            for line,raw in enumerate(f,1):
                if b"core12.avg64" not in raw or b"::type" not in raw:
                    continue
                r = json.loads(raw)
                qid = r["question_id"]
                q = sample.by_question[qid]
                s = r["selection"]
                require(qid not in found and q["kind"]=="type" and r["status"]=="passed"
                        and r["key"]==["core12.avg64","base",qid]==[r["arm"],r["variant"],r["asked_id"]]
                        and r["fingerprint"]==fp and r["test"]=="inc-native" and r["answer"]["decode_ok"]
                        and r["support"]==s["support"]=="R1" and r["body_sha256"]==body_hash(q)
                        and all(r[k]==q[k] for k in k1.IDENTITY) and s["query_mode"]=="core12"
                        and s["ref_mode"]=="avg64" and s["expression"] is None
                        and s["source"]==str(cache_path(sample,q["view_id"])),"short row")
                found[qid] = r,dict(path=filename,line=line,sha256=check["sha256"],key=r["key"],fingerprint=fp)
    require(found.keys()=={q["question_id"] for q in sample.questions if q["kind"]=="type"},"short coverage")
    return found


def full_replay(parent):
    """K1 indexes the prefill only. Reopen the pinned J8 line to check the entire decode."""
    first,link = parent
    with Path(link["path"]).open() as f:
        row = json.loads(next(islice(f,link["line"]-1,None)))
    require(row["key"]==link["key"] and row["fingerprint"]==link["fingerprint"] and k1.first(row)==first,
            "SS replay parent")
    return row,link


def cache_path(sample,view):
    return sample.run.parent/"cache/features/qwen"/(view_key(view)+".pt")


def check_routes(x,a,routes):
    order = topk_stable(x["dev"][TAPS.index(24)],24)
    require(order==a["order"] and sorted(order)==a["cells"]
            and x["dev"][TAPS.index(24)].tolist()==a["dev"],"J7 H24 order")
    require(routes.keys()==set(ARMS) and all(len(v)==12 and all(type(i) is int and 0<=i<576 for i in v)
            and v==sorted(set(v)) for v in routes.values()),"invalid 12-cell route")
    require(routes["core"]==sorted(topk_stable(agree(x),12)) and routes["top"]==sorted(order[:12]),
            "consensus or H24 control")
    for scheme in ("near","far","hash"):
        require(sorted(routes[scheme+"0"]+routes[scheme+"1"])==a["cells"],"not an H24 partition")


def design(sample,item,rid,data):
    view = item["view_id"]
    path = cache_path(sample,view)
    a = data["choices"]["a"]
    require(data["qid"]==view+"::binary" and path.resolve()==path and digest(path)==a["cache"],"J7 cache")
    x = torch.load(path,map_location="cpu",weights_only=True)
    require(x["support"]=="R1" and x["view_id"]==view and x["support_view_id"]==a["donor"]==rid
            and x["manifest"]==sample.manifest_sha256 and x["image"]==item["image_sha256"]
            and tuple(x["taps"])==TAPS and x["pixels_sha256"]==data["query_pixels"]
            and x["z"].shape==(576,3584) and x["z"].dtype==torch.bfloat16
            and x["dev"].shape==(len(TAPS),576) and x["dev"].dtype==torch.float32
            and tensor_digest(x["z"])==data["query_z"] and tensor_digest(x["z"][a["cells"]])==a["selected_z"],
            "wrong cache, support or query")
    routes,meta = partition({"z":x["z"],"dev":x["dev"]},x["pixels_sha256"])
    check_routes(x,a,routes)
    return routes,token(dict(routes=routes,meta=meta)),x


def subset(ss,qry,cells):
    ref,anchors,_,_,_ = ss
    indices = torch.tensor(cells,device=qry.device)
    return ref,anchors,qry.index_select(0,indices),indices,dict(ref_anchors=anchors.tolist(),query_cells=cells)


def check_short(previous,sel,cache):
    s = previous["selection"]
    require(s["source_hash"]==cache and all(s[k]==sel[k] for k in
            ("row_hashes","query_cells","ref_anchors","support_view_id","support")),"short physical inputs")


def prior(arm,menu,q,sel,cache,short,seen):
    """Only reuse within one model, support, question and exact menu."""
    qid = q["question_id"]
    match = seen.get(tuple(sel["query_cells"]))
    if match is not None:
        require(match["key"]==[match["arm"],menu,qid] and match["selection"]==sel
                and match["body_sha256"]==body_hash(q),"alias differs")
        return match,None
    if arm=="core" and short:
        r,link = short[qid]
        check_short(r,sel,cache)
        if r["variant"]==menu and r["body_sha256"]==body_hash(q):
            require(r["asked_id"]==q.get("asked_id",qid) and all(r[k]==q[k] for k in k1.IDENTITY)
                    and all(r["selection"][k]==sel[k] for k in ("template_sha256","pos_sha256")),
                    "short menu or position mismatch")
            return r,link
    return None,None


def record(lm,pack,q,sel,key,model,prev,link,ledger):
    arm,menu,_ = key
    replay = arm=="SS"
    if prev is None or replay:
        r = answer_record(lm,pack,q,sel,menu,"R1")
        require(r["answer"]["decode_ok"],"bad decode")
        if replay:
            require(prev["selection"]==sel and all(json.loads(json.dumps(r[k]))==prev[k] for k in OUTPUT),
                    "SS answer mismatch")
        ledger.add(generations=1,generated_tokens=r["answer"]["steps"],replays=int(replay))
    else:
        r = {k:prev[k] for k in (*k1.IDENTITY,"asked_id","body_sha256","variant","support",*OUTPUT)}
        r.update(selection=sel,reused_from=prev["key"],seconds=0.)
        ledger.add(reused=1)
    r.update(test="inc-group",model=model,arm=arm,replay=replay,parent=link)
    return r


def keys(sample,batch):
    return [(arm,m,item["view_id"]+"::type") for i,p in enumerate(batch) for _,item in sample.sides(p)
            for m in MENUS for arm in (("SS",*ARMS) if i==0 else ARMS)]


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json","private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors,qs,coords,proof = inputs(sample)
    old = k1.parents(sample,model,qs,proof)
    ad = model=="ad"
    short = {} if ad else short_parents(sample)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/group.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta,"resume provenance")
    fp = digest(path)
    store = Store(root/"answers/group.jsonl")
    expected = keys(sample,batch)
    existing = {}
    for i,r in enumerate(store.all()):
        require(i<len(expected) and r["status"]=="passed" and r["fingerprint"]==fp
                and tuple(r["key"])==expected[i],"stale K3 row or order")
        existing[expected[i]] = r
    ledger = Ledger("inc-group",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(existing)):
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,p in enumerate(batch):
            rid = p["support"]["R1"]
            ref = load(sample.support_image(rid),host.device)
            ref_sha = tensor_digest(ref[0])
            if not ad:
                ref_z = host.features(*ref,taps=())["z"]
                ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                routes,fingerprint,x = design(sample,item,rid,data)
                px = load(sample.data/item["image"],host.device)
                require(tensor_digest(px[0])==data["query_pixels"],"query pixels changed")
                if ad:
                    features = host.pair(ref[0],px[0],taps=())
                    ref_z,qry_z = features["ref"]["z"],features["qry"]["z"]
                    ledger.add(paired_tower=1)
                else:
                    qry_z = host.features(*px,taps=())["z"]
                    ledger.add(query_vision=1)
                full = [tensor_digest(z) for z in (ref_z,qry_z)]
                require(full==old["DD","base",qid][0]["selection"]["row_hashes"][::2]
                        and (ad or full==[x["ref_z"],data["query_z"]]),"native merger mismatch")
                ss = j8.routes(ref_z,qry_z,a["cells"])["SS"]
                common = dict(support_view_id=rid,support="R1",ref_pixels=ref_sha,query_pixels=data["query_pixels"],
                              comparison="off" if ad else "absent",selector_sha=token(data),
                              menu_pair_id=donors[p["pair_id"]])
                for m in MENUS:
                    q = qs[qid][m]
                    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                    seen = {}
                    for arm in (("SS",*ARMS) if i==0 else ARMS):
                        key = arm,m,qid
                        inp = ss if arm=="SS" else subset(ss,qry_z,routes[arm])
                        info = dict(common,row_hashes=identity(inp))
                        if arm!="SS":
                            info.update(partition_sha=fingerprint,full_z=full)
                        pack,sel = packed_input(host,q,ids,pos,inp,info)
                        baseline = old["SS",m,qid]
                        s = baseline[0]["selection"]
                        require(all(sel[k]==s[k] for k in (*common,"template_sha256","ref_anchors","endpoint"))
                                and sel["row_hashes"][:2]==s["row_hashes"][:2],"J8 pooled support or menu")
                        if arm=="SS":
                            prev,link = full_replay(baseline)
                        else:
                            prev,link = prior(arm,m,q,sel,a["cache"],short,seen)
                        if key in existing:
                            row = existing[key]
                            require(row["selection"]==sel and row["parent"]==link,"changed resumed inputs")
                        else:
                            r = record(lm,pack,q,sel,key,model,prev,link,ledger)
                            store.put(key,dict(r,fingerprint=fp))
                            row = dict(r,key=list(key))
                            ledger.add(records=1)
                        seen.setdefault(tuple(sel["query_cells"]),row)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected),"incomplete K3 shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),j8=k1.AUDIT)


if __name__=="__main__":
    run(**j8.arguments())
