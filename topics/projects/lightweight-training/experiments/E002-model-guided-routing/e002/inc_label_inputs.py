"""J8 X-only inputs. All physical routes come from accepted J7 selections."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .config import digest
from .inc_camera_inputs import SOURCE, accepted
from .inc_source_swap import read, require
from .questions import TYPE_OPTIONS, body, letter, reordered

ARMS = ("DD", "SD", "DS", "SS")
MENUS = ("base", "shift")
SELECTION = "9b853fcba8feb52e572048d41414ecc974443444b60022f7894148e9a7b520bd"
PARENTS = {
    "qwen": ["x3", "b42e0a4d6b60b814f8c32244dde647df84cbb092dd6b87366065b8dd8c44aa4b"],
    "ad": ["ablate", "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"],
}
ENDPOINTS = {
    "qwen": {("full.full","base"):"DD", ("late24.avg64","base"):"SS", ("late24.avg64","shift"):"SS"},
    "ad": {("ad-nocmp","base"):"DD", ("ad-h24-nocmp","base"):"SS"},
}


def common(q, donor):
    """Change only the actual menu. Keep the original qid as the item key."""
    require(q["kind"]==donor["kind"]=="type" and all(q[k]==donor[k] for k in
            ("product","camera","stem","prefix","max_new_tokens")), "foreign template")
    menu = donor["menu"]
    require(list(menu)==list("ABCDEFGHI") and set(menu.values())==TYPE_OPTIONS.keys()
            and donor["body"]==body("type",menu)
            and donor["options"]=={k:TYPE_OPTIONS[v] for k,v in menu.items()}, "invalid donor menu")
    orig = dict(q, menu=menu, options=donor["options"], body=donor["body"],
                prompt=donor["prompt"], truth_letter=letter(menu,q["truth_semantic"]))
    shifted = reordered(orig)
    return dict(base=orig, shift=dict(shifted, question_id=q["question_id"],asked_id=shifted["question_id"]))


def inputs(sample):
    groups = defaultdict(list)
    for p in sample.pairs:
        groups[p["product"],p["camera"]].append(p)
    require(len(groups)==90 and all(len(g)==4 and len({p["support"]["R1"] for p in g})==1
                                    for g in groups.values()), "expected 90 common-support strata")
    donors, questions = {}, {}
    for g in groups.values():
        anchor = min(g,key=lambda p:p["pair_id"])
        donor = sample.by_question[anchor["visible"]["view_id"]+"::type"]
        for p in g:
            donors[p["pair_id"]] = anchor["pair_id"]
            for _,item in sample.sides(p):
                qid = item["view_id"]+"::type"
                q = sample.by_question[qid]
                require(q["pair_id"]==p["pair_id"] and q["view_id"]==item["view_id"], "wrong pair")
                questions[qid] = common(q,donor)
    folder = sample.run.parent/"summary/camera-qwen"
    coords,proof = accepted(sample,"ad",folder,{q["question_id"] for q in sample.questions if q["kind"]=="binary"})
    require(len(questions)==len(coords)==720 and proof["audit"]==SELECTION, "J7 source changed")
    return donors,questions,coords,proof


def parents(sample, model):
    """Read R1 endpoint records including the original (unshared) menus.

    X3 contains the X1 native DD and SS records and the SS menu shifts.
    The cached-prefix KV experiment used a different execution path.
    """
    name,sha = PARENTS[model]
    path = sample.run.parent/"summary"/name/"audit.json"
    require(digest(path)==sha, "changed endpoint audit")
    audit = read(path)
    require(audit["manifest"]==sample.manifest_sha256==SOURCE and audit["n"]==360
            and audit["source"]==str(sample.run), "wrong cohort")
    keys = ENDPOINTS[model]
    found = {}
    for filename,check in audit["shards"].items():
        file = Path(filename)
        require(file.resolve()==file and file.parents[3]==sample.run.parent/"work"
                and digest(file)==check["sha256"], "changed parent answer file")
        meta = file.parents[1]/"provenance"/(file.stem+".json")
        fp = digest(meta)
        require(fp==check.get("meta",fp) and read(meta)["manifest"]==SOURCE, "parent fingerprint")
        with file.open("rb") as f:
            for line,raw in enumerate(f,1):
                if b"::type" not in raw:
                    continue
                r = json.loads(raw)
                k = r["arm"],r["variant"]
                if k not in keys or r["kind"]!="type":
                    continue
                qid = r["question_id"]
                q = sample.by_question[qid]
                if k[1]=="shift":
                    q = reordered(q)
                key = keys[k],k[1],qid
                require(key not in found and r["key"]==[*k,qid] and r["fingerprint"]==fp
                        and r["status"]=="passed" and r["support"]=="R1" and r["answer"]["decode_ok"]
                        and r["asked_id"]==q["question_id"] and r["body_sha256"]==body_hash(q)
                        and all(r[n]==q[n] for n in ("view_id","pair_id","role","kind","product","camera",
                                                    "area_bin","defect_code","truth_semantic","truth_letter")),
                        "parent key or template")
                found[key] = r, dict(path=filename,sha256=check["sha256"],line=line,key=r["key"],fingerprint=fp)
    require(set(found)=={(arm,m,q["question_id"]) for (_,m),arm in keys.items()
                         for q in sample.questions if q["kind"]=="type"}, "parent incomplete")
    return found


def body_hash(q):
    return hashlib.sha256(q["body"].encode()).hexdigest()


def matching(old,key,q):
    prev = old.get(key)
    if prev is None or prev[0]["body_sha256"]!=body_hash(q):
        return None,None
    r,link = prev
    require(r["truth_letter"]==q["truth_letter"] and r["asked_id"]==q.get("asked_id",q["question_id"]),
            "same menu but inconsistent target")
    return r,link


def first_replays(batch,questions,old):
    """Replay both N and V on each endpoint's first matching pair in this shard."""
    first = {}
    for p in batch:
        qid = p["normal"]["view_id"]+"::type"
        for arm in ("DD","SS"):
            for m in MENUS:
                if matching(old,(arm,m,qid),questions[qid][m])[0] is not None:
                    first.setdefault((arm,m),p["pair_id"])
    return first


def endpoint(model,sel,previous,exact):
    old = previous["selection"]
    fields = ["query_cells","ref_anchors","support","support_view_id"]
    if exact:
        fields += ["template_sha256","pos_sha256"]
    if model=="ad":
        fields += ["ref_pixels","query_pixels","comparison"]
        if exact:
            fields += ["endpoint","embeds_sha256"]
        require(old["comparison"]=="off" and old["raw_hashes"]==sel["row_hashes"][::2], "AD visual rows")
    else:
        require(old["row_hashes"]==sel["row_hashes"], "native visual rows")
    require(all(old[k]==sel[k] for k in fields), "parent endpoint")
