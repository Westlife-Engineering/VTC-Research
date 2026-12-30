"""C4. Matched-menu type and location readout of the *same* S10 reciprocal U endpoints."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import torch

from . import inc_restore as base, questions
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_resume import history
from .inc_relay import selected
from .main_table import answer_record,grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

MODELS = ("ad","qwen")
SUPPORTS = ("R1","R2")
ARMS = ("a","t","rt","p","rp")
MENUS = ("base","shift")
KINDS = ("type","location")
TEST = "inc-periphery"
FILES = sorted(set(base.FILES+["e002/inc_periphery.py","e002/questions.py","e002/inc_resume.py"]))


def header(source,pairs,s,model,files=None):
    return dict(schema="C4-v1",manifest=X_MANIFEST,model=model,support=s,source=str(source),pairs=digest(pairs),
        arms=list(ARMS),menus=list(MENUS),kinds=list(KINDS),
        parents={k:digest(history(source.parent)/f"summary/{k}/audit.json") for k in
                 ("restore","restore-input","subspace-design","subspace-proof")},
        files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def common(q,donor):
    kind = q["kind"]
    m = donor["menu"]
    require(kind in KINDS and all(q[k]==donor[k] for k in
            ("product","camera","kind","stem","prefix","max_new_tokens")) and
            list(m)==list("ABCDEFGHI"[:len(questions.OPTIONS[kind])]) and
            set(m.values())==set(questions.OPTIONS[kind]) and questions.body(kind,m)==donor["body"] and
            donor["options"]=={l:questions.OPTIONS[kind][v] for l,v in m.items()} and
            donor["prompt"]==q["prefix"]+"\n"+donor["body"],"foreign menu or prompt")
    a = dict(q,menu=m,options=donor["options"],body=donor["body"],prompt=donor["prompt"],
             truth_letter=questions.letter(m,q["truth_semantic"]))
    b = questions.reordered(a)
    require(b["body"]!=a["body"] and b["truth_letter"]!=a["truth_letter"],"cyclic shift")
    return {"base":a,"shift":dict(b,question_id=q["question_id"],asked_id=b["question_id"])}


def inputs(sample):
    by = defaultdict(list)
    for p in sample.pairs:
        by[p["product"],p["camera"]].append(p)
    require(len(by)==90 and all(len(rows)==4 for rows in by.values()),"X strata")
    masks,anchors,bank = {},{},{}
    for rows in by.values():
        anchor = min(rows,key=lambda z:z["pair_id"])
        for p in rows:
            i = p["pair_id"]
            anchors[i] = anchor["pair_id"]
            require(all(p["support"][s]==anchor["support"][s] for s in SUPPORTS),"common support")
            for kind in KINDS:
                q = sample.by_question.get(p["visible"]["view_id"]+"::"+kind)
                target = q["truth_semantic"] if q is not None else None
                masks[i,kind] = target
                if q is None:
                    require(kind=="location","missing type")
                    continue
                d = sample.by_question[anchor["normal"]["view_id"]+"::"+kind]
                for role,obj in sample.sides(p):
                    v = obj["view_id"]
                    actual = sample.by_question[v+"::"+kind]
                    require(actual["pair_id"]==i and actual["role"]==role and actual["view_id"]==v and
                            actual["truth_semantic"]==(target if role=="visible" else questions.NONE),
                            "item or label")
                    bank[v,kind] = common(actual,d)
    require(len(anchors)==360 and len(bank)==1376,"present choice questions")
    return masks,anchors,bank


def allowed(masks,i,j):
    return tuple(k for k in KINDS if masks[i,k] is not None and masks[j,k] is not None)


def order(root):
    graph = base.design.index(history(root))
    return sorted([i for (i,s),trials in graph.items() if s=="R1" and len(trials)>1],
                  key=lambda i:(-len(graph[i,"R1"]),i))


def item(host,model,pixels,ref,query,entry,trials,tasks,fp,ledger,store):
    i = trials[0]["pair_id"]
    s,v,rid = (entry[k] for k in ("support","view_id","ref"))
    masks,anchors,bank = tasks
    ad = model=="ad"
    lm = host.lm
    require(tensor_digest(pixels[0])==entry["ref_pixels"] and tensor_digest(query[0])==entry["query_pixels"]
            and len(trials)>1 and not trials[0]["peer"],"M7 input")
    # Reproduce the complete S10 physical call, including the original P, to
    # keep the trial trace identical. Only reciprocal edges receive questions.
    reference,variants,trace = base.vision.encode(host,pixels,query,ad,trials[0]["truth"],
                                                 [d["placebo"] for d in trials])
    ledger.add(**trace["counts"])
    reference = reference if ad else ref
    require(tensor_digest(reference)==entry["ref_z_sha"],"reference changed")
    whole = torch.arange(576,device=host.device)
    earlier,plans,prompts = {},[],{}
    for trial,arms in zip(trials[1:],variants[1:],strict=True):
        peer = trial["peer"]
        require(trial["support_id"]==rid and trial["pair_id"]==i and peer and
                tensor_digest(arms["a"])==entry["query_sha"],"S10 stock")
        keep = torch.tensor(trial["readable"],device=host.device)
        for kind in allowed(masks,i,peer):
            for menu in MENUS:
                q = bank[v,kind][menu]
                require(q["prefix"]==lm.prefix,"prefix")
                if (kind,menu) not in prompts:
                    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                    prompts[kind,menu] = ids,pos
                ids,pos = prompts[kind,menu]
                for a in ARMS:
                    inp = reference,whole,arms[a].index_select(0,keep),keep,{}
                    hashes = base.inc_native.identity(inp)
                    packed,sel = packed_input(host,q,ids,pos,inp,
                        dict(row_hashes=hashes,support=s,support_view_id=rid))
                    key = [peer,menu,a,q["question_id"]]
                    sig = (q["question_id"],menu,sel["template_sha256"],sel["pos_sha256"],sel["embeds_sha256"])
                    previous = earlier.get(sig)
                    if previous is not None:
                        require(previous[1]==sel,"collision")
                    earlier.setdefault(sig,(key,sel))
                    plans.append(dict(key=key,alias=previous[0] if previous else None,selection=sel))
                    if previous is not None:
                        ledger.add(alias=1)
                        continue
                    row = answer_record(lm,packed,q,sel,a,s)
                    require(row["answer"]["decode_ok"],"position")
                    row.update(test=TEST,model=model,fingerprint=fp,peer=peer,menu_id=menu,
                               menu_source=anchors[i],origin="new")
                    store.put(tuple(key),row)
                    ledger.add(new=1,generations=1,tokens=row["answer"]["steps"])
    ledger.add(queries=1,tests=len(plans))
    return dict(ref=rid,ref_z=entry["ref_z_sha"],ref_pixels=entry["ref_pixels"],query_pixels=entry["query_pixels"],
                m7=entry["row_sha"],trace=trace,plans=plans,menu_source=anchors[i])


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/periphery01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    tasks = inputs(sample)
    trials = base.design.index(history(root))
    batch = selected(sample,pairs)
    entries,_ = base.b8.index(history(root))
    proof = out/"provenance/periphery.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/"answers/periphery.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    write_json(proof,header(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger(TEST,run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        left = Counter(p["support"][support] for p in batch)
        cache = {}
        for j,p in enumerate(batch):
            rid = p["support"][support]
            docs = trials[p["pair_id"],support]
            if rid not in cache:
                path = sample.support_image(rid)
                require(digest(path)==sample.support_rows[rid]["image_sha256"],"support image")
                px = load(path,host.device)
                cache[rid] = px,None if ad else host.features(*px,taps=(16,24))["z"]
                ledger.add(supports=1,ref_tower=int(not ad))
            pixels,ref = cache[rid]
            for role,obj in sample.sides(p):
                v = obj["view_id"]
                entry = entries[model,support,v]
                require(entry["ref"]==rid,"M7 support")
                path = sample.data/obj["image"]
                require(digest(path)==obj["image_sha256"],"query image")
                query = load(path,host.device)
                data = item(host,model,pixels,ref,query,entry,docs,tasks,fp,ledger,store)
                cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=obj["image_sha256"],
                    model=model,support=support,fingerprint=fp,**data))
            left[rid]-=1
            if not left[rid]:
                del cache[rid]
            progress(f"C4 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=SUPPORTS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
