"""K1. Replay only the first step of J8 SS, with passive visual and language taps.

One record per view covers both common menus. All visual reductions use the
original raster grid, including for support (before pooling). No activations
or parameters are shared between models. Persist only FP32 summaries.
"""
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_label_grid as j8
from .cohort import Sample, view_key
from .config import AD_DIR, EXP, VISION_END, digest, load_pilot, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, body_hash, inputs, read, require
from .inc_native import identity
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

AUDIT = "6fb381c8ae0b83acb83f845e9d629a9b03f93a0a989faf080c014fb62cf34302"
VISION = (8, 16, 24, 32)
LAYERS = (7, 14, 21, 28)
GRID24 = [24*y+x for y in range(1, 24, 4) for x in range(2, 24, 6)]
VISION_VIEWS = ("sel", "ref", "delta", "rest", "all", "grid")
TEXT_VIEWS = ("query", "sep", "stem", "pred")
FILES = j8.FILES + ["e002/inc_semtrace.py"]
IDENTITY = ("question_id", "view_id", "pair_id", "product", "camera", "role", "kind",
            "small_batch", "defect_code", "area_bin", "truth_letter", "truth_semantic")


def metadata(sample, split, model, proof):
    return dict(schema="e002/semtrace-v1", model=model, source=str(sample.run),
                manifest=sample.manifest_sha256, pairs_sha=digest(split), j8=AUDIT,
                selection=proof, arm="SS", menus=list(MENUS), support="R1",
                vision=list(VISION), layers=list(LAYERS), grid24=GRID24, summary_dtype="float32",
                comparison="computed but omitted" if model=="ad" else "absent",
                revisions=load_pilot()["revisions"],
                modeling_sha=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None,
                files={k:digest(EXP/k) for k in FILES})


def first(row):
    """Everything J8 stored for the prefill, including the unmodified library decision."""
    fields = (*IDENTITY, "asked_id", "body_sha256", "variant", "support", "selection", "input", "scores", "margin")
    answer = {k:row["answer"][k] for k in ("first_token","library_token","bf16_tie","first_in_candidates")}
    answer["top"] = list(row["answer"]["top"])
    return {k:row[k] for k in fields} | dict(answer=answer)


def parents(sample, model, questions, proof):
    path = sample.run.parent/"summary/label-grid/audit.json"
    require(digest(path)==AUDIT, "J8 audit changed")
    audit = read(path)
    require(audit["manifest"]==sample.manifest_sha256 and audit["source"]==str(sample.run)
            and audit["selection"]==proof and digest(path.with_name("cases.csv"))==audit["sha"]["cases.csv"],
            "J8 cohort or assignment changed")
    found = {}
    for filename, info in audit["shards"].items():
        if info["model"]!=model:
            continue
        file = Path(filename)
        require(file.resolve()==file and file.parents[3]==sample.run.parent/"work"
                and digest(file)==info["sha256"]
                and digest(file.parents[1]/"provenance/label-grid.json")==info["meta"], "J8 shard changed")
        with file.open() as f:
            for line, raw in enumerate(f, 1):
                row = json.loads(raw)
                arm, menu, qid = row["key"]
                if arm!="SS" and (arm, menu)!=("DD","base"):
                    continue
                q = questions[qid][menu]
                key = (arm,menu,qid)
                require(key not in found and row["status"]=="passed" and row["model"]==model
                        and row["test"]=="inc-label-grid" and row["support"]=="R1" and row["arm"]==arm
                        and row["variant"]==menu and row["fingerprint"]==info["meta"] and row["answer"]["decode_ok"]
                        and all(row[k]==q[k] for k in IDENTITY) and row["asked_id"]==q.get("asked_id",qid)
                        and row["body_sha256"]==body_hash(q) and list(row["scores"])==list("ABCDEFGHI")
                        and row["answer"]["ids"][0]==row["answer"]["first_token"],
                        "J8 endpoint identity")
                link = dict(path=filename, line=line, key=row["key"], fingerprint=info["meta"], sha256=info["sha256"])
                found[key] = first(row), link
    require(found.keys()=={(a,m,q) for q in questions for a,m in (("DD","base"),("SS","base"),("SS","shift"))},
            "missing J8 endpoints")
    return found


def unit(x):
    # A zero/invalid row must not turn silently into the zero vector.
    x = x.float()
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def cells(x):
    if x.ndim==3:
        require(x.shape[1]==4, "expected four subcells")
        x = unit(x).mean(1)
    require(x.ndim==2 and len(x)==576, "expected raster cells")
    return unit(x)


def reduce_grid(ref, query, indices):
    require(indices==sorted(set(indices)) and len(indices)==24 and 0<=indices[0] and indices[-1]<576,
            "invalid query coordinates")
    r, q = cells(ref), cells(query)
    sel = q[indices].mean(0)
    support = r[indices].mean(0)
    keep = torch.ones(576, device=q.device, dtype=torch.bool)
    keep[indices] = False
    return dict(sel=sel, ref=support, delta=sel-support, rest=q[keep].mean(0),
                all=q.mean(0), grid=q[GRID24].mean(0))


def visual(ref, query, indices):
    vectors, hashes = {}, {}
    taps = [(f"H{k:02}",f"h{k}",(576,4,1280)) for k in VISION]
    for name, key, shape in [*taps, ("Z","z",(576,3584))]:
        r, q = ref[key], query[key]
        require(r.shape==q.shape==shape and r.dtype==q.dtype==torch.bfloat16, "unexpected visual tap")
        hashes[name] = [tensor_digest(r), tensor_digest(q)]
        values = reduce_grid(r,q,indices)
        vectors.update({f"{name}.{kind}":v for kind,v in values.items()})
    return vectors, hashes


def check_source(hashes, model, old, qid, data):
    dd = old["DD","base",qid][0]["selection"]
    require(hashes["Z"]==dd["row_hashes"][::2], "full native Z changed since J8")
    if model=="qwen":
        require(hashes["H24"]==[data["choices"]["a"]["ref_h24"],data["query_h24"]]
                and hashes["Z"][1]==data["query_z"], "Qwen J7 features changed")


def locations(lm, pack, q):
    query = pack.query_rows.tolist()
    sep = query[-1]+1
    stem, pred = int(pack.stem_rows[-1]), pack.pred_row
    end = lm.layout(pack.input_ids)[1][1]
    offset = end-sep
    ids = pack.input_ids[0]
    require(len(query)==24 and query==list(range(sep-24,sep)) and pack.ref_rows.numel()==64
            and sep<int(pack.stem_rows[0])<=stem<int(pack.option_rows[0])<=int(pack.option_rows[-1])<pred
            and pred==pack.embeds.shape[1]-1 and pred+offset==len(ids)-1 and int(ids[end])==VISION_END
            and pack.spans.method=="pieces" and pack.spans.stem_text==q["stem"]==q["body"].split("\n")[0],
            "ambiguous language readout")
    return dict(query=query, sep=sep, stem=stem, pred=pred,
                token_ids=[int(ids[i+offset]) for i in (sep,stem,pred)])


@contextmanager
def capture(text, pack, loc):
    """Tap each block output, and check that L28 is before the final RMSNorm."""
    idx = torch.tensor(loc["query"] + [loc[k] for k in TEXT_VIEWS[1:]],device=pack.embeds.device)
    tapped, checked, handles = {}, [], []

    def hook(k):
        def read_output(module, args, out):
            x = out[0] if isinstance(out,tuple) else out
            require(len(tapped)<len(LAYERS) and k==LAYERS[len(tapped)]
                    and x.shape==pack.embeds.shape and x.dtype==torch.bfloat16, "unexpected decoder forward")
            tapped[k] = x[0].index_select(0,idx)
        return read_output

    def before_norm(module, args):
        require(not checked and 28 in tapped and torch.equal(tapped[28],args[0][0].index_select(0,idx)),
                "L28 is not pre-norm")
        checked.append(True)

    try:
        require(len(text.layers)==28, "wrong text depth")
        for k in LAYERS:
            handles.append(text.layers[k-1].register_forward_hook(hook(k)))
        handles.append(text.norm.register_forward_pre_hook(before_norm))
        yield tapped
        require(list(tapped)==list(LAYERS) and checked, "incomplete decoder pass")
    finally:
        for h in handles:
            h.remove()


def language(host, q, menu, parent, route, info):
    lm = host.lm
    ad = info["comparison"]=="off"
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    pack,sel = packed_input(host,q,ids,pos,route,info)
    expected,link = parent
    require(sel==expected["selection"], "J8 physical paths or embeddings changed")
    loc = locations(lm,pack,q)
    with capture(lm.text,pack,loc) as tapped:
        row = answer_record(lm,pack,dict(q,max_new_tokens=1),sel,menu,"R1")
    replay = first(row)
    require(row["answer"]["steps"]==1 and replay==expected, f"J8 prefill mismatch {link}")
    vectors, hashes = {}, {}
    for k,x in tapped.items():
        name = f"L{k:02}.{menu}"
        hashes[name] = tensor_digest(x)
        y = unit(x)
        vectors.update({f"{name}.{kind}":v for kind,v in zip(TEXT_VIEWS,
                        (y[:24].mean(0),y[24],y[25],y[26]),strict=True)})
    return vectors, dict(parent=link,replay=replay,locations=loc,raw=hashes)


def write_vectors(file, vectors):
    # A single token slice can otherwise retain the entire source storage.
    cpu = {key:x.detach().to("cpu",copy=True).contiguous() for key,x in vectors.items()}
    require(all(x.ndim==1 and x.dtype==torch.float32 and torch.isfinite(x).all() for x in cpu.values()),
            "invalid aggregate (nonfinite or zero input row)")
    tmp = file.with_suffix(".tmp")
    torch.save(cpu,tmp)
    tmp.replace(file)
    return dict(file=file.name,sha256=digest(file),hashes={key:tensor_digest(v) for key,v in cpu.items()})


def existing(store, views, fp):
    for i,row in enumerate(store.all()):
        require(i<len(views) and row["status"]=="passed" and row["fingerprint"]==fp
                and row["key"]==[views[i]], "stale K1 row or order")
        record = row["vectors"]
        require(record["file"]==view_key(views[i])+".pt"
                and digest(store.path.parent/record["file"])==record["sha256"], "changed K1 file")


@torch.no_grad()
def run(source, pairs, model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root, src = run_dir(), source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors, qs, coords, proof = inputs(sample)
    old = parents(sample,model,qs,proof)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/semtrace.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta, "K1 resume provenance")
    fp = digest(path)
    store = Store(root/"answers/semtrace.jsonl")
    views = [item["view_id"] for p in batch for _,item in sample.sides(p)]
    existing(store,views,fp)
    ledger = Ledger("inc-semtrace",run=root,extra=dict(fingerprint=fp))
    ad = model=="ad"
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if ad else QwenHost()
        for i,p in enumerate(batch):
            pending = [t for _,t in sample.sides(p) if not store.has(t["view_id"])]
            if not pending:
                continue
            rid = p["support"]["R1"]
            refpx = load(sample.support_image(rid),host.device)
            ref_sha = tensor_digest(refpx[0])
            if not ad:
                ref = host.features(*refpx,taps=VISION)
                ledger.add(ref_vision=1)
            for item in pending:
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                choice = data["choices"]["a"]
                px = load(sample.data/item["image"],host.device)
                require(choice["donor"]==rid and tensor_digest(px[0])==data["query_pixels"], "J7 inputs")
                if ad:
                    pair = host.pair(refpx[0],px[0],taps=VISION)
                    ref, qry = pair["ref"], pair["qry"]
                    ledger.add(paired_tower=1)
                else:
                    qry = host.features(*px,taps=VISION)
                    ledger.add(query_vision=1)
                vectors, raw = visual(ref,qry,choice["cells"])
                check_source(raw,model,old,qid,data)
                route = j8.routes(ref["z"],qry["z"],choice["cells"])["SS"]
                info = dict(support_view_id=rid,support="R1",ref_pixels=ref_sha,query_pixels=data["query_pixels"],
                            comparison="off" if ad else "absent",selector_sha=token(data),
                            menu_pair_id=donors[p["pair_id"]],row_hashes=identity(route))
                menus = {}
                for m in MENUS:
                    vec, menus[m] = language(host,qs[qid][m],m,old["SS",m,qid],route,info)
                    vectors.update(vec)
                    ledger.add(prefills=1)
                record = write_vectors(store.path.parent/(view_key(view)+".pt"),vectors)
                store.put((view,),dict(fingerprint=fp,model=model,test="inc-semtrace",pair_id=p["pair_id"],
                                       raw=raw,dd=old["DD","base",qid][1],menus=menus,vectors=record))
                ledger.add(views=1)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(views)}",run=root)
        require(store.keys=={(view,) for view in views}, "incomplete K1 shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(views),j8=AUDIT)


if __name__=="__main__":
    run(**j8.arguments())
