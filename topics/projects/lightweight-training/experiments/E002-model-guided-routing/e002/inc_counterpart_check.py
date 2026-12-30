"""Independent J4 CPU checks. Rebuild positions, selections and paired type readouts.

Assignment optimality is certified by dual feasibility and equality on matched
edges. Dose and direction checks use per-pool Gram matrices recorded on GPU.
Visual row identities are hash attestations, not CPU re-extractions.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import inc_counterpart as worker, inc_score
from .cohort import Sample, view_key
from .config import AD_DIR, QWEN_DIR, EOS, digest, load_pilot
from .extract import TAPS
from .inc_ablate_check import require
from .inc_order_check import validate_answer
from .inc_parent import emit
from .lm import LM
from .main_table import candidates
from .questions import DEFECT_LABELS, NONE
from .runlog import tensor_digest, write_json

read = worker.read
ARMS = ("base","self","cross","normal","rotated")
FIELDS = (*DEFECT_LABELS,"QS_HS","QS_PS","E","top_margin","gate")


def certificate(proof,cells):
    pools = [(c//24//3)*8+(c%24)//3 for c in cells]
    perm = proof["perm"]
    require(proof["pools"]==pools and proof["changed"]==sorted(set(pools))
            and sorted(perm)==list(range(24)) and all(pools[i]!=pools[j] for i,j in enumerate(perm)),
            "non-permutation or donor in own region")
    dist = np.asarray(proof["dist"])
    u,v = map(np.asarray,(proof["u"],proof["v"]))
    require(dist.shape==(24,24) and u.shape==v.shape==(24,) and np.isfinite(dist).all() and (dist>=0).all(),
            "distance matrix")
    legal = np.not_equal.outer(pools,pools)
    cost = abs(dist-np.diag(dist)[:,None])
    slack = cost-u[:,None]-v[None,:]
    ix = np.arange(24),perm
    require(np.all(slack[legal]>=-1e-7) and np.all(abs(slack[ix])<=1e-7),"assignment not certified")
    return cost[ix].mean()


def geometry(proof,cells):
    mean_error = certificate(proof,cells)
    out = []
    for pool,matrix in zip(proof["changed"],proof["gram"],strict=True):
        g = np.asarray(matrix)
        require(g.shape==(9,9) and np.isfinite(g).all() and np.allclose(g,g.T)
                and np.linalg.eigvalsh(g).min()>=-1e-7*max(np.diag(g)),"invalid Gram matrix")
        norms = np.sqrt(g.diagonal())
        require((norms>0).all(),"zero direction")
        angle = np.arccos(np.clip(g[0]/(norms[0]*norms),-1,1))
        l2 = np.sqrt(np.maximum(0,g[0,0]+g.diagonal()-2*g[0]))
        require(np.all(l2[1:5]>0),"inert pool")
        for i,d,k in ((3,5,6),(4,7,8)):
            # y* = a x + b (d - <d,x>/<x,x> x). Check its distance
            # from the expected vector and from the rounded BF16 row.
            a = g[0,1]/g[0,0]
            b = math.sqrt(max(0,g[1,1]-a*g[0,1])/(g[d,d]-g[0,d]**2/g[0,0]))
            resid = np.zeros(9)
            resid[0],resid[d],resid[k] = a-b*g[0,d]/g[0,0],b,-1
            require(abs(resid@g@resid)<1e-9*g[1,1] and
                    g[i,i]+g[k,k]-2*g[i,k] <= (1/256)**2*g[k,k]+1e-10,
                    "control not tangent-matched or BF16 mismatch")
        for i,arm in enumerate(ARMS[1:],1):
            out.append(dict(pool=pool,arm=arm,n_cells=proof["pools"].count(pool),
                            cross_cell_l2_mae=mean_error,base_norm=norms[0],norm=norms[i],angle=angle[i],
                            l2=l2[i],norm_diff=norms[i]-norms[1],angle_diff=angle[i]-angle[1],
                            l2_diff=l2[i]-l2[1],l2_rel=l2[i]/l2[1]-1,
                            delta_cos=(g[i,1]-g[i,0]-g[0,1]+g[0,0])/(l2[i]*l2[1])))
    return out


def tokenizer(model):
    from transformers import AutoTokenizer
    lm = object.__new__(LM)
    lm.tok = AutoTokenizer.from_pretrained(AD_DIR if model=="ad" else QWEN_DIR,local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    return lm


def positions(anchors,cells,text,ad):
    def visual(start,indices):
        ids = torch.tensor(indices)
        return start+torch.stack((torch.zeros_like(ids),ids//24,ids%24))
    width = 100 if ad else 24
    return torch.cat((torch.arange(15).repeat(3,1),visual(15,anchors),
                      (15+width+torch.arange(2)).repeat(3,1),visual(17+width,cells),
                      (17+2*width+torch.arange(text-17)).repeat(3,1)),1)[:,None]


def layout(lm,model,q,cache):
    ad = model=="ad"
    count = 676 if ad else 576
    full = lm.ids_for(lm.template(q["body"]),[count,count])
    spans = lm.text_spans(full,q["body"])
    text = full.numel()-2*count
    vals = cache["dev"][TAPS.index(24)].float().tolist()
    require(len(vals)==576 and all(map(math.isfinite,vals)),"selection values")
    cells = sorted(sorted(range(576),key=lambda i:(-vals[i],i))[:24])
    anchors = [72*i+3*j for i in range(8) for j in range(8)]
    pos = positions(anchors,cells,text,ad)
    sel = dict(template_sha256=tensor_digest(full),pos_sha256=tensor_digest(pos),
               query_cells=cells,ref_anchors=anchors,endpoint=int(pos.max()))
    inp = dict(rows_ref=64,rows_query=24,length=text+88,text_tokens=text,stem_tokens=len(spans.stem),
               option_tokens=len(spans.options),query_index=[17+count+i for i in cells])
    return sel,inp


def answer(row,lm,q):
    validate_answer(row,q)
    z = inc_score.join(row,q)
    a = row["answer"]
    end = a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True)
            and a["decode_first"]==(row["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if end else "limit") and (end or a["steps"]==q["max_new_tokens"])
            and not any(i in EOS for i in a["ids"][:-1]) and a["first_in_candidates"]==(z["first"] in candidates(q)),
            "decode or stop")
    tokens,logits = a["top"]
    tied = {t for t,l in zip(tokens,logits) if l==logits[0]}
    if logits[-1]<logits[0]:
        votes = {t:z["scores"][k] for t,k in zip(candidates(q),q["options"]) if t in tied}
        require(z["library"]==min(tied) and z["tie"]==(len(votes)>1)
                and z["first"]==(max(votes,key=votes.get) if len(votes)>1 else min(tied)),"BF16 choice")
    return z


def semantic(z,code):
    s = {z["menu"][letter]:p for letter,p in sorted(z["scores"].items())}
    none = s.pop(NONE)
    require(s.keys()==DEFECT_LABELS.keys() and code in s, "type menu")
    winner = max(s,key=s.get)
    margin = s[code]-max(v for k,v in s.items() if k!=code)
    scores = {k:v-float(np.logaddexp.reduce([other for j,other in s.items() if j!=k])) for k,v in s.items()}
    return dict(**scores,QS_HS=s["QS"]-s["HS"],QS_PS=s["QS"]-s["PS"],E=scores[code],top_margin=margin,
                gate=s[winner]-none,actual=z["menu"].get(z["pred"],"invalid"),letter=z["pred"],
                correct=int(z["correct"]),invalid=int(z["invalid"]),forced=winner,rank1=int(margin>0),
                forced_tie=int(list(s.values()).count(s[winner])>1),bf16_tie=int(z["tie"]),
                library_changed=int(z["changed_tie"]),library=z["menu"].get(chr(z["library"]+33),"invalid"))


def shard_info(sample,shard):
    root,wave = sample.run.parent,shard.parent.name
    queue = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    cfg = read(queue)
    require(shard.parent.parent==root/"work" and cfg["stage"]==wave and cfg["run"]==str(root)
            and cfg["source_hash"]==digest(snap),"queue")
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = shard/"answers/counterpart.jsonl"
    pairfile = shard/"pairs.json"
    meta = shard/"provenance/counterpart.json"
    ids,m,fp = read(pairfile),read(meta),digest(meta)
    model = m["model"]
    cmd = ["e002.inc_counterpart","--source",str(sample.run),"--pairs",str(pairfile),"--model",model]
    files = read(snap)["files"]
    require(model in worker.PARENTS and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==worker.metadata(sample,pairfile,model) and all(files[k]==v for k,v in m["files"].items())
            and m["manifest"]==job["data_sha256"] and m["pairs_sha"]==job["pairs_sha256"]
            and len(set(ids))==len(ids)==job["n"]>0 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path)
            and end["notes"]["expected"]==len(ids)*10,"shard provenance")
    return model,ids,path,dict(source=digest(snap),queue=digest(queue),meta=fp,pairs_sha=digest(pairfile),
                               rows=len(ids)*10,sha256=end["notes"]["answers_sha"])


def validate_group(sample,model,lm,q,group,old,locator,first,ref,refs):
    require(tuple(group)==ARMS, "arm coverage")
    item = sample.items[q["view_id"]]
    path = sample.run.parent/"cache/features/qwen"/(view_key(q["view_id"])+".pt")
    cache = torch.load(path,weights_only=True,map_location="cpu")
    sel,inp = layout(lm,model,q,cache)
    sel.update(source=str(path),source_hash=digest(path),support_view_id=ref,support="R1",
               query_pixels=cache["pixels_sha256"])
    require(cache["manifest"]==sample.manifest_sha256 and cache["support_view_id"]==ref
            and cache["view_id"]==q["view_id"] and tuple(cache["taps"])==TAPS and cache["image"]==item["image_sha256"]
            and cache["support"]=="R1" and inp==old["input"],"cache or template")
    base = group["base"]
    s = base["selection"]
    proof = s["geometry"]
    cells = sel["query_cells"]
    rows = s["row_hashes"]
    require(rows[1]==tensor_digest(torch.tensor(sel["ref_anchors"])) and rows[3]==tensor_digest(torch.tensor(cells))
            and proof["query_cells"]==rows[2] and len({r["selection"]["row_hashes"][0] for r in group.values()})==5
            and len({r["selection"]["embeds_sha256"] for r in group.values()})==5,"row identities")
    require(all(old["selection"][k]==v for k,v in sel.items() if k not in ("endpoint","query_pixels")),
            "parent input")
    if model=="ad":
        require(old["selection"]["comparison"]=="off" and old["selection"]["raw_hashes"]==rows[::2]
                and all(old["selection"][k]==s[k] for k in ("embeds_sha256","ref_pixels","query_pixels")), "AD raw slots")
    else:
        require(old["selection"]["row_hashes"]==rows and tensor_digest(cache["z"][cells])==rows[2],"native rows")
    require(refs.setdefault(ref,s["ref_pixels"])==s["ref_pixels"],"support pixels")
    results = {}
    for arm,r in group.items():
        cur = r["selection"]
        require(r["parent"]==locator and r["key"]==[arm,"base",q["question_id"]]
                and r["variant"]=="base" and r["test"]=="inc-counterpart" and r["model"]==model
                and r["question_id"]==r["asked_id"]==q["question_id"] and r["support"]=="R1"
                and all(r[k]==q[k] for k in ("small_batch","defect_code")) and r["input"]==inp
                and all(cur[k]==v for k,v in sel.items()) and cur["ref_pixels"]==s["ref_pixels"]
                and cur["row_hashes"][1:]==rows[1:] and r["seconds"]>=0
                and r["replay"]==(arm=="base" and first),"wrong request or input")
        if arm=="base":
            require(all(r[k]==old[k] for k in ("answer","scores","margin","body_sha256"))
                    and ("reused_from" not in r if first else r.get("reused_from")==old["arm"] and r["seconds"]==0),
                    "replay or reuse")
        else:
            require("reused_from" not in r and "geometry" not in cur,"unexpected reuse")
        results[arm] = answer(r,lm,q)
    return results,geometry(proof,cells)


def paired(answers):
    for (model,pid,side,arm),case in answers.items():
        normal = answers[model,pid,"N",arm]
        visible = answers[model,pid,"V",arm]
        base = answers[model,pid,side,"base"]
        for k in FIELDS:
            case["D_"+k] = visible[k]-normal[k]
            case["base_minus_"+k] = base[k]-case[k]
        for k in ("correct","rank1"):
            case[k+"_gain"] = int(case[k]>base[k])
            case[k+"_loss"] = int(case[k]<base[k])
    return list(answers.values())


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    out = args.out.resolve()
    require(not out.exists() and not any(out.is_relative_to(sample.run.parent/name)
            for name in ("dataset","cache","work","config","provenance")), "unsafe output")
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="type"}
    pairs = {p["pair_id"]:p for p in sample.pairs}
    require(len(questions)==720 and len(pairs)==360,"X full cohort")
    splits,batches = {},{}
    for name in ("expand_1","expand_2"):
        path = sample.run.parent/"config"/(name+".json")
        ids = read(path)
        require(len(ids)==len(set(ids))==180 and not batches.keys() & set(ids), "batch sizes or overlap")
        splits[name] = digest(path)
        batches.update(dict.fromkeys(ids,name))
    require(batches.keys()==pairs.keys(), "batch coverage")
    parents = {m:worker.originals(sample,m,questions) for m in worker.PARENTS}
    lms = {m:tokenizer(m) for m in worker.PARENTS}
    shards,refs,answers,pools = {},{},{},[]
    missing = {m:set(pairs) for m in worker.PARENTS}
    for shard in args.runs:
        model,ids,path,attest = shard_info(sample,shard.resolve(strict=True))
        require(set(ids)<=missing[model],"extra or duplicate pairs")
        missing[model].difference_update(ids)
        shards[str(path)] = attest
        with path.open() as f:
            for pid in ids:
                pair = pairs[pid]
                v = sample.items[pair["visible"]["view_id"]]
                code = v["defect_code"]
                for side,role in (("N","normal"),("V","visible")):
                    qid = pair[role]["view_id"]+"::type"
                    q = questions[qid]
                    group = {}
                    for arm in ARMS:
                        row = json.loads(next(f))
                        require(row["arm"]==arm and row["fingerprint"]==attest["meta"],"order or fingerprint")
                        group[arm] = row
                    values,geo = validate_group(sample,model,lms[model],q,group,*parents[model][qid],
                                                pid==ids[0],pair["support"]["R1"],refs)
                    indices = group["base"]["selection"]["query_cells"]
                    require(indices==parents["qwen"][qid][0]["selection"]["query_cells"],"physical mismatch")
                    cov = np.asarray(v["coverage"]).reshape(-1)
                    common = dict(model=model,batch=batches[pid],pair_id=pid,product=pair["product"],camera=pair["camera"],code=code,
                                  bin=pair["visible"]["area_bin"],side=side,question_id=qid)
                    pools.extend(dict(**common,**g) for g in geo)
                    for arm,z in values.items():
                        answers[model,pid,side,arm] = dict(**common,arm=arm,truth=q["truth_semantic"],
                            coverage=float(cov[indices].sum()/cov.sum()) if side=="V" else None,
                            replay=int(group[arm]["replay"]),path=str(path),**semantic(z,code))
            require(next(f,None) is None,"extra answer")
    require(not any(missing.values()) and len(answers)==7200,"missing rows")
    out.mkdir(parents=True,exist_ok=False)
    emit(out/"cases.csv",paired(answers))
    emit(out/"geometry.csv",pools)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,shards=shards,
        parents=worker.PARENTS,splits=splits,arms=ARMS,checker=digest(__file__),scorer=digest(inc_score.__file__),
        sha={p.name:digest(p) for p in out.glob("*.csv")},questions=len(questions),rows=len(answers),
        note="Interventions use the source question label only for paired diagnostics. D columns repeat V minus N."))
    print(out,len(answers),"rows",len(pools),"pool controls")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
