"""C2. Require fixed U and validate the natural and clamped trajectories separately."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_gain_check as gain, inc_isolate_check as iso
from . import inc_restore_check as prior, inc_decode_path as w, inc_subspace as b8
from .cohort import Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

HASH = re.compile("[0-9a-f]{64}")


def verify_item(z,entry,trial,same,old,item,role,fp,donors):
    require(z["donors"]==donors and z["same_p"] is same and
            set(z["results"])=={g+a for g in w.REGIONS for a in w.ARMS},"endpoints")
    frame = dict(z,trials=[dict(peer=trial["peer"])])
    return prior.verify_item(frame,entry,[trial],old,item,role,fp)


def verify_doses(m,i,v,g,a,doc,n):
    """Layer 1 sees raw U, every later difference follows the natural support history."""
    require(set(doc["doses"])=={"ab","cd","ac"},"dose coverage")
    for cols,values in sorted(doc["doses"].items()):
        first,last = cols
        l,r = (doc["links"][k+k]["sample"] for k in cols)
        t = np.array(values,float)
        require(t.shape==(28,4) and np.isfinite(t).all(),"invalid dose shape")
        changed,dist,u,z = t.T
        require(np.all(changed==np.trunc(changed)) and np.all((0<=changed)&(changed<=n)) and
                np.all(u>0) and np.all(z>0) and np.all(dist>=0) and
                np.all((changed>0)==(dist>0)) and dist[0]==0 and u[0]==z[0] and
                changed[1:].sum()>0 and l["1"]==r["1"],"unexpected U change")
        for j,h in enumerate(changed):
            if h==0:
                require(l[str(j+1)]==r[str(j+1)],"unchanged rows with changed fingerprint")
        yield dict(model=m,pair_id=i,view_id=v,region=g,arm=a,comparison=first+last,rows=n,
                   changed_fraction=float(changed[1:].mean()/n),mean_l2=float(dist[1:].mean()),
                   mean_relative=float((2*dist/(u+z))[1:].mean()),
                   end_relative=float(2*dist[-1]/(u[-1]+z[-1])))


def trace_check(link,flow,origin,answer,n,natural,scores=None):
    left,right = flow[-2:]
    info = link["trace"]
    require(link["origin"]==origin and info["layers"]==28 and
            info["decode_steps"]==(0 if origin=="prefill" else answer["steps"]-1),"trajectory calls")
    require(set(link["sample"])==set(map(str,range(1,29))) and
            all(HASH.fullmatch(v) for v in link["sample"].values()),"fingerprint")
    if origin in ("cross","self_repeat"):
        changed,gap = info["changed"],info["max_abs"]
        require(len(changed)==len(gap)==28 and all(type(c) is int and 0<=c<=n for c in changed)
                and np.isfinite(gap).all() and all(v>=0 for v in gap) and
                all((c==0)==(v==0) for c,v in zip(changed,gap)) and not changed[0]
                and bool(sum(changed))==(left!=right),"clamped increments")
        require(link["sample"]==natural[left+left]["sample"] and
                link["selection"]==natural[right+right]["selection"],"mixed-source path")
    else:
        require(set(info)=={"layers","decode_steps"},"unexpected clamping")
    existing = link["existing"]
    if origin=="prefill":
        require(existing==dict(library=answer["library_token"],top=answer["top"],first=answer["first_token"],
                tie=answer["bf16_tie"],scores=[scores[t] for t in ("Yes","No")]),"old first step mismatch")
    else:
        require(existing is None,"unexpected old generation")


def read_out(q,m,s,trial,same,donors,lookup,z,lm,old,first,stream,fp,count,doses,clamps):
    cells = trial["readable"]
    inp,template,pos,end = iso.packet(lm,m=="ad",q,gain.ALL,cells)
    ri,vi = (tensor_digest(torch.tensor(v)) for v in (gain.ALL,cells))
    i,v,role = q["pair_id"],q["view_id"],q["role"]
    parent = (m,s,v)
    extra = ("=aa","=bb","=cc","=dd") if first else ()
    collision,reverse = {},{}
    for g in w.REGIONS:
        for a in w.ARMS:
            key = g if a=="x" else "r"+g
            base = old[parent,"u",key]
            vh = base["selection"]["row_hashes"][2]
            doc = z["results"][g+a]
            links = doc["links"]
            require(set(links)==set(w.FLOWS+extra),"wrong combination")
            doses.extend(verify_doses(m,i,v,g,a,doc,len(cells)))
            by = {}
            for flow in w.FLOWS+extra:
                left,right = flow[-2:]
                identity = w.SUP[right]
                normal = donors[right]
                px,rh = lookup[m,normal]
                link = links[flow]
                sel = link["selection"]
                emb = sel["embeds_sha256"]
                rows = [rh,ri,vh,vi]
                require(HASH.fullmatch(emb) and sel==dict(support=identity,support_view_id=normal,ref_pixels=px,
                        row_hashes=rows,template_sha256=template,pos_sha256=pos,endpoint=end,embeds_sha256=emb),
                        "wrong donor or query")
                require(collision.setdefault((template,pos,emb),rows)==rows and
                        reverse.setdefault(tuple(rows),emb)==emb,"row/embedding identity")
                saved = w.reused(flow,s,same)
                original = old[(m,identity,v),"u",key] if saved else None
                if saved:
                    osel = original["selection"]
                    require(all(osel[k]==x for k,x in sel.items()) and osel["query_cells"]==cells
                            and osel["ref_anchors"]==gain.ALL and original["input"]==inp,"S9 input")
                if saved and not first:
                    origin = "prefill"
                    row = original
                else:
                    origin = ("self_repeat" if flow in extra else "cross" if left!=right else
                              "replay" if saved else "new")
                    row = json.loads(next(stream))
                    require(row["key"]==[g,a,flow,q["question_id"]] and row["variant"]==a and
                            row["model"]==m and row["support"]==identity and row["arm"]==flow and row["region"]==g
                            and row["status"]=="passed" and row["test"]=="inc-decode-path" and row["origin"]==origin
                            and row["fingerprint"]==fp and row["selection"]==sel and row["input"]==inp
                            and 0<=row["seconds"]<np.inf and row["asked_id"]==q["question_id"]
                            and all(row[k]==q[k] for k in ("question_id","pair_id","view_id","role","kind",
                                "product","camera","small_batch","defect_code","area_bin","truth_letter","truth_semantic")),
                            "new answer")
                    count.update(generations=1,tokens=row["answer"]["steps"])
                count[origin]+=1
                if flow in extra:
                    original=by[flow[1:]]
                if original is not None:
                    require(all(row[x]==original[x] for x in b8.KEEP),"S9 or same-source replay changed")
                trace_check(link,flow,origin,row["answer"],len(cells),links,row["scores"])
                if left!=right:
                    changes = link["trace"]["changed"]
                    clamps.append(dict(model=m,pair_id=i,role=role,region=g,arm=a,flow=flow,
                           changed_fraction=sum(changes[1:])/(27*len(cells)),max_abs=max(link["trace"]["max_abs"])))
                by[flow] = row
                decoded = gain.decode(row,q,lm)
                if flow not in extra:
                    yield g,a,flow,decoded,origin


def shard(root,folder,part,s,files,cmd,proof):
    path = folder/"provenance/decode-path.json"
    cfg = c.load(path,proof)
    fp = proof[str(path)]
    m = cfg["model"]
    require(m in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and cfg==w.header(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-decode-path" and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = folder/"answers/decode-path.jsonl"
    cert = folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
            certificates=proof[str(cert)]),"log integrity")
    return m,fp,stats["counts"],cert,raw


REPLAY_PAIR = "000122bbeb1b245ad48f94dcba616a16afb898bfe98c8c4ae2e6a76cc630f7b5"


def recovered_step(root,proof,raw):
    """Keep S9 intact. Reproduce the disputed C2 input including clamped paths twice."""
    stage = "decodepath02"
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    first = root/"work/decodepath01/contextqwenR2-01"
    def selected_records(path):
        data = read(path,proof)
        return [z for z in map(json.loads,data.splitlines()) if z["pair_id"]==REPLAY_PAIR]
    def answers(path):
        rows = selected_records(path/"answers/decode-path.jsonl")
        data = {tuple(z["key"]):z for z in rows}
        require(len(rows)==len(data),"duplicate recovery answer")
        return data
    old = answers(first)
    frames = selected_records(first/"provenance/items.jsonl")
    require(len(frames)==2 and len(old)==80,"disputed pair")
    copies,devices = [],set()
    for folder,part,s,files,cmd in c.jobs(root,stage,c.X_MANIFEST,proof,"e002.inc_decode_path"):
        m,fp,count,cert,data = shard(root,folder,part,s,files,cmd,proof)
        devices.add(c.load(folder/"logs/latest.json",proof)["uuid"])
        require(m=="qwen" and s=="R2" and list(part)==[REPLAY_PAIR] and count["generations"]==128,
                "recovery pair or configuration")
        repeat = selected_records(cert)
        rows = answers(folder)
        require(len(repeat)==2 and len(rows)==128 and all(z["fingerprint"]==fp and z["status"]=="passed"
                and z["model"]==m for z in [*repeat,*rows.values()]),"rerun count")
        for z,d in zip(frames,repeat,strict=True):
            require({k:v for k,v in z.items() if k not in ("fingerprint","results")}==
                    {k:v for k,v in d.items() if k not in ("fingerprint","results")},"recovery tower")
            for ga,branches in z["results"].items():
                new = d["results"][ga]["links"]
                require(branches["doses"]==d["results"][ga]["doses"],"recovery doses")
                question = d["view_id"]+"::binary"
                for flow,link in branches["links"].items():
                    key = (*ga,flow,question)
                    answer = rows[key]
                    require(link["selection"]==new[flow]["selection"]==answer["selection"] and
                            link["sample"]==new[flow]["sample"],"rerun states or packed input")
                    trace_check(new[flow],flow,answer["origin"],answer["answer"],answer["input"]["rows_query"],
                                new,answer["scores"])
                    if link["origin"]=="prefill":
                        trace_check(link,flow,"prefill",answer["answer"],answer["input"]["rows_query"],
                                    branches["links"],answer["scores"])
                    else:
                        require(all(old[key][k]==answer[k] for k in (*b8.KEEP,"selection")),"old answer")
                for flow in ("aa","bb","cc","dd"):
                    k = (*ga,"="+flow,question)
                    answer = rows[k]
                    require(all(answer[t]==rows[(*ga,flow,question)][t] for t in b8.KEEP),"same-track replay")
                    trace_check(new["="+flow],"="+flow,"self_repeat",answer["answer"],answer["input"]["rows_query"],
                                new,answer["scores"])
        copies.append(rows)
    require(len(devices)==len(copies)==2 and set(copies[0])==set(copies[1]) and
            all(all(a[t]==copies[1][k][t] for t in (*b8.KEEP,"selection")) for k,a in copies[0].items()),
            "independent repeat")
    target, = [z for z in copies[0].values() if z["role"]=="visible" and
               (z["region"],z["variant"],z["arm"])==("p","r","cc")]
    v = target["view_id"]
    key = ("qwen","R2",v),"u","rp"
    original = raw[key]
    require(all(original["selection"][k]==value for k,value in target["selection"].items()) and
            all(original[k]==target[k] for k in b8.KEEP if k not in ("answer","scores","margin")) and
            original["scores"]!=target["scores"] and
            all(original["answer"][k]==target["answer"][k] for k in original["answer"] if k!="top") and
            original["answer"]["top"][0]==target["answer"]["top"][0],"S9/C2 conflict identity")
    raw[key] = dict(original,answer=target["answer"],scores=target["scores"],margin=target["margin"])
    return dict(pair_id=REPLAY_PAIR,model="qwen",support="R2",view_id=v,arm="cc",region="p",variant="r",
                s9_margin=original["margin"],c2_margin=target["margin"],s9_scores=original["scores"],
                c2_scores=target["scores"],s9_top=original["answer"]["top"],c2_top=target["answer"]["top"],
                embeds=target["selection"]["embeds_sha256"],stage=stage,replicas=2,devices=sorted(devices))


def audit(root,stage):
    proof = {}
    sample = Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==c.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    graph = w.design.index(root)
    design = c.load(root/"summary/restore-input/audit.json",proof)
    require(sha(read(root/"summary/restore-input/inputs.jsonl",proof))==design["sha"]["inputs.jsonl"],"graph")
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_decode_path" for j in spec["jobs"]),"mixed stage")
    entries,old,raw = prior.parents(root,graph,proof)
    recovery = recovered_step(root,proof,raw)
    lms = {m:gain.tokenizer(m) for m in w.MODELS}
    total = Counter()
    seen = set()
    outputs,doses,clamps = [],[],[]
    parsers = defaultdict(Counter)
    lookup = w.bank(entries)
    all_choices = w.choices(sample)
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,"e002.inc_decode_path"):
        m,fp,counts,cert,data = shard(root,folder,part,s,files,cmd,proof)
        ns = len({v for i in part for v in all_choices[i].values()})
        count = Counter(pairs=len(part))
        count["donor_pair" if m=="ad" else "donor_single"] = ns
        with cert.open("rb") as proofs, data.open("rb") as stream:
            for i in part:
                require(w.anchor(i)==s and (i,s) in graph and (m,i) not in seen,"anchor or pair")
                seen.add((m,i))
                pair,trial = pairs[i],graph[i,s][0]
                same = graph[i,"R1"][0]["placebo"]==graph[i,"R2"][0]["placebo"]
                require(not trial["peer"] and all(trial[k]==pair[k] for k in ("product","camera","code","bin","batch")),
                        "S9 alignment")
                parsed = {}
                for role,obj in sample.sides(pair):
                    v = obj["view_id"]
                    q = sample.by_question[v+"::binary"]
                    k = m,s,v
                    z = json.loads(next(proofs))
                    count.update(verify_item(z,entries[k],trial,same,old[k],sample.items[v],role,fp,all_choices[i]))
                    count.update(queries=1,tests=4*len(w.FLOWS))
                    side = c.SIDES[role].upper()
                    for g,a,flow,row,src in read_out(q,m,s,trial,same,all_choices[i],lookup,z,lms[m],raw,
                                                       i==part[0],stream,fp,count,doses,clamps):
                        key = g,a,flow,side
                        require(key not in parsed,"duplicate answer")
                        parsed[key] = row,src
                        book = parsers[m,g,a,flow,side]
                        book.update(n=1,tie=row["tie"],changed_tie=row["changed_tie"])
                        for kind in ("pred","strict","period","library"):
                            book[kind+"_"+(row[kind] or "invalid")]+=1
                for region in w.REGIONS:
                    for a in w.ARMS:
                        for flow in w.FLOWS:
                            record = {k:trial[k] for k in ("pair_id","product","camera","batch","code","bin","n_t")}
                            record.update(model=m,anchor=s,same_p=int(same),region=region,arm=a,flow=flow,
                                          shard=folder.name,n_u=len(trial["readable"]))
                            for tag in ("V","N"):
                                row,src = parsed[region,a,flow,tag]
                                record[tag.lower()] = row["m"]
                                record[tag+"_origin"] = src
                                record.update({tag+"_"+k:row[k] for k in ("yes","invalid","tie","changed_tie")})
                            outputs.append(record)
            require(not proofs.read(1) and not stream.read(1) and dict(count)==counts,"ledger or trailing records")
        total.update(count)
    require(len(seen)==702 and len(outputs)==702*48 and total["tests"]==2*len(outputs)
            and len(doses)==1404*12 and len(clamps)==1404*24,"coverage")
    summaries = []
    for (m,r,a,f,t),row in sorted(parsers.items()):
        item = dict(model=m,region=r,arm=a,flow=f,role=t)
        for p in ("pred","strict","period","library"):
            item.update({p+"_"+value:row[p+"_"+value] for value in ("Yes","No","invalid")})
            require(sum(item[p+"_"+v] for v in ("Yes","No","invalid"))==row["n"]==351,"decoder")
        summaries.append(dict(item,n=row["n"],tie=row["tie"],changed_tie=row["changed_tie"]))
    return proof,total,outputs,summaries,doses,clamps,recovery


def summarize(data,fields,metrics):
    groups = defaultdict(list)
    for row in data:
        groups[tuple(row[k] for k in fields)].append(row)
    for group,rows in sorted(groups.items()):
        z = dict(zip(fields,group))
        z["n"] = len(rows)
        for metric in metrics:
            x = np.array([r[metric] for r in rows],float)
            z[metric] = x.mean()
            z[metric+"_min"] = x.min()
            z[metric+"_max"] = x.max()
        yield z


def save(root,stage,out):
    require(__debug__ and stage=="decodepath01" and out==root/"summary/decode-path" and not out.exists(),"fresh")
    proof,total,outputs,summaries,doses,clamps,recovery = audit(root,stage)
    dose = list(summarize(doses,("model","region","arm","comparison"),
                          ("changed_fraction","mean_l2","mean_relative","end_relative")))
    changes = list(summarize(clamps,("model","region","arm","flow","role"),("changed_fraction","max_abs")))
    out.mkdir()
    for k,rows in (("cases",outputs),("parsers",summaries),("dose",dose),("clamp",changes),
                   ("natural",doses),("patches",clamps)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=c.X_MANIFEST,
        stage=stage,n=351,recovery=recovery,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.design,w.vision,prior,iso,b8,gain,c)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Fixed U. X discovery. AD excluding comparison entries. First symbol denotes trajectory of U, "
              "second the donor seen directly by all later readers. Natural labels reused only after full "
              "prefill, aligned embeddings and BF16 and FP32 first-step checks. One S9 mismatch uses full C2 replays. Mixed sources are diagnostics only."))
    print(out,len(outputs),len(summaries),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="decodepath01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
