"""V1. Rebuild the three-object design, audit actual edges, then score raw physical answers."""
import argparse
import ast
import tarfile
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_gain_check as gain, inc_isolate_check as iso
from . import inc_sender as w, inc_subspace as b8
from .cohort import Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

HASH = re.compile("[0-9a-f]{64}")


def physical(z,m,doc,entries,sample,fp,technical):
    i,j,a,same,t,views,vi = doc
    require(z["views"]==views and z["key"]==[i] and z["peer"]==j and z["pair_id"]==i and
            z["anchor"]==a and z["status"]=="passed" and z["model"]==m and
            z["fingerprint"]==fp and set(z["links"])==set(w.RECEIVERS) and
            z["images"]=={r:sample.items[v]["image_sha256"] for r,v in views.items()},"assignment")
    trace = z["trace"]
    ad = m=="ad"
    w.vi.check_trace(trace,ad,t["truth"],t["placebo"])
    require(set(trace["supports"])==set(w.SUPPORTS),"support coverage")
    if ad:
        require(trace["ref_z"]==trace["supports"][a]["z"] and
                trace["ref_pixels"]==trace["supports"][a]["pixels"],"first support")
    for r,v in views.items():
        for s in w.SUPPORTS:
            e = entries[m,s,v]
            require(trace["supports"][s]==dict(ref=e["ref"],pixels=e["ref_pixels"],z=e["ref_z_sha"])
                  and trace["stocks"][r]["pixels"]==e["query_pixels"] and e["query_sha"]==trace["stocks"][r]["z"]
                  and (s!=a or e["ref"]==t["support_id"]),"M7 pixels or stock z")
        require(set(z["links"][r])=={"".join(k) for k in w.edits(r)},"receiver coverage")
        for key in w.edits(r):
            _,d,g,k = key
            tag = "".join(key)
            part = z["links"][r][tag]
            original = trace["stocks"][r]
            obs = original if r==d else trace["variants"][tag]
            require(set(part["results"])==set(w.SUPPORTS) and (part["z"],part["u"])==(obs["z"],obs["u"]),
                    "arm or U hash")
            if r==d:
                require(part["u"]==trace["identity"][r]["u"],"identity")
                continue
            dose = obs["dose"]
            change = obs["delta"]
            require(bool(change["z"]["changed_rows"])==(original["u"]!=obs["u"]),"U dose vs readout")
            summary = dict(model=m,pair_id=i,product=t["product"],camera=t["camera"],peer=j,
                           receiver=r,donor=d,region=g,kind=k,n_t=t["n_t"],n_u=len(t["readable"]))
            for name,group in (("source",dose),("output",change)):
                for tap,values in group.items():
                    n = t["n_t"]*64 if name=="source" else len(t["readable"])*(1 if tap=="z" else 4)
                    label = name+"_"+tap
                    summary[label+"_change"] = values["changed_rows"]/n
                    summary[label+"_relative"] = values["relative_l2"]
                    summary[label+"_l2"] = values["l2"]
            technical.append(summary)
    return trace["counts"]


def bind_parents(prior,proof):
    """Look up complete original answer records, including variant and status.

    The compact sender-input parent only projects KEEP. Rejoin by full key on
    the already checked raw shards, retaining the row's actual decode metadata.
    """
    needed = defaultdict(list)
    for endpoint in prior.values():
        parent = endpoint["parent"]
        if parent:
            key = parent["source"],endpoint["model"],endpoint["support"],tuple(parent["key"])
            needed[key].append(parent)
    names = {p+".jsonl":p for p in ("isolate","restore","decode-path")}
    found = set()
    for path,expected in sorted(proof.items()):
        f = Path(path)
        if f.name not in names or f.parent.name!="answers":
            continue
        require(digest(f)==expected,"parent changed after source replay")
        with f.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                k = names[f.name],row["model"],row["support"],tuple(row["key"])
                if k not in needed:
                    continue
                require(k not in found and row["status"]=="passed" and
                        row["variant"]==("r" if k[0]=="decode-path" else "a"),"invalid parent record")
                found.add(k)
                for parent in needed[k]:
                    require(parent["content"]=={j:row[j] for j in b8.KEEP} and
                            parent["selection"]=={j:row["selection"][j] for j in w.data.FIELDS},
                            "source projection changed")
                    parent["row"] = row
    require(found==set(needed),"missing raw parent")


def read_out(q,m,r,doc,z,prior,lm,first,stream,fp,count):
    i,j,a,same,t,views,vi = doc
    v = views[r]
    cells = t["readable"]
    inp,template,pos,end = iso.packet(lm,m=="ad",q,gain.ALL,cells)
    ri = tensor_digest(torch.tensor(gain.ALL))
    done,answers,reverse = {},{},{}
    for _,d,g,k in w.edits(r):
        tag = r+d+g+k
        part = z["links"][r][tag]
        for s in w.SUPPORTS:
            ref = z["trace"]["supports"][s]
            base = prior[i,m,s,r]
            require((base["view_id"],base["peer"],base["anchor"],base["vi"])==(v,j,a,vi),"question provenance")
            parent = base["parent"] if d==r else None
            link = part["results"][s]
            sel = link["selection"]
            emb = sel["embeds_sha256"]
            rows = [ref["z"],ri,part["u"],vi]
            require(HASH.fullmatch(emb) and sel==dict(support=s,support_view_id=ref["ref"],row_hashes=rows,
                template_sha256=template,pos_sha256=pos,endpoint=end,embeds_sha256=emb),"physical input")
            sig = template,pos,emb
            previous = done.get(sig)
            if previous:
                require(previous[2]==sel,"alias collision")
            done.setdefault(sig,(tag,s,sel))
            require(reverse.setdefault(tuple(rows),emb)==emb,"inconsistent identical rows")
            src = "alias" if previous else ("replay" if first else "reuse") if parent else "new"
            require(link==dict(selection=sel,origin=src,alias=list(previous[:2]) if previous else None),
                    "reuse policy")
            if parent:
                require(parent["selection"]==sel and not previous,"natural baseline")
            count[src]+=1
            if src in ("replay","new"):
                row = json.loads(next(stream))
                require(row["key"]==[i,r,d,g,k,s,q["question_id"]] and row["status"]=="passed"
                    and row["variant"]==k and row["arm"]==tag and row["region"]==g and row["donor"]==d
                    and row["model"]==m and row["receiver"]==r and row["partition"]==i and row["support"]==s
                    and row["origin"]==src and row["fingerprint"]==fp and row["selection"]==sel
                    and row["test"]=="inc-sender" and 0<=row["seconds"]<np.inf,"answer key")
                count.update(generations=1,tokens=row["answer"]["steps"])
            else:
                row = answers[previous[:2]] if previous else parent["row"]
            if parent:
                require(all(row[x]==parent["content"][x] for x in b8.KEEP),"natural replay differs")
            require(row["input"]==inp and row["asked_id"]==q["question_id"]
                and all(row[x]==q[x] for x in ("question_id","view_id","pair_id","role","kind","product",
                "camera","small_batch","defect_code","area_bin","truth_letter","truth_semantic")),"question")
            answers[tag,s] = row
            yield d,g,k,s,src,parent["source"] if parent else "",gain.decode(row,q,lm)


def account_only(old, new):
    """Require byte-identical Python outside the final release ledger."""
    def parts(raw):
        tree = ast.parse(raw)
        target, = [x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="stage_rows"]
        blocks = raw.splitlines(keepends=True)
        return blocks[:target.lineno-1],blocks[target.end_lineno:]
    require(parts(old)==parts(new), "V1 change outside resource accounting")


def worker_files(root,stage,model,files,proof):
    """V1 was active when the user requested final release instead of a hold.

    The changed function summarizes dispatch logs offline. It is not called
    by generation. Require both exact files, the original stage archive and
    the model-specific split of worker headers. All other runs stay strict.
    """
    if (root.name,stage,model)!=("20261230T024259Z-gpu41-554524b5f01645379b35c522ef725b85","sender01b","qwen"):
        return files
    path = "e002/inc_account.py"
    new = read(root/"provenance/sender-accounting/inc_account.py",proof)
    new_sha = sha(new)
    require(new_sha=="dff22b8c2a88e67e9df704f272a371ef8ab309b1cf39b379b8198ba4e28a435f","V1 accounting supplement")
    with tarfile.open(root/"provenance"/stage/"source.tar.gz") as tar:
        old = tar.extractfile(path).read()
    require(sha(old)==files[path]=="385c8b4a8e8de72109899f86899a94cff5890677af60665ea7c2a3144722718a",
            "V1 accounting dispatch source")
    account_only(old,new)
    return {**files,path:new_sha}


def shard(root,folder,part,s,files,cmd,proof):
    path = folder/"provenance/sender.json"
    cfg = c.load(path,proof)
    fp = proof[str(path)]
    m = cfg["model"]
    files = worker_files(root,folder.parent.name,m,files,proof)
    require(m in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and cfg==w.header(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-sender" and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = folder/"answers/sender.jsonl"
    cert = folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
            certificates=proof[str(cert)]),"log integrity")
    return m,fp,stats["counts"],cert,raw


def audit(root,stage):
    proof = {}
    sample = Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==c.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    graph = w.data.design.index(w.history(root))
    shapes = {doc[0]:doc for doc in w.data.visit(pairs,graph)}
    prior = w.data.index(w.history(root),proof)
    bind_parents(prior,proof)
    entries,_ = b8.index(w.history(root))
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(len(spec["jobs"])==32 and all(j["cmd"][0]=="e002.inc_sender" for j in spec["jobs"]),"stage")
    lms = {m:gain.tokenizer(m) for m in w.MODELS}
    total = Counter()
    seen = set()
    cases,tech = [],[]
    parsers = defaultdict(Counter)
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,"e002.inc_sender"):
        m,fp,counts,cert,raw = shard(root,folder,part,s,files,cmd,proof)
        count = Counter(pairs=len(part))
        with cert.open("rb") as docs, raw.open("rb") as stream:
            for i in part:
                doc = shapes[i]
                _,j,a,same,t,views,vi = doc
                require(s==a and (m,i) not in seen and
                        all(pairs[i][v]==t[v] for v in ("product","camera","batch","bin","code")),"shard")
                seen.add((m,i))
                z = json.loads(next(docs))
                count.update(physical(z,m,doc,entries,sample,fp,tech))
                count.update(queries=3,tests=78)
                count.update({"second_pair":1} if m=="ad" else {"single_ref":2})
                for r in w.RECEIVERS:
                    v = views[r]
                    q = sample.by_question[v+"::binary"]
                    require(q["pair_id"]==(j if r=="O" else i) and
                            q["role"]==("visible" if r=="V" else "normal"),"receiver label")
                    for d,g,k,b,src,parent,y in read_out(q,m,r,doc,z,prior,lms[m],i==part[0],stream,fp,count):
                        case = {h:t[h] for h in ("pair_id","product","camera","batch","bin","code","n_t")}
                        case.update(peer=j,anchor=a,same_p=int(same),n_u=len(t["readable"]),view_id=v,
                            model=m,support=b,receiver=r,donor=d,region=g,kind=k,origin=src,parent=parent,
                            shard=folder.name,answer_hash=y["answer_sha256"])
                        case.update({col:y[col] for col in ("m","yes","invalid","tie","changed_tie")})
                        cases.append(case)
                        book = parsers[m,b,r,d,g,k]
                        book.update(n=1,tie=y["tie"],changed_tie=y["changed_tie"])
                        for f in ("pred","strict","period","library"):
                            book[f+"_"+(y[f] or "invalid")]+=1
            require(not docs.read(1) and not stream.read(1) and dict(count)==counts,"ledger or trailing records")
        total.update(count)
    require(len(seen)==702 and len(cases)==total["tests"]==54756 and len(tech)==702*36,"coverage")
    summaries = []
    for (m,s,r,d,g,k),row in sorted(parsers.items()):
        item = dict(model=m,support=s,receiver=r,donor=d,region=g,kind=k)
        for p in ("pred","strict","period","library"):
            item.update({p+"_"+v:row[p+"_"+v] for v in ("Yes","No","invalid")})
            require(sum(item[p+"_"+v] for v in ("Yes","No","invalid"))==row["n"]==351,"decoder")
        summaries.append(dict(item,n=row["n"],tie=row["tie"],changed_tie=row["changed_tie"]))
    require(len(summaries)==156,"parser matrix")
    return proof,total,cases,summaries,tech


def describe(tech):
    def key(z):
        return tuple(z[k] for k in ("model","receiver","donor","region","kind"))
    groups = defaultdict(list)
    for row in tech:
        groups[key(row)].append(row)
    for (m,r,d,g,k),rows in sorted(groups.items()):
        require(len(rows)==351 and len({row["pair_id"] for row in rows})==351,"technical coverage")
        for layer in ("source_k","source_v",*("output_"+v for v in w.vi.TAPS)):
            x,y,z = np.array([[row[layer+"_"+f] for f in ("change","relative","l2")] for row in rows]).T
            require(np.isfinite([x,y,z]).all() and np.all((0<=x)&(x<=1)) and np.all((x>0)==(y>0)),"dose")
            yield dict(model=m,receiver=r,donor=d,region=g,kind=k,layer=layer,n=len(rows),
                inactive=int((x==0).sum()),mean_changed=x.mean(),mean_relative=y.mean(),
                median_relative=np.median(y),p95_relative=np.quantile(y,.95),mean_l2=z.mean())


def save(root,stage,out):
    require(__debug__ and stage in ("sender01","sender01b") and out==root/"summary/sender" and not out.exists(),"fresh")
    proof,total,outputs,summaries,tech = audit(root,stage)
    doses = list(describe(tech))
    out.mkdir()
    for k,rows in (("cases",outputs),("parsers",summaries),("dose",doses),("technical",tech)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=c.X_MANIFEST,
        stage=stage,n=351,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.data,w.vi,iso,b8,gain,c)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="X, C2 geometry, 576 normal and all U, natural positions, no comparison rows. Same-coordinate "
              "K (observed after RoPE), V or both from d to r at block 8 for U receivers reading g. Later blocks live. "
              "The reference shown to the LM changes while all query vectors stay fixed. "
              "O uses the peer normal image, question, and truth with the current partition. "
              "All results are conditional on these reused products and object assignments."))
    print(out,len(outputs),len(summaries),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="sender01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
