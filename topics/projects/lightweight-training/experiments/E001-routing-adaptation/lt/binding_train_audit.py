"""J3. Verify training transfers and test unchanged individual images under a common O5 menu."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from . import binding_train as bt, binding_signal as bs, swap_score as swap, field_order as fo
from .control_score import digest, load_panels, read, stable
from .data import load_rows
from .host import Adapter, tensor_hash
from .key_access_audit import bootstrap, metrics, save
from .learn import model_hash
from .locks import ROOT
from .matched_train import grouped_pairs
from .score_io import check, NONE, unique_keys
from .swap_brief import EXP, receipt

PLAN = EXP/"configs/j3-train-64.json"
CONFIG = "b9887cf80989b163fef40eae1ed2df3a970535e4560fc2289577972189129356"
ARMS = tuple(f"{a}_{b}" for a,b in bt.ARMS)
PAIRS = ((1,0),(2,1),(5,1),(3,2),(4,2),(3,4),(6,5),(7,5),(6,7),(2,5),(3,6),(4,7))


def contract(c,mode,locks):
    bt.validate(c)
    check(c["k"]==64 and mode==c["binding_layout"]+"_"+c["binding_task"] and mode in ARMS
          and not c.get("resume"),"J3 mode")
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"snapshot")
    files = read(src/"sha256.json")
    for name in ("binding_signal","binding_train","learn","worker","host","evidence","matched_train"):
        key = "lt/"+name+".py"
        check(digest(src/key)==files[key],"snapshot drift")
        if name.startswith("binding"):
            check(digest(EXP/key)==files[key],"operator changed")
    stable(locks,"protocol",[c[k] for k in ("model_revision","dataset_revision","precision","attention",
                                            "seed","env_hash")],"protocol")


def assignments(rows,task):
    grouped = defaultdict(set)
    for a,b in grouped_pairs(rows):
        if a["pair_kind"]=="VV":
            grouped[a["category"]].add(a["pair_id"])
    check(len(grouped)==24 and all(len(v)==2 for v in grouped.values()),"VV counts")
    return {pid:(("appearance","position")[i] if task=="split" else task)
            for ids in grouped.values() for i,pid in enumerate(sorted(ids))}


def original(slots,layout,vid,support,locks):
    ref,q = slots
    b = q["meta"]["binding"]
    idx = q["idx"]
    peaks = b["peaks"]
    best = [idx.index(i) if i in idx else -1 for i in peaks]
    vals = q["meta"]["selected_wide"]
    check(ref["meta"]["name"]=="pool" and len(ref["idx"])==16 and len(idx)==len(vals)==64
          and q["meta"]["name"]=="wide" and q["meta"]["k"]==64 and q["meta"]["hw"]==[16,16]
          and q["meta"]["evidence"]=="map" and q["meta"]["control"]=="aligned" and np.isfinite(vals).all()
          and idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256 and q["sources"]==[[i] for i in idx]
          and b["layout"]==layout and b["version"]==bs.VERSION and b["component"]=="original"
          and [2*(i//128)+(i%16)//8 for i in peaks]==list(range(4)) and b["peak_slots"]==best
          and (layout=="native" or min(best)>=0),"peak assignment")
    sites = torch.tensor([[float(i==p) for p in peaks] for i in idx])
    check(tensor_hash(sites)==b["sites_sha256"] and tensor_hash(torch.tensor(b["p"]))==b["p_sha256"]
          and all(len(bytes.fromhex(h))==32 for h in (b["t_sha256"],b["map_sha256"],q["adapted_sha256"],
                  q["extra_sha256"],q["feature_sha256"])),"channel hashes")
    if min(best)>=0:
        check(np.allclose(torch.softmax(32*torch.tensor(vals)[best],0).numpy(),b["p"],atol=2e-6,rtol=0),
              "peak probabilities")
    stable(locks,("ref",support),ref,"support")
    stable(locks,("peaks",vid),(peaks,b["p"]),"same dense peaks")
    stable(locks,("raw",vid,layout=="native"),(idx,vals,q["feature_sha256"],q["extra_sha256"],
           b["t_sha256"],b["map_sha256"],b["sites_sha256"]),"raw inputs")


def selections(locks,rows):
    counts = Counter()
    for r in rows:
        v = r["view_id"]
        native,x,*_ = locks["raw",v,True]
        kept,y,*_ = locks["raw",v,False]
        peaks,_ = locks["peaks",v]
        scores = dict(zip(native,x))
        for j,d in zip(kept,y,strict=True):
            stable(scores,j,d,"overlapping scores")
        order = sorted(scores,key=lambda i:(-scores[i],i))
        quadrants = [next(i for i in order if 2*(i//128)+(i%16)//8==k) for k in range(4)]
        check(sorted(order[:64])==native and quadrants==peaks and
              sorted(peaks+[i for i in order if i not in peaks][:60])==kept,"wide vs guaranteed")
        counts[len(set(native)-set(kept))]+=1
    return dict(counts)


def exchange(a,b,extra,component,donor):
    ref,q = a["slots"]
    before = q["meta"]["binding"]
    donor_meta = b["slots"][1]["meta"]["binding"]
    support,out = extra["slots"]
    body = {k:v for k,v in out.items() if k not in ("extra_sha256","adapted_sha256","meta")}
    expected = dict(before,component=component,original_t_sha256=before["t_sha256"],
                    original_p_sha256=before["p_sha256"],original_p=before["p"])
    if component in ("appearance","both"):
        expected["t_sha256"] = donor_meta["t_sha256"]
    if component in ("position","both"):
        expected.update(p=donor_meta["p"],p_sha256=donor_meta["p_sha256"])
    check(extra["donor"]==donor and support==ref==b["slots"][0] and body==
          {k:v for k,v in q.items() if k not in ("extra_sha256","adapted_sha256","meta")}
          and out["meta"]==dict(q["meta"],binding=expected)
          and extra["positions"]==a["positions"][1:] and extra["lengths"]==a["lengths"][1:],"transfer")
    changed = any(expected[k]!=before[k] for k in ("t_sha256","p_sha256"))
    moved = q["adapted_sha256"]!=out["adapted_sha256"]
    check((q["extra_sha256"]!=out["extra_sha256"])==changed and (changed or not moved),"unchanged inputs")
    return moved


def audit_batch(rows,items,i,components,mode,tok,locks):
    layout,task = mode.split("_")
    original_ce,extra_ce = [],[]
    moved = 0
    distributions = [Counter(),Counter()]
    for j,it in enumerate(items):
        r,other = rows[j],rows[j^1]
        q = [r["questions"][f] for f in swap.FIELDS]
        component = components.get(r["pair_id"])
        expected = dict(i=i*8+j,epoch=0,view_id=r["view_id"],route="wide",k=64,supports=r["support_view_ids"][:1],
                        qids=[x["question_id"] for x in q],binding_task=task,binding_layout=layout,
                        binding_signal=bs.VERSION,pair_id=r["pair_id"],pair_kind=r["pair_kind"],
                        pair_side=j%2,component=component)
        check(it["step"]==r["pair_batch"]==i and all(it[k]==v for k,v in expected.items())
              and len(it["ce"])==3 and [fo.positions(fo.tokens(tok,x["prompt"],1),it["slots"],16)
              for x in q]==list(zip(it["positions"],it["lengths"],strict=True)),"original training request")
        original(it["slots"],layout,r["view_id"],expected["supports"][0],locks)
        if not i:
            stable(locks,("initial",layout=="native",j),it["slots"][1]["adapted_sha256"],"initial output")
        original_ce.extend(it["ce"])
        e = it["extra"]
        if component is None:
            check(e is None,"unexpected extra questions")
            continue
        moved += exchange(it,items[j^1],e,component,other["view_id"])
        targets = []
        for field,part in (("type","appearance"),("loc","position")):
            x,y = r["questions"][field],other["questions"][field]
            check(x["prompt"]==y["prompt"] and x["option_ids"]==y["option_ids"] and
                  x["target"]!=y["target"] and NONE not in (x["semantic_answer"],y["semantic_answer"]),"menu")
            targets.append(y if component in (part,"both") else x)
            for dist,t in zip(distributions,(x,targets[-1])):
                dist[field,t["answer"],t["semantic_answer"]]+=1
        check(e["qids"]==[t["question_id"] for t in targets] and e["targets"]==[t["target"] for t in targets]
              and len(e["ce"])==2,"conditional target order")
        extra_ce.extend(e["ce"])
    check(distributions[0]==distributions[1] and len(original_ce)==24 and len(extra_ce)==4
          and np.isfinite(original_ce+extra_ce).all(),"supervision counts or label mix")
    return np.mean(original_ce),np.mean(extra_ce),moved


@torch.no_grad()
def checkpoint(state,model,base,locks):
    check(state["arch"]==model.name,"checkpoint architecture")
    model.load_state_dict(state["weights"])
    check(all(torch.equal(v,base[n]) and v.dtype==base[n].dtype for n,v in model.base.state_dict().items()),
          "frozen A2")
    active = [p for p in model.parameters() if p.requires_grad]
    enabled = model.layout in ("peak","spread")
    check(sum(p.numel() for p in active)==(619264 if enabled else 463488)
          and sum(len(g["params"]) for g in state["opt"]["param_groups"])==len(active),"capacity")
    if not enabled or not state["step"]:
        check(not model.content_up.weight.count_nonzero(),"unexpected projection")
    if not state["step"]:
        check(not model.up.weight.count_nonzero() and not model.up.bias.count_nonzero(),"nonzero residual")
        stable(locks,"start",model_hash(model),"weight initialization")
    if state["step"]==48 and enabled:
        check(model.content_up.weight.count_nonzero()>0,"inactive trained branch")
    return model_hash(model)


@torch.no_grad()
def projection(model,row,recorded):
    """Replay one fitted projection from a real training input, using only the locked CPU cache."""
    from .routes_map_extract import load as cache
    q,_,qsha = cache(row["view_id"],row["image_sha256"])
    r,_,rsha = cache(row["support_view_ids"][0],row["support_sha256s"][0])
    slot = bs.slots(bs.Routes(q,[r]),64,model.layout)[1]
    x,z = slot["extra"],slot["z"]
    # Independently unpack t, p and the four destinations.
    t = x[:16,8:88].reshape(1,-1)
    inputs = torch.cat((t.expand(4,-1),torch.eye(4)),1)
    up = model.content_up(F.gelu(model.content_down(inputs)))*x[0,88:92,None]
    write = torch.zeros_like(z,dtype=torch.float32)
    if model.layout in ("peak","spread"):
        offsets = slot["meta"]["binding"]["peak_slots"]
        write[offsets] = up if model.layout=="peak" else up.mean(0)
    prior = model.up(F.gelu(model.down(x[:,:8].contiguous())))
    plain = model.base(z).float()
    out = model(z,x)
    check(torch.equal(out,(plain+(prior+write)).bfloat16()),"projected residual")
    return dict(view=row["view_id"],query=qsha,reference=rsha,output=tensor_hash(out),
                cpu_same_indices=recorded["idx"]==slot["idx"].tolist(),
                cpu_same_extra=recorded["extra_sha256"]==tensor_hash(x),
                projected_rows=int((write.abs().amax(1)>0).sum()),
                after_rounding=int((out!=(plain+prior).bfloat16()).any(1).sum()))


def training(d,job,mode,rows,tok,base,locks):
    c,ledger,ev = receipt(d,"train")
    contract(c,mode,locks)
    check(c["label"]==ev["label"] and all(c[k]==v for k,v in job.items() if k!="parents")
          and set(job["parents"])<=set(c["parents"]) and Path(c["init"]).parent.name in c["parents"]
          and c["manifests"]=={str(ROOT/"manifests/j2_matched_384.jsonl"):bt.LOCK},"training source")
    names = ["stream.json","updates.jsonl","inputs.jsonl.gz","result.json"]+[f"step-{i:05d}.pt" for i in (0,24,48)]
    check(all(digest(d/n)==ledger[n]["sha256"] for n in names),"training evidence hash")
    r = read(d/"result.json")
    model = bs.BindingAdapter(Adapter("m512"),c["binding_layout"])
    check(r["complete"] and r["step"]==r["total_steps"]==48 and r["initial_step"]==r["teacher_calls"]==0
          and r["cache_hits"]==768 and r["cache_writes"]==0 and r["arch"]==model.name
          and r["training_routes"]=={"wide":384} and r["stream"]==digest(d/"stream.json")
          and (r["original_questions"],r["extra_questions"])==(1152,192)
          and r["trainable"]==sum(p.numel() for p in model.parameters() if p.requires_grad)
          and r["binding_layout"]+"_"+r["binding_task"]==mode,"optimizer schedule")
    models = {}
    for step in (0,24,48):
        state = torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        check(state["step"]==step and state["stream"]==r["stream"],"checkpoint stream")
        models[step] = checkpoint(state,model,base,locks)
        del state
    check(models[48]==r["model_hash"],"model receipt")
    with gzip.open(d/"inputs.jsonl.gz") as file:
        items = [json.loads(x,object_pairs_hook=unique_keys) for x in file]
    check(len(items)==384 and read(d/"stream.json")==[{k:v for k,v in a.items()
          if k not in ("step","lengths","positions","slots","ce","extra")} for a in items],"training stream")
    updates = [json.loads(x) for x in (d/"updates.jsonl").read_text().splitlines()]
    check(len(updates)==48,"steps")
    comp = assignments(rows,c["binding_task"])
    moved = 0
    for i,u in enumerate(updates):
        chunk = slice(i*8,i*8+8)
        a,b,n = audit_batch(rows[chunk],items[chunk],i,comp,mode,tok,locks)
        check(u["step"]==i+1 and u["lr"]==.001 and (u["original_questions"],u["extra_questions"])==(24,4)
              and abs(u["ce"]-a)<2e-6 and abs(u["extra_ce"]-b)<2e-6
              and abs(u["objective"]-(6*a+b)/7)<2e-6 and (u.get("binding_grad",0)>0)==
              (model.layout in ("peak","spread")),"objective mismatch")
        moved+=n
    check(abs(np.mean([u["objective"] for u in updates])-r["mean_objective"])<1e-7,"total loss")
    sample = next(i for i,r in enumerate(rows) if r["pair_kind"]=="VV")
    probe = projection(model,rows[sample],items[sample]["slots"][1])
    return dict(**ev,mode=mode,models=models,projection=probe,final_sha=ledger["step-00048.pt"]["sha256"],
                source=c["source_hash"],trainable=r["trainable"],components=dict(Counter(comp.values())),
                adapted_changed=moved,original=r["original_questions"],conditional=r["extra_questions"])


def evaluations(paths,kind,locks):
    out = {}
    for d in paths:
        check(d.resolve()==ROOT/"runs"/d.name,"evaluation path")
        c,ledger,ev = receipt(d,"eval")
        l,t = c["binding_layout"],c["binding_task"]
        mode = l+"_"+t
        contract(c,mode,locks)
        parent = Path(c["init"]).parent
        check(c["label"]==ev["label"]==f"J3-{kind}-64-{l}-{t}" and mode not in out
              and c["panels"]==(["dev1","dev2"] if kind=="dev" else list(swap.PANELS))
              and c["init"]==str(parent/"step-00048.pt") and parent.resolve()==ROOT/"runs"/parent.name
              and parent.name in c["parents"],"deployment conditions")
        stable(locks,("parent",mode),(parent,c["adapter"],c["init_sha256"]),"B4/B1 weights")
        out[mode] = (d,c,ev)
    check(set(out)==set(ARMS),"deployment coverage")
    return out


def load(dev_paths,swap_paths):
    check(digest(PLAN)==CONFIG,"fit plan drift")
    spec = read(PLAN)
    jobs = {j["binding_layout"]+"_"+j["binding_task"]:dict(spec["common"],**j) for j in spec["jobs"]}
    origin = Path(jobs[ARMS[0]]["init"])
    _,ledger,info = receipt(origin.parent,"train")
    check(digest(origin)==ledger[origin.name]["sha256"]==bt.A2 and info["label"]=="A2-original","origin")
    base = torch.load(origin,map_location="cpu",weights_only=False)["weights"]
    train_path = ROOT/"manifests/j2_matched_384.jsonl"
    check(digest(train_path)==bt.LOCK and digest(fo.TOKENIZER)==read(ROOT/"provenance/model.json")[
          "files"][str(fo.TOKENIZER)][0],"manifest or tokenizer")
    train = load_rows(train_path)
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks,records,files = {},{},[]
    dev,paired = evaluations(dev_paths,"dev",locks),evaluations(swap_paths,"swap",locks)
    panels = load_panels(ROOT/"manifests",("dev1","dev2"),1,files)
    ordinary = panels["dev1"]+panels["dev2"]
    b4,b1 = {},{}
    for mode in ARMS:
        parent,ad,sha = locks["parent",mode]
        tr = training(parent,jobs[mode],mode,train,tok,base,locks)
        check(tr["final_sha"]==sha,"final checkpoint not deployed")
        records[mode] = dict(training=tr)
        for kind,(d,c,ev) in (("dev",dev[mode]),("swap",paired[mode])):
            if kind=="dev":
                block = defaultdict(dict)
                run = fo.collect(d,panels,1,tok,defaultdict(dict),block,files)
                b4[mode] = block[ad+"/wide"]
                expected = ordinary
            else:
                # Independent layout locks for native wide versus the guaranteed four peaks.
                rows,answers,meta = swap.collect(ROOT/"manifests",[d])
                b1[mode] = answers[ad+"/wide"]
                run = meta["runs"][0]
                expected = [r for n in swap.PANELS for r in rows if n.removeprefix("o5_").removesuffix("_rev")
                            ==r["source_panel"]]
            stable(locks,("protocol",mode),run["protocol"],"B4/B1 protocol")
            stable(locks,"template",run["protocol"]["template_sha256"],"template")
            check(tr["models"][48]==run["protocol"]["weights"] and
                  read(d/"result.json")["cache_writes"]==0,"deployment model")
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for r,line in zip(expected,stream,strict=True):
                    t = json.loads(line,object_pairs_hook=unique_keys)
                    v = r["view_id"]
                    check(v==t["view_id"] and t["route"]=="wide","deployment order")
                    original(t["slots"],c["binding_layout"],v,r["support_view_ids"][0],locks)
                    stable(locks,("projected",mode,v),t["slots"][1]["adapted_sha256"],"B4/B1 projection drift")
            records[mode][kind] = dict(**ev,record=run)
    check(len({r["group_id"] for r in train+rows})==965 and len(ordinary)==384
          and {r["view_id"] for r in ordinary}<={r["view_id"] for r in rows},"group overlap")
    return ordinary,b4,rows,b1,dict(records=records,origin=info,initial=locks["start"],files=files,
                     plan=CONFIG,training_manifest=bt.LOCK,swaps=swap.LOCK,
                     replaced=dict(train=selections(locks,train),swap=selections(locks,rows)))


def decisions(rows,arm,field):
    """Organized by semantic ID, including reverse-order logits already realigned by swap.collect."""
    menu = swap.MENUS[field]
    targets = [swap.truth(r,field) for r in rows]
    t = np.array([menu.index(answer) for answer in targets])
    points = [[arm[r["view_id"],field,s] for s in ("forward","reverse")] for r in rows]
    raw = np.array([[answer for answer,_ in x] for x in points])
    z = np.array([[scores for _,scores in x] for x in points],float)
    out = dict(actual=raw==np.array(targets)[:,None])
    if field=="vis":
        out.update(yes=raw=="Yes",score=z[:,:,0]-z[:,:,1])
    else:
        own = z[np.arange(len(t)),:,t]
        others = z.copy()
        others[:,:,menu.index(NONE)] = -np.inf
        others[np.arange(len(t)),:,t] = -np.inf
        out["strict"] = (own>others.max(2))&(t[:,None]!=menu.index(NONE))
    return out


def pair_scores(rows,arm,pairs,field,x):
    i,j = pairs.T
    m,_ = swap.metrics(rows,pairs,field,arm)
    actual = x[field]["actual"]
    strict = x[field]["strict"]
    result = dict(both_strict_forward=strict[i,0]&strict[j,0],both_strict_reverse=strict[i,1]&strict[j,1],
                  four_strict=(strict[i]&strict[j]).all(1),four_actual=(actual[i]&actual[j]).all(1),
                  both_unique_mean=m["both_specific_unique"],gap=m["gap"],direction=m["direction"])
    for key in ("strict","actual"):
        joint = x["loc"][key]&x["type"][key]
        result["eight_"+key] = (joint[i]&joint[j]).all(1)
    return result


def summaries(observations,draws,seed):
    """Each entry carries its own product and ID, keeping reused images paired across arms."""
    for (panel,group,name),samples in observations.items():
        ids,products,x = zip(*samples)
        z = np.asarray(x,float)
        b = bootstrap(z,products,draws,seed)
        active = name not in ("direction","gap","score","vis_score","type_margin","loc_margin")
        counts = Counter(i for item in ids for i in item)
        for i,j in [(i,None) for i in range(len(ARMS))]+list(PAIRS)+[(None,None)]:
            if i is None:
                term = "split_effect_peak_minus_spread"
                values = (z[:,3]-z[:,2])-(z[:,6]-z[:,5])
                reps = None if b is None else (b[:,3]-b[:,2])-(b[:,6]-b[:,5])
            else:
                term = ARMS[i] if j is None else ARMS[i]+"_minus_"+ARMS[j]
                values = z[:,i] if j is None else z[:,i]-z[:,j]
                reps = None if b is None else (b[:,i] if j is None else b[:,i]-b[:,j])
            ci = (None,None) if reps is None else np.percentile(reps,[2.5,97.5])
            gain = loss = None
            if active and j is not None:
                gain,loss = int((values>0).sum()),int((values<0).sum())
            yield dict(panel=panel,group=group,metric=name,n=len(z),products=len(set(products)),views=len(counts),
                       max_reuse=max(counts.values()),term=term,
                       estimate=values.mean(),lo=ci[0],hi=ci[1],up=gain,down=loss)


def summarize(ordinary,b4,rows,b1,draws,seed):
    obs = defaultdict(list)
    changed = []
    x = {m:{f:decisions(rows,b1[m],f) for f in swap.FIELDS} for m in ARMS}
    for field,group,n in (("type","same_loc",95),("loc","same_type",72)):
        all_pairs,sets = swap.edges(rows,field)
        pairs = all_pairs[sets[group]]
        check(len(pairs)==n,"primary pair panel")
        data = {m:pair_scores(rows,b1[m],pairs,field,x[m]) for m in ARMS}
        for key in data[ARMS[0]]:
            for j,(i,h) in enumerate(pairs):
                obs["O5_pairs",field,key].append(((rows[i]["view_id"],rows[h]["view_id"]),rows[i]["category"],
                                                  [data[m][key][j] for m in ARMS]))
            if key not in ("four_strict","four_actual"):
                continue
            for a,b in ((3,2),(6,5)):
                for j,(i,k) in enumerate(pairs):
                    delta = int(data[ARMS[a]][key][j])-int(data[ARMS[b]][key][j])
                    if delta:
                        changed.append(dict(field=field,metric=key,contrast=ARMS[a]+"_minus_"+ARMS[b],
                                            left=rows[i]["view_id"],right=rows[k]["view_id"],delta=delta))
    for i,r in enumerate(rows):
        block = {}
        for m in ARMS:
            values = x[m]
            a = values["vis"]["yes"][i]
            d = dict(yes_forward=a[0],yes_reverse=a[1],yes_both=a.all(),yes_either=a.any(),
                     score=values["vis"]["score"][i].mean())
            if r["visibility"]=="visible":
                for key in ("actual","strict"):
                    d["joint_"+key] = (values["type"][key][i]&values["loc"][key][i]).all()
                d["singles_both"] = a.all() and d["joint_actual"]
            block[m] = d
        for key in d:
            obs["O5_images",r["visibility"],key].append(((r["view_id"],),r["category"],[block[m][key] for m in ARMS]))
    for r in ordinary:
        answers = [metrics(r,b4[m]) for m in ARMS]
        for k in ("vis_alarm","vis_score","loc_hit","type_hit","binding_hit","singles",
                  "loc_strict","type_strict","loc_margin","type_margin","joint_concrete"):
            if k in answers[0]:
                obs["B4",r["visibility"],k].append(((r["view_id"],),r["category"],[a[k] for a in answers]))
    return dict(effects=list(summaries(obs,draws,seed)),**(dict(changes=changed) if changed else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("runs","swap"):
        parser.add_argument("--"+flag,type=Path,nargs=8,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a = parser.parse_args()
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.bootstrap>0 and a.seed>=0 and not a.out.exists() and a.out.resolve().parent==ROOT/"scores","scope")
    ordinary,b4,rows,b1,meta = load(a.runs,a.swap)
    save(a.out,summarize(ordinary,b4,rows,b1,a.bootstrap,a.seed),dict(**meta,command=sys.argv,seed=a.seed,
         draws=a.bootstrap,script=digest(Path(__file__)),arms=list(ARMS),panel=dict(groups=581,b4=384,shot=1,k=64)))


if __name__=="__main__":
    main()
