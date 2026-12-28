"""Independent A2 review from four completed score receipts, their ancestors and four panels."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random

import numpy as np

from .text_audit import Model, parse

REG = Path(__file__).resolve().parents[1]/"results"
IDS = ("20261228T001628Z-gpu41-c3426ee8a27349218e3450d232b74a54",
       "20261228T001640Z-gpu41-f4d652156c1b40aeb652f74c4d729833",
       "20261228T001652Z-gpu41-a695f8793dc846bbbe4b1a70209b6128",
       "20261228T001658Z-gpu41-b40ab4dc68154c4497dd9022f5d26f16")
DEV = ("dev1","dev2")
TAGS = ("original","random")
STEPS = (96,192,288,384)
FIELDS = ("vis","type","loc","binding")
TRAIN = ("global","div","pool")
ROUTES = ("wide","global","div","pool","full")
LOCKS = dict(dev1="688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
             dev2="b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
             a2_original_3072="7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a",
             a2_random_3072="5daf69c4983dc66df43c96bd9921282cffb026362a62e15cb981fec2d57f6387")
NONE = "no-visible-defect"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def receipt(path, action):
    reg = read(REG/"runs"/(path.name+".json"))
    assert reg["status"] == "passed" and reg["action"] == action
    assert reg["artifact_uri"] == str(path) and reg["evidence"][0]["sha256"] == sha(path/"evidence.json")
    evidence = read(path/"evidence.json")
    for name in ("config.json","exit.json","result.json","request.json"):
        assert evidence[name]["sha256"] == sha(path/name)
    c = read(path/"config.json")
    assert sha(path/"config.json") == reg["config_hash"] == read(path/"request.json")["config_sha256"]
    assert sha(Path(c["source_dir"])/"sha256.json") == c["source_hash"] == reg["working_tree_hash"]
    assert c["label"] == reg["label"] and c["parents"] == reg["parent_run_ids"]
    assert read(path/"exit.json")["rc"] == 0 and read(path/"result.json")["complete"]
    return c,evidence


def tiny(r):
    return 0 < r["mask_pixels"]*400 < 1024**2


def truth(r, f):
    if f == "vis":
        return "Yes" if r["visibility"]=="visible" else "No"
    if f in ("joint","binding"):
        return r["code"]+"@"+r["loc"] if r["visibility"]=="visible" else NONE
    return r["loc" if f=="loc" else "code"]


def order(rows, permuted):
    rng = Random(42)
    for i in range(0,len(rows),4):
        block = rows[i:i+4]
        block = rng.sample(block,4)
        assert block == permuted[i:i+4], i
    indices = {r["group_id"]:j for j,r in enumerate(rows)}
    return [indices[r["group_id"]] for r in permuted]


def panels(root):
    data = {}
    for key, h in LOCKS.items():
        path = root/"manifests"/(key+".jsonl")
        assert sha(path)==h
        data[key] = list(map(json.loads,path.read_bytes().splitlines()))
    idx = order(data["a2_original_3072"],data["a2_random_3072"])
    seen, stems, refs, ids = set(),defaultdict(set),defaultdict(set),set()
    for name in ("a2_original_3072",*DEV):
        role = "train" if name not in DEV else "design"
        for r in data[name]:
            assert r["role"]==role and r["support_role"]==("bank" if role=="design" else role)
            assert r["group_id"]==r["object_id"] and r["group_id"] not in seen
            seen.add(r["group_id"])
            refs[role].update(r["support_group_ids"])
            for f in FIELDS:
                q = r["questions"][f]
                assert q["question_id"] not in ids
                ids.add(q["question_id"])
                stems[role,f].add(parse(q["prompt"],f)[0])
                assert q["letters"][q["target"]]==q["answer"]
                assert q["option_ids"][q["answer"]]==truth(r,f)==q["semantic_answer"]
    assert len(seen)==3456 and refs["train"].isdisjoint(refs["design"])
    assert seen.isdisjoint(refs["train"]|refs["design"])
    assert len(stems)==8 and all(len(v)==1 for v in stems.values())
    assert all(stems["train",f]!=stems["design",f] for f in FIELDS)
    return data,idx


def train_review(path, rows, tag):
    c,e = receipt(path,"train")
    key = f"a2_{tag}_3072"
    assert c["manifests"] == {str(path.parent.parent/"manifests"/(key+".jsonl")):LOCKS[key]}
    assert c["routes"]==list(TRAIN) and c["fields"]==list(FIELDS[:3])
    assert (c["k"],c["slots"],c["ref_k"],c["lr"],c["objects_per_step"])==(64,[0],[16],.0001,8)
    assert not any(c.get(f) for f in ("init","auxiliary","feature","resume","budgets"))
    for file in ("stream.json","inputs.jsonl.gz","updates.jsonl","stdout.log"):
        assert sha(path/file)==e[file]["sha256"]
    stream = read(path/"stream.json")
    ce = []
    with gzip.open(path/"inputs.jsonl.gz","rt") as f:
        for i,(r,s,x) in enumerate(zip(rows,stream,map(json.loads,f),strict=True)):
            assert s==dict(i=i,epoch=0,view_id=r["view_id"],k=64,route=TRAIN[i%3],
                           supports=r["support_view_ids"][:1],qids=[r["questions"][k]["question_id"] for k in FIELDS[:3]])
            assert s.items() <= x.items() and x["step"]==i//8 and x["lengths"]==[136,177,157]
            assert [len(t["idx"]) for t in x["slots"]]==[16,64]
            ce.append(x["ce"])
    mean=np.array(ce).reshape(384,8,3).mean((1,2))
    for i,(v,y) in enumerate(zip(mean,map(json.loads,(path/"updates.jsonl").read_bytes().splitlines()),strict=True)):
        assert (y["step"],y["lr"])==(i+1,.0001) and abs(v-y["ce"])<1e-6
    saves = [json.loads(x) for x in (path/"stdout.log").read_text().splitlines() if x.startswith('{"saved":')]
    return dict(source=c["source_hash"],initial=saves[0]["model"],checkpoint={s["saved"]:s["model"] for s in saves},
                ce=[float(v.mean()) for v in np.split(mean,4)])


def menus(rows, tests):
    stats = dict(states=Counter(r["visibility"] for r in rows),tiny=sum(map(tiny,rows)),
                 strata_1048=sum(0<r["mask_pixels"]<=1048 for r in rows),fields={})
    for f in FIELDS[:3]:
        def example(r):
            q = r["questions"][f]
            return parse(q["prompt"],f)[1], q["options"][q["answer"]]
        obs = [example(r) for r in rows]
        model = Model(f,obs,forced=f!="vis")
        active = [r for r in rows if f=="vis" or r["visibility"]=="visible"]
        counts = {name: Counter(x["questions"][f]["answer"] for x in subset)
                  for name,subset in (("all",rows),("eligible",active))}
        counts["positive"] = Counter(r["questions"][f]["answer"] for r in rows if r["visibility"]=="visible")
        counts["by_route"] = {route:Counter(x["questions"][f]["answer"] for x in rows[j::3])
                              for j,route in enumerate(TRAIN)}
        counts["by_semantic"] = Counter(truth(r,f) for r in active)
        for name in DEV:
            hits=Counter()
            for r in tests[name]:
                if f!="vis" and r["visibility"]!="visible":
                    continue
                menu,y = example(r)
                for method,g in model.predict(menu).items():
                    hits[method] += g==y
            counts[name]=hits
        stats["fields"][f]=counts
    return stats


def answers(r, recs, run, route, slot):
    raw,specific={},{}
    for f,p in zip(FIELDS,recs,strict=True):
        q=r["questions"][f]
        assert all(r[k]==p[k] for k in ("group_id","view_id","object_id"))
        assert p["run_id"]==run and p["route"]==route and p["field"]==f and p["layout_id"]==slot
        assert p["support_view_ids"]==r["support_view_ids"][:1] and p["question_id"]==q["question_id"]
        assert p["prompt_sha256"]==sha256(q["prompt"].encode()).hexdigest()
        assert p["option_order"]==list(q["option_ids"].values())
        assert p["target"]==q["target"] and (p["kq"],p["kr"],p["kextra"])==(256 if route=="full" else 64,[16],0)
        scores=dict(zip(p["option_order"],p["logits"],strict=True))
        raw[f]=q["option_ids"][p["pred"]]
        assert scores[raw[f]]==max(scores.values())
        if f=="vis":
            margin=scores["Yes"]-scores["No"]
        else:
            del scores[NONE]
            specific[f]=max(scores,key=scores.get)
    for d in (raw,specific):
        d["joint"]=d["type"]+"@"+d["loc"]
    return raw,specific,margin


def curve(rows, answers):
    subsets=dict(all=list(range(len(rows))),tiny=[i for i,r in enumerate(rows) if tiny(r)])
    for v in ("normal","visible","invisible"):
        subsets[v]=[i for i,r in enumerate(rows) if r["visibility"]==v]
    report={"invalid_questions":0}
    for name,ii in subsets.items():
        report["n_"+name]=len(ii)
        for f in (*FIELDS,"singles","all_fields","type_loc"):
            columns={"singles":FIELDS[:3],"all_fields":FIELDS,"type_loc":FIELDS[1:3]}.get(f,(f,))
            key=name+"_"+f+"_accuracy"
            report[key]=sum(all(answers[i][0][k]==truth(rows[i],k) for k in columns) for i in ii)
            report[key+"_n"]=len(ii)
            if name=="visible" and f in ("type","loc","type_loc"):
                key=name+"_"+f+"_concrete"
                report[key]=sum(all(answers[i][1][k]==truth(rows[i],k) for k in columns) for i in ii)
                report[key+"_n"]=len(ii)
        if name in ("normal","invisible"):
            report[name+"_vis_alarm"]=sum(answers[i][0]["vis"]=="Yes" for i in ii)
            report[name+"_vis_alarm_n"]=len(ii)
    scores=np.array([x[2] for x in answers])
    for key in ("normal","invisible","both"):
        neg=subsets[key] if key!="both" else subsets["normal"]+subsets["invisible"]
        margin=scores[subsets["visible"],None]-scores[neg]
        report["auc_vs_"+key]=float(((margin>0)+0.5*(margin==0)).mean())
    return report


def lookup(train, test, field):
    items=defaultdict(Counter)
    for r in train:
        if field=="vis" or r["visibility"]=="visible":
            items[r["category"],r["camera"]][truth(r,field)]+=1
            items[None][truth(r,field)]+=1
    guesses,seen,tied=[],[],[]
    for r in test:
        local=items[r["category"],r["camera"]]
        c=local or items[None]
        guesses.append(sorted(c,key=lambda k:(-c[k],k))[0])
        seen.append(truth(r,field) in local)
        tied.append(not local or list(c.values()).count(max(c.values()))>1)
    return tuple(map(np.array,(guesses,seen,tied)))


def priors(folder, rows, train, preds):
    prior=table(folder/"prior.csv")
    arm=table(folder/"arm.csv")
    checks={}
    for field in (*FIELDS,"joint"):
        idx=[i for i,r in enumerate(rows) if field=="vis" or r["visibility"]=="visible"]
        test=[rows[i] for i in idx]
        y=np.array([truth(r,field) for r in test])
        history={n:lookup(train[:n],test,field) for n in range(768,3073,768)}
        a,b=history[768],history[3072]
        ids=np.array([r["group_id"] for r in test])
        masks=dict(all=np.ones(len(idx),bool),tiny=np.array(list(map(tiny,test))),
                   seen_warm=a[1],seen_added=~a[1]&b[1],seen_never=~b[1])
        for i in (0,1):
            for j in (0,1):
                masks[f"prior_{i}{j}"]=((a[0]==y)==i)&((b[0]==y)==j)
        if field=="vis":
            masks.update({v:np.array([r["visibility"]==v for r in test]) for v in ("visible","normal","invisible")})
        if field in ("type","loc"):
            early,late=[lookup(train[:n],test,"joint")[1] for n in (768,3072)]
            masks.update(joint_warm=early,joint_added=~early&late,joint_never=~late)
        checks[field]=dict(prior_00=int(masks["prior_00"].sum()),
                           unique_00=int((masks["prior_00"]&~a[2]&~b[2]).sum()))
        def estimate(r):
            return np.array([preds[r["name"],r["route"]][i][int(r["mode"]=="specific")][field] for i in idx])
        # Keep paired strata fixed; a single positive does not establish a reliable mode.
        if field in ("type","loc","joint"):
            sizes=Counter((r["category"],r["camera"]) for r in train[:768] if r["visibility"]=="visible")
            strict=masks["prior_00"] & ~a[2] & ~b[2] & np.array([sizes[x["category"],x["camera"]]>=2 for x in test])
            checks[field]["strict_n"]=int(strict.sum())
            for tag in TAGS:
                concrete=[estimate(dict(name=f"{tag}@{n}",route="wide",mode="specific"))==y for n in (96,384)]
                raw=[estimate(dict(name=f"{tag}@{n}",route="wide",mode="first"))==y for n in (96,384)]
                gain=raw[1]&~raw[0]
                checks[field][tag]=dict(strict=[int(x[strict].sum()) for x in concrete],
                    raw_rescue=int(gain.sum()), already_concrete=int((gain&concrete[0]).sum()),
                    tiny=[int(x[masks["tiny"]].sum()) for x in concrete],
                    joint_never=[int(x[masks.get("joint_never",masks["seen_never"])].sum()) for x in concrete])
        for r in prior:
            if r["field"]!=field:
                continue
            n=dict(warm=768,final=3072,actual=int(r["name"].split("@")[1])*8)[r["prior"]]
            guess,seen,_=history[n]
            actual=estimate(r)
            ok,ref=actual==y,guess==y
            counts=dict(train_n=n,n=len(y),seen=seen.sum(),correct=ok.sum(),reference_correct=ref.sum(),
                        rescued=(ok & ~ref).sum(),lost=(ref & ~ok).sum(),retained=(ref & ok).sum(),
                        agree=(actual==guess).sum(),echo_wrong=((actual==guess)&~ok).sum())
            assert all(int(r[k])==v for k,v in counts.items()),(r,counts)
        for r in arm:
            if r["field"]!=field:
                continue
            sel=masks[r["subset"]]
            assert sha256(json.dumps(sorted(ids[sel].tolist())).encode()).hexdigest()==r["gid_sha256"]
            assert int(r["n"])==sel.sum() and int(r["correct"])==(estimate(r)[sel]==y[sel]).sum()
    return dict(diagnostic=checks,prior=len(prior),arm=len(arm))


def order_sensitivity(train,rows,f):
    def example(r):
        _,opts=parse(r["questions"][f]["prompt"],f)
        return opts,r["questions"][f]["options"][r["questions"][f]["answer"]]
    models=[Model(f,[example(r) for r in train[:n] if r["visibility"]=="visible"],forced=True)
            for n in (768,3072)]
    samples=[example(r) for r in rows if r["visibility"]=="visible"]
    rng=Random(42)
    shift={"type":4,"loc":2}[f]
    def votes(menus):
        return [sum(m.predict(o)["nb"]==y for o,y in menus) for m in models]
    obs=votes(samples)
    rotated=votes([(o[shift:]+o[:shift],y) for o,y in samples])
    runs=np.array([votes([(tuple(rng.sample(o,len(o))),y) for o,y in samples]) for _ in range(199)])
    diffs=runs[:,1]-runs[:,0]
    return dict(actual=obs,rotated=rotated,mean=runs.mean(0).tolist(),
                delta_range=np.percentile(diffs,[2.5,97.5]).tolist(),at_least=int((diffs>=obs[1]-obs[0]).sum()))


def audit(root,out):
    data,idx=panels(root)
    original=data["a2_original_3072"]
    schedules={}
    for n in range(768,3073,768):
        schedules[n]=dict(changed=sum(i%3!=j%3 for i,j in enumerate(idx[:n])),
                          moved=sum(i!=j for i,j in enumerate(idx[:n])),
                          cumulative=menus(original[:n],data),segment=menus(original[n-768:n],data),
                          random=menus(data["a2_random_3072"][:n],data))
    parents=None
    for j,key in enumerate(IDS):
        path=root/"runs"/key
        c,e=receipt(path,"score")
        assert c["label"]==f"S{j%2+1}-A2"+("curve" if j<2 else "priors")
        parents=parents or c["parents"]
        assert c["parents"]==parents and len(parents)==8
        for name,h in read(path/"score/summary.json")["outputs"].items():
            assert sha(path/"score"/name)==h==e["score/"+name]["sha256"]
    reports=table(REG/"exposure_curve.csv")
    refs={(x["panel"],x["adapter"],x["route"]):x for x in reports if x["run"] in IDS[:2]}
    assert len(refs)==80
    training,configs={},{}
    loaded=defaultdict(dict)
    layouts=set()
    for run in parents:
        path=root/"runs"/run
        c,e=receipt(path,"eval")
        _,_,tag,n=c["label"].split("-")
        assert tag in TAGS and int(n) in STEPS and c["adapter"]==f"a2_{tag}_{n}"
        assert c["panels"]==list(DEV) and c["routes"]==list(ROUTES) and c["micro_eval"]==4
        assert c["manifests"]=={str(root/"manifests"/(k+".jsonl")):LOCKS[k] for k in DEV}
        ckpt=Path(c["init"])
        assert ckpt.name==f"step-{int(n):05d}.pt" and sha(ckpt)==c["init_sha256"]
        if tag not in training:
            configs[tag]=ckpt.parent.name
            training[tag]=train_review(ckpt.parent,data[f"a2_{tag}_3072"],tag)
        assert ckpt.parent.name==configs[tag] and read(path/"result.json")["weights"]==training[tag]["checkpoint"][ckpt.name]
        with gzip.open(path/"layouts.jsonl.gz","rb") as f:
            layouts.add(sha256(f.read()).hexdigest())
        for offset,dev in enumerate(DEV):
            file=path/f"panel-{dev}.jsonl"
            assert sha(file)==e[file.name]["sha256"]
            predictions=list(map(json.loads,file.read_bytes().splitlines()))
            assert len(predictions)==3840 and all(p["adapter"]==c["adapter"] for p in predictions)
            for j,route in enumerate(ROUTES):
                arm=[]
                for i,r in enumerate(data[dev]):
                    start=(i*5+j)*4
                    arm.append(answers(r,predictions[start:start+4],run,route,offset*960+start//4))
                result=curve(data[dev],arm)
                ref=refs[dev,c["adapter"],route]
                for k in list(ref)[11:]:
                    assert abs(float(ref[k])-result[k])<1e-7,(ref["adapter"],route,k,ref[k],result[k])
                loaded[dev][f"{tag}@{n}",route]=arm
        print(c["label"],"verified",flush=True)
    assert training["original"]["initial"]==training["random"]["initial"]
    assert training["original"]["source"]==training["random"]["source"]
    prior={d:priors(root/"runs"/key/"score",data[d],original,loaded[d]) for d,key in zip(DEV,IDS[2:])}
    assert len(layouts)==1
    sensitivity={d:{f:order_sensitivity(original,data[d],f) for f in ("loc","type")} for d in DEV}
    result=dict(scores=IDS,eval_runs=parents,training=training,train_runs=configs,curve=len(refs),priors=prior,
                menu_sensitivity=sensitivity,
                layouts=sorted(layouts),inputs=LOCKS,schedules=schedules,source=sha(Path(__file__)))
    with out.open("x") as f:
        print(json.dumps(result,indent=2,sort_keys=True),file=f)
    print(prior,len(layouts),sha(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("requires CPU only, assertions enabled")
    audit(Path(os.environ["LT_ROOT"]),args.out)
