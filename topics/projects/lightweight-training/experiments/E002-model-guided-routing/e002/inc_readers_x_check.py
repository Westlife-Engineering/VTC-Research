"""D6.4 CPU acceptance, with frozen R10 endpoints and per-question locators.

Run after inc_score and inc_kv_check on X/kv01. Only prefill scores and
first tokens are replay identities for the thin endpoint. Actual choice
accuracy uses strict generation, including R10's thin decoding for 000.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import torch

from . import inc_readers_x as worker, inc_score as score
from .cohort import read_lines
from .config import VISION_END, VISION_START, digest
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_prefix_check import positions as binary_positions
from .inc_readers_check import recheck
from .inc_readers_x import ARMS, ENDS, MAIN, MANIFEST, VARIANT
from .main_table import candidates
from .runlog import tensor_digest, write_json

QUEUE = "130d2b9252e36da703cafec3dbcea4593e156fcd1314659c449166ec0c760031"
load = score.load


def label(arm, support):
    return arm + {"R1":"", "R2":".r2"}[support]


def cohort(root):
    d = root/"dataset/data"
    assert digest(d/"MANIFEST.sha256") == MANIFEST
    for line in (d/"MANIFEST.sha256").read_text().splitlines():
        sha, name = line.split("  ",1)
        assert digest(d/name) == sha
    pairs = {p["pair_id"]:p for p in read_lines(d/"pairs.jsonl")}
    items = {x["view_id"]:x for x in read_lines(d/"items.jsonl")}
    questions = {q["question_id"]:q for q in read_lines(d/"questions.jsonl")}
    assert len(pairs) == 360 and len(items) == 720 and len(questions) == 2128
    for batch in ("expand_1","expand_2"):
        ids = load(root/f"config/{batch}.json")
        assert len(ids) == 180 and set(ids) == {pid for pid,p in pairs.items() if p["batch"] == batch}
    gaps = {x["view_id"] for x in read_lines(d/"gaps.jsonl") if x["kind"]=="location" and x["role"]=="visible"}
    assert len(gaps) == 32 and gaps <= {p["visible"]["view_id"] for p in pairs.values()}
    for pid,p in pairs.items():
        assert p["support"]["R1"] != p["support"]["R2"]
        for role in ("normal","visible"):
            view = p[role]["view_id"]
            for kind in ("binary","type","location"):
                if view in gaps and kind == "location":
                    continue
                q = questions[view+"::"+kind]
                assert (q["role"],q["pair_id"],q["view_id"],q["kind"]) == (role,pid,view,kind)
    return pairs, items, questions


def feature(root, item, sup, support_view):
    path = worker.cache_path(root/"cache",item["view_id"],sup)
    assert path.resolve() == path
    x = torch.load(path,map_location="cpu",weights_only=True)
    assert x["view_id"] == item["view_id"] and x["image"] == item["image_sha256"] and x["manifest"] == MANIFEST
    assert x["support"] == sup and x["support_view_id"] == support_view and tuple(x["taps"]) == worker.native.TAPS
    assert x["z"].dtype == torch.bfloat16 and x["z"].shape == (576,3584)
    dev = x["dev"][x["taps"].index(24)]
    assert torch.isfinite(dev).all() and dev.numel() == 576
    cells = torch.argsort(dev,descending=True,stable=True)[:24].sort().values
    ref = torch.arange(576)
    return dict(source=str(path),source_hash=digest(path),support=sup,support_view_id=support_view,
                ref_anchors=ref.tolist(),query_cells=cells.tolist(),query_mode="late24",ref_mode="full",
                row_hashes=[x["ref_z"],tensor_digest(ref),tensor_digest(x["z"][cells]),tensor_digest(cells)])


def positions(cells, length):
    # Original text after the second visual grid starts at coordinate 65.
    assert length > 618
    prefix = binary_positions(torch.arange(576),torch.tensor(cells))[:,:,:617]
    tail = torch.arange(65,65+length-617).repeat(3,1,1)
    return torch.cat([prefix,tail],2)


def validate(row, q, sup):
    assert row["status"] == "passed" and row["support"] == sup and row["variant"] == VARIANT[sup]
    assert row["question_id"] == row["asked_id"] == q["question_id"]
    assert row["key"] == [row["arm"],VARIANT[sup],q["question_id"]]
    validate_answer(row,q)
    a, raw = row["answer"],row["input"]
    assert a["first_in_candidates"] == (a["first_token"] in candidates(q))
    assert a["decode_first"] == (raw["length"]-552 if a["steps"]>1 else None)
    return score.join(row,q)


def endpoints(root, folder, checked, pairs, items, questions, files):
    queue = root/"config/kv01.queue.json"
    assert digest(queue) == QUEUE
    audit, proof = load(folder/"audit.json"), load(checked/"audit.json")
    assert audit["manifest"] == MANIFEST and audit["n"] == 360
    assert proof["scorer"] == digest(folder/"audit.json") and proof["max_square_relative"] < .01
    assert audit["sha"]["cases.csv"] == digest(folder/"cases.csv")
    old = {value:key for key,value in ENDS.items()}
    by, identities, signatures = defaultdict(dict), {}, {}
    for job in load(queue)["jobs"]:
        shard = root/"work/kv01"/job["name"]
        assert job["run"] == str(shard) and job["cmd"][2] == str(root/"dataset")
        sup = job["cmd"][job["cmd"].index("--support")+1]
        path = shard/"answers/native.jsonl"
        file = audit["shards"][str(path)]
        assert digest(path) == proof["sources"][str(path)] == file["sha256"]
        files[str(path)] = file
        assert digest(shard/"pairs.json") == job["pairs_sha256"]
        ids, meta = load(shard/"pairs.json"), shard/"provenance/native.json"
        assert load(meta)["routes"] == digest(worker.kv.__file__) and load(meta)["manifest"] == MANIFEST
        fp = digest(meta)
        with path.open() as stream:
            for i,row in enumerate(map(json.loads,stream),1):
                if row["arm"] not in old:
                    continue
                assert row["fingerprint"] == fp and row["test"] == "inc-kv" and row["pair_id"] in ids
                arm, qid = old[row["arm"]],row["question_id"]
                worker.kv.check(row)
                validate(row,questions[qid],sup)
                s, raw = row["selection"],row["input"]
                view, ref = row["view_id"],pairs[row["pair_id"]]["support"][sup]
                if (sup,view) not in identities:
                    identities[sup,view] = feature(root,items[view],sup,ref)
                assert all(s[k] == v for k,v in identities[sup,view].items())
                assert raw["length"] == 600+raw["text_tokens"] and raw["query_index"] == [593+j for j in s["query_cells"]]
                pos = positions(s["query_cells"],raw["length"])
                assert s["pos_sha256"] == tensor_digest(pos) and s["kv"]["prefix_sha256"][1] == tensor_digest(pos[:,:,:591])
                sig = (s["kv"]["full_hash"],s["kv"]["prefix_sha256"],s["row_hashes"][0])
                assert signatures.setdefault((sup,ref),sig) == sig
                assert arm not in by[sup,qid]
                by[sup,qid][arm] = dict(row,file=str(path),line=i)
            assert i == file["rows"]
    assert len(identities)==1440 and len(signatures)==180 and set(by)=={(s,q) for s in VARIANT for q in questions}
    for g in by.values():
        x,y = g["000"],g["111"]
        assert x["input"] == y["input"] and all(x["selection"][k]==v for k,v in y["selection"].items() if k!="kv")
    return by


def check_trace(arm, trace, steps, length):
    n = length-591
    assert arm in ARMS and n>26 and trace["widths"]==[591]*28 and trace["suffix"]==n
    assert trace["steps"] == steps and trace["last_widths"] == [length+steps-1]*28
    anchors = torch.arange(576).reshape(24,24)[::3,::3].flatten()
    thin = torch.cat([torch.arange(15),anchors+15,torch.arange(591,length)])
    assert trace["thin_columns"] == tensor_digest(thin)
    for key in ("A_sha256","Q_sha256"):
        assert len(bytes.fromhex(trace[key])) == 32
    counts = torch.tensor(trace["changed_vs_thin_full"])
    assert counts.shape==(28,2,3) and counts.dtype==torch.int64
    for i,size in enumerate((2,24,n-26)):
        selected = int(arm[i])
        assert not counts[:,selected,i].any()
        diff = counts[:,1-selected,i]
        assert (diff>=0).all() and (diff<=size).all() and diff.any()
    return counts.sum((0,1)).tolist()


def check_reader(row, ref, history):
    s,h = row["selection"],row["readers"]
    assert row["input"] == ref["input"] and all(s[k]==v for k,v in ref["selection"].items() if k!="kv")
    assert all(h[k]==ref["selection"]["kv"][k] for k in ("full_hash","prefix_sha256"))
    raw, layout = row["input"],s["layout"]
    length, arm = raw["length"],row["arm"]
    assert layout["A"]==[591,593] and layout["Q"]==[593,617] and layout["T"]==[617,length]
    assert layout["prediction"]==length-1 and layout["markers"]==[VISION_END,VISION_START,VISION_END]
    text = layout["stem"]+layout["options"]
    assert text == sorted(set(text)) and 617<text[0]<=text[-1]<length-1
    assert len(layout["stem"]) == raw["stem_tokens"] and len(layout["options"]) == raw["option_tokens"]
    # Causally earlier A outputs cannot depend on Q or T, Q cannot depend
    # on T. Match lengths so comparisons share the same BF16 kernel shapes.
    shared = row["support"],s["support_view_id"],length
    for key,val in [(("A",shared,arm[0]),h["A_sha256"]), (("Q",shared,row["view_id"],arm[:2]),h["Q_sha256"])]:
        assert history.setdefault(key,val)==val, ("causal leak",key)
    return check_trace(arm,h,row["answer"]["steps"],length)


def verify_new(root, stage, pairs, questions, data, files):
    queue, snap = root/f"config/{stage}.queue.json", root/f"provenance/{stage}/source.json"
    cfg = load(queue)
    assert cfg["run"]==str(root) and cfg["stage"]==stage and digest(snap)==cfg["source_hash"]
    archive = load(snap)["files"]
    assert archive["e002/inc_readers_x_check.py"] == digest(__file__)
    history, replay, changes, seen = {}, [], [], set()
    by_pair = defaultdict(list)
    for q in questions.values():
        by_pair[q["pair_id"]].append(q)
    for job in cfg["jobs"]:
        if job["cmd"][0] != "e002.inc_readers_x":
            continue
        sup = job["cmd"][job["cmd"].index("--support")+1]
        shard = root/"work"/stage/job["name"]
        split, src, cache = shard/"pairs.json",root/"dataset",root/"cache"
        ids = load(split)
        assert len(ids)==len(set(ids))==job["n"] and set(ids)<=pairs.keys()
        assert not seen.intersection((sup,pid) for pid in ids)
        seen.update((sup,pid) for pid in ids)
        assert job["run"]==str(shard.resolve()) and digest(split)==job["pairs_sha256"]
        cmd = ["e002.inc_readers_x","--source",str(src),"--pairs",str(split)]
        tail = job["cmd"][len(cmd):]
        assert len(tail)==4 and dict(zip(tail[::2],tail[1::2]))=={"--cache":str(cache),"--support":sup}
        latest = load(shard/"logs/latest.json")
        assert job["cmd"] == latest["argv"][-len(job["cmd"]):] == cmd+tail and job["data_sha256"]==MANIFEST
        assert latest["passed"] and latest["code"]==0 and latest["stage"]==stage and latest["name"]==shard.name
        log = Path(latest["log"])
        assert log.is_file() and log.resolve().parent == shard/"logs"
        meta, path = shard/"provenance/readers_x.json",shard/"answers/readers_x.jsonl"
        fp = digest(meta)
        assert load(meta)==worker.metadata(src,split,cache,sup)
        assert all(archive[k]==v for k,v in load(meta)["files"].items())
        timing = shard/"logs/timing.jsonl"
        end = read_lines(timing)[-1]
        sha = digest(path)
        assert end["status"]=="passed" and end["event"]=="end" and end["fingerprint"]==fp
        expected = worker.expected(ids,by_pair,sup)
        assert end["notes"]==dict(expected=len(expected),answers_sha=sha)
        rows = read_lines(path)
        assert [tuple(x["key"]) for x in rows]==expected
        assert end["counts"]["previous"]+end["counts"].get("generations",0)==len(rows)
        files[str(path)] = dict(sha256=sha, rows=len(rows), meta=fp, timing=digest(timing),
                                latest=digest(shard/"logs/latest.json"),log=digest(log))
        for line,row in enumerate(rows,1):
            arm,qid = row["arm"],row["question_id"]
            assert row["fingerprint"]==fp and row["test"]=="inc-readers-x"
            validate(row,questions[qid],sup)
            g = data[sup,qid]
            a,q,t = check_reader(row,g["111"],history)
            changes.append(dict(arm=label(arm,sup),question_id=qid,delta_A=a,delta_Q=q,delta_T=t))
            if arm in ENDS:
                check = recheck(row,g[arm])
                replay.append(dict(check,support=sup,kind=row["kind"],file=str(path),line=line,
                                   endpoint_file=g[arm]["file"],endpoint_line=g[arm]["line"]))
            else:
                assert arm not in g
                g[arm] = dict(row,file=str(path),line=line)
    assert seen == {(s,pid) for s in VARIANT for pid in pairs}
    assert replay and len(changes)==len(data)*len(MAIN)+len(replay) and all(set(g)==set(ARMS) for g in data.values())
    return replay, changes, dict(queue=digest(queue),snapshot=digest(snap))


def annotate_case(case):
    """Record paired outcomes only when both corresponding questions exist."""
    for kind in ("type","location","joint"):
        if "V_"+kind in case:
            case["both_"+kind] = case["N_"+kind]*case["V_"+kind]
    for role in ("N","V"):
        if role+"_joint" in case:
            case[role+"_all"] = case[role+"_binary"]*case[role+"_joint"]
    if "V_all" in case:
        case["both_all"] = case["V_all"]*case["N_all"]


def tables(data, questions, pairs, items):
    reports, case_rows, products, flips, index = [], {}, [], [], []
    for sup in VARIANT:
        for bits in ARMS:
            name = label(bits,sup)
            rows = {qid:data[sup,qid][bits] for qid in questions}
            preds = {qid:score.join(x,questions[qid]) for qid,x in rows.items()}
            geo = {x["view_id"]:x["selection"]["query_cells"] for x in rows.values()}
            main, cases, product = score.metrics(name,preds,pairs,items,geo)
            assert main["n"]==main["N_binary_n"]==main["V_binary_n"]==len(cases)==360
            assert main["N_type_n"]==main["V_type_n"]==main["N_location_n"]==360 and main["V_location_n"]==328
            main.update(support=sup,decode="thin" if bits=="000" else "dense",
                        source=ENDS.get(bits,"readers_x"),budget="576+24")
            for qid,z in preds.items():
                row = rows[qid]
                raw = row["answer"]
                case = cases[z["pair"]]
                role = "N" if z["role"]=="normal" else "V"
                if z["kind"]=="binary":
                    case.update({role+"_"+key:value for key,value in dict(question_id=qid,text=raw["text"],
                        first=z["first"],library=z["library"],strict=z["strict"],period=z["period"],
                        invalid=int(z["invalid"]),steps=z["steps"]).items()})
                index.append(dict(arm=name,support=sup,batch=pairs[z["pair"]]["batch"],pair_id=z["pair"],
                    question_id=qid,product=z["product"],role=role,kind=z["kind"],truth=z["letter"],
                    prediction=z["pred"],correct=int(z["correct"]),invalid=int(z["invalid"]),
                    first=z["first"],library=z["library"],tie=int(z["tie"]),text=raw["text"],
                    strict=z.get("strict",z["pred"]),period=z.get("period"),margin=row["margin"],
                    suffix=row["input"]["length"]-591,support_view_id=row["selection"]["support_view_id"],
                    file=row["file"],line=row["line"],raw_arm=row["arm"]))
            for pid,case in cases.items():
                case.update(batch=pairs[pid]["batch"],support=sup)
                annotate_case(case)
            for key in ("both_type","both_location","both_joint","N_all","V_all","both_all"):
                values = [case[key] for case in cases.values() if key in case]
                main[key],main[key+"_n"] = sum(values),len(values)
            reports.append(main)
            products.extend(product)
            case_rows[name] = cases
    for sup in VARIANT:
        for base in ENDS:
            ref = label(base,sup)
            for bits in ARMS:
                arm = label(bits,sup)
                if arm!=ref:
                    flips.extend(dict(arm=arm,reference=ref,**x) for x in score.compare(case_rows[ref],case_rows[arm]))
    for arm in ARMS:
        alt = label(arm,"R2")
        flips.extend(dict(arm=alt,reference=arm,**x) for x in score.compare(case_rows[arm],case_rows[alt]))
    return dict(main=reports,cases=[x for g in case_rows.values() for x in g.values()],product=products,
                flips=flips,questions=index)


def compare_endpoints(cases, folder):
    with (folder/"cases.csv").open(newline="") as stream:
        prior = {(r["arm"],r["pair_id"]):r for r in csv.DictReader(stream)}
    for x in cases:
        bits = x["arm"].removesuffix(".r2")
        if bits not in ENDS:
            continue
        y = prior[label(ENDS[bits],x["support"]),x["pair_id"]]
        assert all(x[k]==float(y[k]) for k in ("v","n","D","C","hit10","fp10","hit5","fp5"))
        for side in ("N","V"):
            for kind in ("binary","type","location"):
                key = side+"_"+kind
                assert (key in x)==bool(y[key])
                if key in x:
                    assert x[key]==int(y[key]) and (x[key+"_pred"] or "")==y[key+"_pred"]


def run(root, stage, out, kv=None, kv_check=None):
    root, out = root.resolve(), out.resolve()
    assert not out.exists() and out.is_relative_to(root/"summary") and Path(stage).name==stage
    folder = (kv or root/"summary/kv").resolve()
    checked = (kv_check or root/"summary/kv-check").resolve()
    assert all(p.is_relative_to(root/"summary") for p in (folder,checked))
    pairs,items,questions = cohort(root)
    files = {}
    data = endpoints(root,folder,checked,pairs,items,questions,files)
    replay,changes,sources = verify_new(root,stage,pairs,questions,data,files)
    result = tables(data,questions,pairs,items)
    compare_endpoints(result["cases"],folder)
    assert len(result["questions"])==21280 and len(result["cases"])==3600
    out.mkdir(parents=True)
    for name,rows in dict(result,replay=replay,changes=changes).items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(worker=digest(worker.__file__),scorer=digest(score.__file__),
        checker=digest(__file__),shards=files,stage=stage,manifest=MANIFEST,**sources,
        r10_audit=digest(folder/"audit.json"),r10_check=digest(checked/"audit.json"),r10_queue=QUEUE,
        arms=[x["arm"] for x in result["main"]],n=360,generated=len(changes),replays=len(replay),
        borrowed=8512,questions=21280,kind_counts=dict(Counter(q["kind"] for q in questions.values())),
        note="AQT. All new arms decode dense. 000 uses the original thin decode for scored generations. "
             "Replays match first tokens and candidate scores. Inspect replay.csv for other differences. "
             "Each support has 328 visible location questions. questions.csv uses 1-based JSONL lines.",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    for x in result["main"]:
        print(*(x[k] for k in ("arm","mean_D","mean_C","within_auc","hits","fp","hit10","fp10","V_type","V_location")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kv",type=Path)
    p.add_argument("--kv-check",type=Path)
    run(**vars(p.parse_args()))
