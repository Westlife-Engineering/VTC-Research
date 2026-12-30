"""S8 CPU audit of four matched visual paths and their complete binary answers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_cascade_check as c, inc_hot_check as hot, inc_visual_cost as worker
from . import inc_crop_check as crop, inc_score, inc_pad as pad
from .cohort import SIDES
from .config import digest, load_pilot, EXP
from .inc_account import table, verify_source
from .inc_fuse import read, sha
from .inc_stats import bootstrap
from .runlog import write_json
from .scoring import binary_reading

MANIFEST = "5a7779058177611b2fd39e69795eedb853375e5b42ed38937ece6d048991ee21"
ARMS = ("stock", "dense", "support", "sparse")
WARM, REPS, DRAWS, SEED = 8, 3, 4000, 42
SIZES = dict(h16=2304*1280*2, h24=2304*1280*2, h31=2304*1280*2, z=576*3584*2)


def originals(root, hashes):
    """The first and last W batches locked for T8. Reuse only its sampling design."""
    protocol, chosen = worker.hot.version(root)
    pairs, groups, manifest = c.cohort(root/"dataset/data", hashes)
    assert manifest == MANIFEST and len(pairs) == 1080 and len(groups) == 2160
    assert set(chosen) == {i for i,p in pairs.items() if p["batch"] in ("expand_1","expand_6")}
    assert len(chosen) == 360 and set(protocol["splits"]) == {"1","6"}
    for name in ("t8-protocol", "expand_1", "expand_6"):
        read(root/f"config/{name}.json", hashes)
    data = root/"dataset/data"
    raw = read(data/"questions.jsonl", hashes)
    assert f"{sha(raw)}  questions.jsonl" in read(data/"MANIFEST.sha256", hashes).decode().splitlines()
    questions = {(q["view_id"],q["kind"]):q for q in map(json.loads, raw.splitlines())}
    assert len(questions) == len(raw.splitlines())
    old = c.native(root,"core01",manifest,hashes,questions,"short")
    refs, pixels = hot.baseline(root,manifest,set(chosen),hashes)
    return pairs, set(chosen), questions, old, refs, pixels


def resolve(z, parent, q, actual, first):
    """Resolve each binary row to the earliest identical packed input in the same question."""
    s, v = z["support"], z["view_id"]
    key = v+"::binary"
    assert q["question_id"] == parent["question_id"] == key and parent["support"] == s
    assert parent["variant"] == ("base" if s == "R1" else "r2")
    assert parent["arm"] == pad.ROUTE and parent["selection"]["support_view_id"] == z["support_view"]
    assert parent["input"]["rows_ref"] == 16 and parent["input"]["rows_query"] == 12
    inc_score.join(parent,q)
    d = z["layouts"][pad.ROUTE]
    base, rows = parent["selection"], d["rows"]
    assert d["cells"] == base["query_cells"] and d["anchors"] == base["ref_anchors"]
    assert rows["original"] == base["row_hashes"] and set(rows) == set(pad.crop.ARMS)
    assert d["same"] == pad.origin(rows,{})
    assert set(z["geometry"]) == set(c.ORDER)
    assert all(len(x["cells"]) == 4 and np.isfinite(x["score"]) for x in z["geometry"].values())
    assert d["tail"]["hashes"]["support_h31"] == z["ref"]["h31"]
    assert d["tail"]["cells"] == d["cells"] and len(d["cells"]) == 12
    windows, pos = crop.layout(d["cells"])
    assert d["tail"]["windows"] == windows and 1 <= len(windows) == d["tail"]["n_windows"] <= 12
    assert d["tail"]["padded"] == 64*(12-len(windows))
    assert all(d["tail"]["hashes"][k] == h for k,h in pos.items())
    values = {"original":parent}
    for mode in pad.crop.ARMS:
        alias = d["same"][mode]
        assert rows[mode][:2] == rows["original"][:2] and rows[mode][3] == pos["cells"]
        if mode in ("sparse","support"):
            assert rows[mode][2] == d["tail"]["hashes"][mode]
        if alias == mode and (mode != "original" or first):
            row = actual.pop((mode,key))
            crop.validate_answer(row,parent,q,d)
            values[mode] = row
        else:
            assert rows[mode] == rows[alias]
            values[mode] = values[alias]
    endpoints = {}
    for arm in ARMS:
        mode = "original" if arm in ("stock","dense") else arm
        endpoints[arm] = dict(answer=hot.expected(values[mode]), rows=rows[mode],
                              geometry=z["geometry"], positions=base["pos_sha256"])
    return dict(endpoints=endpoints, windows=len(windows), aliases=d["same"], ref=z["ref"])


def quality(root, pairs, chosen, questions, old, pixels, hashes):
    """Re-read the S7 rows sealed by the W acceptance. No fitting or quality selection."""
    audit = c.load(root/"summary/pad/audit.json", hashes)
    assert (audit["manifest"],audit["stage"],audit["n"]) == (MANIFEST,"pad01",len(pairs))
    assert audit["inputs"][str(root/"summary/short/audit.json")] == hashes[str(root/"summary/short/audit.json")]
    inputs = {}
    endpoints = {}
    for folder, part, s, files, cmd in c.jobs(root,"pad01",MANIFEST,inputs,"e002.inc_pad"):
        proof = folder/"provenance/pad.json"
        meta = c.load(proof, inputs)
        assert meta["schema"] == "inc-pad/1" and meta["manifest"] == MANIFEST
        assert meta["support"] == s and meta["route"] == pad.ROUTE and meta["width"] == 12
        assert meta["input"] == inputs[str(folder/"pairs.json")] and meta["inputs"] == {}
        assert meta["short"] == hashes[str(root/"summary/short/audit.json")]
        for name, tag in (("inc_pad","module"),("inc_window_tail","tail"),("inc_crop","crop")):
            path = "e002/"+name+".py"
            assert meta[tag] == files[path] == digest(EXP/path)
        raw = read(folder/"answers/pad.jsonl", inputs)
        items = read(folder/"provenance/items.jsonl", inputs)
        last = json.loads(read(folder/"logs/timing.jsonl", inputs).splitlines()[-1])
        assert last["status"] == "passed" and last["notes"] == dict(
            sha=sha(raw), certificates=sha(items), rows=len(raw.splitlines()))
        actual = {}
        for row in map(json.loads, raw.splitlines()):
            assert row["fingerprint"] == inputs[str(proof)] and row["support"] == s
            assert row["key"] == [pad.ROUTE,row["mode"],row["question_id"]]
            if row["kind"] == "binary" and row["pair_id"] in chosen:
                key = row["mode"],row["question_id"]
                assert key not in actual
                actual[key] = row
        order = [(pid,role) for pid in part for role in SIDES]
        for (pid,role), z in zip(order, map(json.loads, items.splitlines()), strict=True):
            view = pairs[pid][role]["view_id"]
            assert z["fingerprint"] == inputs[str(proof)] and z["status"] == "passed"
            assert (z["pair_id"],z["role"],z["support"],z["view_id"]) == (pid,role,s,view)
            assert z["key"] == [view] and z["support_view"] == pairs[pid]["support"][s]
            if pid in chosen:
                assert (s,view) not in endpoints and pixels[s,view] == z["pixels_sha256"]
                endpoints[s,view] = resolve(z,old[s,view,"binary"],questions[view,"binary"],actual,pid==part[0])
        assert not actual
    assert all(audit["inputs"][k] == v for k,v in inputs.items())
    hashes.update(inputs)
    assert endpoints.keys() == pixels.keys()
    return endpoints


def warmups(s, views):
    return [[b,views[b%len(views)],a] for b in range(WARM)
            for a in worker.order(s,views[b%len(views)],b)]


def verify_refs(meta, s, requests, refs, expected):
    prepared = meta["refs"]
    assert set(prepared) == {rid for _,_,_,rid in requests}
    for _,_,view,rid in requests:
        r, base = prepared[rid], refs[s,rid]
        assert r["sizes"] == SIZES and r["ns"] > 0 and r["pixels"] == base["pixels"]
        assert r["hashes"] == expected[s,view]["ref"] and r["hashes"].keys() == SIZES.keys()
        assert {k:v for k,v in r["hashes"].items() if k!="h31"} == base["hashes"]
        assert base["bytes"] == sum(SIZES.values())-SIZES["h31"]


def check_worker(meta, worker_log, events, raw, s, part, views):
    start, end = events
    assert meta["pid"] == worker_log["pid"] and meta["gpu"] == worker_log["uuid"]
    assert worker_log["passed"] and worker_log["seen"] and worker_log["samples"] > 0
    assert worker_log["peak_mib"] >= 10000 and worker_log["code"] == 0 and worker_log["reason"] is None
    assert meta["torch"] == "2.4.1+cu121" and meta["gpu_name"] == "NVIDIA GeForce RTX 3090"
    assert (meta["backend"],meta["dtype"],meta["batch"]) == ("sdpa","bfloat16",1)
    assert meta["arms"] == list(ARMS) and meta["warm"] == WARM and meta["repeats"] == REPS
    assert meta["warmups"] == warmups(s,views)
    assert start["event"] == "start" and start["gpus"] == [meta["gpu"]]
    for z in events:
        assert z["host"] == "gpu41" and z["pid"] == meta["pid"]
        assert z["name"] == "inc-visual-cost" and z["support"] == s
    assert end["event"] == "end" and end["status"] == "passed" and end["notes"] == dict(sha=sha(raw))
    assert end["counts"] == dict(pairs=len(part),supports=len(meta["refs"]),warmups=WARM*len(ARMS),
                                 queries=len(views),calls=len(views)*REPS*len(ARMS))
    return dict(worker=worker_log["name"],support=s,gpu=worker_log["gpu"],uuid=meta["gpu"],pid=meta["pid"],
                samples=worker_log["samples"],sampled_mib=worker_log["peak_mib"],
                peak_mib=end["peak_alloc_mib"],peak_reserved_mib=end["peak_reserved_mib"],
                references=len(meta["refs"]),total_ref_ms=sum(x["ns"] for x in meta["refs"].values())/1e6,
                bytes_per_ref=sum(SIZES.values()),extra_h31_bytes_per_ref=SIZES["h31"],
                warmups=len(meta["warmups"]),calls=end["counts"]["calls"])


def answer_fields(a, role):
    mapped = dict(first_token=a["ids"][0],text=a["text"])
    readings = {}
    for key, method in (("first","first-token"),("strict","strict"),("period","period")):
        readings[key] = binary_reading(mapped,method) or "invalid"
    readings["library"] = binary_reading(dict(first_token=a["library"]),"first-token") or "invalid"
    return dict(**readings, correct=int(readings["first"] == ("Yes" if role == "V" else "No")),
                text=a["text"], first_id=a["ids"][0], library_id=a["library"], stop=a["stop"],
                tie=int(a["tie"]), changed=int(a["ids"][0] != a["library"]),
                tokens=len(a["ids"]), input=a["length"], margin=a["scores"]["Yes"]-a["scores"]["No"])


def measurements(records, expected, common, prev):
    """Both synchronized durations start at the same instant. Never trim outliers."""
    assert len(records) == REPS*len(ARMS)
    values = defaultdict(list)
    timings, samples = [], []
    for j,z in enumerate(records):
        rep,pos = divmod(j,len(ARMS))
        a = worker.order(common["support"],common["view"],rep)[pos]
        assert z["rep"] == rep and z["arm"] == a
        assert all(type(z[k]) is int for k in ("start","vision","elapsed"))
        assert z["start"] >= prev and 0 < z["vision"] < z["elapsed"]
        prev = z["start"]+z["elapsed"]
        assert z["response"] == expected["endpoints"][a], (common["view"],common["support"],a,rep)
        data = dict(**common,arm=a,rep=rep,index=pos,vision=z["vision"]/1e6,elapsed=z["elapsed"]/1e6)
        timings.append(data)
        values[a].append(data)
    assert set(values) == set(ARMS) and all(len(v) == REPS for v in values.values())
    for a in ARMS:
        fields = answer_fields(expected["endpoints"][a]["answer"],common["role"])
        mode = "original" if a in ("stock","dense") else a
        row = dict(**common,arm=a,source_mode=expected["aliases"][mode],**fields)
        for metric in ("vision","elapsed"):
            x = [u[metric] for u in values[a]]
            row[metric] = float(np.median(x))
            row[metric+"_mean"] = float(np.mean(x))
        samples.append(row)
    for row in (*timings,*samples):
        baseline = values["stock"][row["rep"]] if "rep" in row else samples[0]
        for metric in ("vision","elapsed"):
            row[metric+"_minus_stock"] = row[metric]-baseline[metric]
        if "rep" in row:
            row["before_stock"] = int(row["index"] < baseline["index"])
    return samples,timings,prev


def validate(root,stage,hashes):
    assert (worker.ARMS,worker.WARM,worker.REPS) == (ARMS,WARM,REPS)
    starts = hot.assignments(root,stage,hashes)
    spec = c.load(root/f"config/{stage}.queue.json",hashes)
    snap = verify_source(root,stage,spec)
    hashes[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    for name in ("pilot.json","e002/inc_visual_cost.py","e002/inc_hot.py","e002/inc_pad.py",
                 "e002/inc_window_tail.py","e002/inc_crop.py","e002/inc_cascade.py","e002/inc_dispatch.py"):
        assert snap["files"][name] == digest(EXP/name)
    pairs, chosen, questions, old, refs, pixels = originals(root,hashes)
    expected = quality(root,pairs,chosen,questions,old,pixels,hashes)
    hardware, cases, timings = [], [], []
    seen = set()
    cards = {}
    for folder,part,s,files,cmd in c.jobs(root,stage,MANIFEST,hashes,"e002.inc_visual_cost"):
        assert part and set(part) <= chosen and cmd[cmd.index("--pairs")+1] == str(folder/"pairs.json")
        requests = [(pid,role,pairs[pid][role]["view_id"],pairs[pid]["support"][s]) for pid in part for role in SIDES]
        views = [r[2] for r in requests]
        proof = folder/"provenance/visual-cost.json"
        meta = c.load(proof,hashes)
        assert meta["schema"] == "e002/visual-cost/1" and meta["support"] == s
        assert meta["source"] == str(root/"dataset") and meta["manifest"] == MANIFEST
        assert meta["module"] == files["e002/inc_visual_cost.py"] and meta["model"] == load_pilot()["revisions"]["qwen"]
        assert meta["pairs"] == hashes[str(folder/"pairs.json")]
        assert meta["answers"] == hashes[str(root/"summary/pad/audit.json")]
        job = c.load(folder/"logs/latest.json",hashes)
        assert job == c.load(folder/"logs"/(job["attempt"]+".json"),hashes)
        assert starts.pop(folder.name) == (job["attempt"],job["gpu"],job["uuid"])
        assert job["gpu"] in spec["cards"] and cards.setdefault(job["gpu"],job["uuid"]) == job["uuid"]
        assert len(set(cards.values())) == len(cards)
        verify_refs(meta,s,requests,refs,expected)
        events = list(map(json.loads,read(folder/"logs/timing.jsonl",hashes).splitlines()))
        raw = read(folder/"answers/visual-cost.jsonl",hashes)
        hardware.append(check_worker(meta,job,events,raw,s,part,views))
        prev = 0
        for (pid,role,v,rid), x in zip(requests,map(json.loads,raw.splitlines()),strict=True):
            assert x["fingerprint"] == hashes[str(proof)] and x["status"] == "passed"
            assert x["key"] == [s,v] and (x["pid"],x["view"],x["rid"]) == (pid,v,rid)
            assert (s,v) not in seen and pixels[s,v] == x["pixels"]
            seen.add((s,v))
            common = dict(worker=folder.name,gpu=job["gpu"],support=s,pair_id=pid,view=v,rid=rid,
                          role=c.SIDES[role].upper(),batch=pairs[pid]["batch"],product=pairs[pid]["product"],
                          windows=expected[s,v]["windows"])
            samples, detail, prev = measurements(x["records"],expected[s,v],common,prev)
            cases.extend(samples)
            timings.extend(detail)
    assert not starts and seen == expected.keys() and len(seen) == 1440
    assert len(cases) == 5760 and len(timings) == 17280
    return cases,timings,hardware


def distribution(rows,metric):
    x = np.asarray([r[metric] for r in rows])
    diff = np.asarray([r[metric+"_minus_stock"] for r in rows])
    return dict(n=len(x),mean=x.mean(),p05=np.quantile(x,.05),p50=np.median(x),p95=np.quantile(x,.95),
                minimum=x.min(),maximum=x.max(),paired_mean=diff.mean(),paired_p50=np.median(diff),
                paired_p95=np.quantile(diff,.95),shorter=int((diff<0).sum()))


def quality_stats(rows,control):
    out = {k:sum(r[k] for r in rows) for k in ("tie","changed","tokens","input","correct")}
    for key in ("first","strict","period","library"):
        for value in ("Yes","No","invalid"):
            out[key+"_"+value] = sum(r[key]==value for r in rows)
    out.update(hits=sum(r["role"]=="V" and r["first"]=="Yes" for r in rows),
               fp=sum(r["role"]=="N" and r["first"]=="Yes" for r in rows),
               visible=sum(r["role"]=="V" for r in rows),normal=sum(r["role"]=="N" for r in rows),
               rescued=sum(a["correct"]>b["correct"] for a,b in zip(rows,control,strict=True)),
               lost=sum(a["correct"]<b["correct"] for a,b in zip(rows,control,strict=True)),
               flips=sum(a["first"]!=b["first"] for a,b in zip(rows,control,strict=True)),
               input_mean=out["input"]/len(rows),tokens_mean=out["tokens"]/len(rows))
    return out


def contrast(values,reference):
    diff = values-reference
    ratio = values/reference
    lo,hi = np.quantile(diff[1:],[.025,.975])
    rlo,rhi = np.quantile(ratio[1:],[.025,.975])
    return dict(value=values[0],control=reference[0],delta=diff[0],lo=lo,hi=hi,
                ratio=ratio[0],ratio_lo=rlo,ratio_hi=rhi,relative_delta=ratio[0]-1)


def decision(ci):
    rows = {(r["support"],r["boundary"]):r for r in ci
            if r["role"]=="all" and r["support"] in c.SUPPORTS and r["metric"]=="mean"
            and r["arm"]=="support" and r["reference"]=="stock"}
    out = []
    for s in c.SUPPORTS:
        vision,total = rows[s,"vision"],rows[s,"elapsed"]
        out.append(dict(support=s,vision_ratio=vision["ratio"],vision_delta=vision["delta"],
                        vision_hi=vision["hi"],elapsed_ratio=total["ratio"],elapsed_delta=total["delta"],
                        timing_pass=int(vision["ratio"] <= .95 and vision["hi"] < 0 and total["delta"] <= 0)))
    return out


def aggregate(cases,timings):
    result = defaultdict(list)
    weights = bootstrap(18,DRAWS,SEED)
    for s in (*c.SUPPORTS,"both"):
        by = defaultdict(dict)
        for r in cases:
            if s!="both" and r["support"]!=s:
                continue
            key = r["support"],r["pair_id"],r["role"]
            assert key not in by[r["arm"]]
            by[r["arm"]][key] = r
        assert set(by) == set(ARMS)
        assert all(x.keys()==by["stock"].keys() for x in by.values())
        for role in ("all","V","N"):
            keys = sorted(k for k in by["stock"] if role=="all" or k[-1]==role)
            data = {a:[by[a][k] for k in keys] for a in ARMS}
            products,inv = np.unique([r["product"] for r in data["stock"]],return_inverse=True)
            assert len(products) == 18
            for a,rows in data.items():
                assert all(r["gpu"]==b["gpu"] and r["view"]==b["view"]
                           for r,b in zip(rows,data["stock"],strict=True))
                result["answers"].append(dict(support=s,role=role,arm=a,n=len(keys),
                                              **quality_stats(rows,data["stock"])))
            for metric in ("vision","elapsed"):
                base = dict(support=s,role=role,boundary=metric)
                est = {}
                for a,rows in data.items():
                    result["main"].append(dict(**base,arm=a,**distribution(rows,metric),
                                               average_all_repeats=np.mean([r[metric+"_mean"] for r in rows])))
                    est[a] = hot.intervals(np.array([r[metric] for r in rows]),inv,weights)
                for ref in ("stock","dense"):
                    for a in (ARMS[1:] if ref=="stock" else ARMS[2:]):
                        for j,k in enumerate(("mean","p95")):
                            result["ci"].append(dict(**base,arm=a,reference=ref,n=len(keys),metric=k,
                                                     **contrast(est[a][j],est[ref][j])))
    for name, rows, axes in (("strata",cases,("gpu","batch","product","windows")),
                             ("repeats",timings,("rep","index","before_stock"))):
        groups = defaultdict(list)
        for r in rows:
            for axis in axes:
                groups[r["support"],r["arm"],axis,r[axis]].append(r)
        for (s,a,axis,level), subset in sorted(groups.items()):
            for metric in ("vision","elapsed"):
                result[name].append(dict(support=s,arm=a,boundary=metric,axis=axis,level=level,
                                         **distribution(subset,metric)))
    result["decision"] = decision(result["ci"])
    return result


def run(root,stage,out):
    if not __debug__:
        raise RuntimeError("S8 acceptance requires Python assertions")
    assert not out.exists() and out.parent == root/"summary"
    hashes = {}
    cases,timings,hardware = validate(root,stage,hashes)
    result = dict(cases=cases,timings=timings,hardware=hardware,**aggregate(cases,timings))
    out.mkdir()
    sha256 = {}
    for key,rows in result.items():
        path = out/(key+".csv")
        table(path,rows)
        sha256[path.name] = digest(path)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),stage=stage,manifest=MANIFEST,
        inputs=hashes,sha=sha256,module=digest(__file__),draws=DRAWS,seed=SEED,workers=len(hardware),
        pairs=360,requests=len(cases)//len(ARMS),executions=len(timings),warmups=sum(z["warmups"] for z in hardware),
        sampling=worker.hot.PROTOCOL,timing_pass=all(r["timing_pass"] for r in result["decision"]),
        unit="Milliseconds per single image request with one warm reference. Vision includes CPU patch transfer, "
             "query tower, routing and row assembly. Elapsed includes that synchronization and the binary answer. "
             "Reference preparation, image processing, evidence hashing and storage are excluded.",
        paired="Median of three runs per key and boundary. Main paired statistics use arm minus stock. CI compares "
               "means or marginal p95s with each named reference. Relative delta is ratio minus one. "
               "95% intervals resample products jointly across arms, supports and roles at fixed GPU assignment.",
        scope="Both pools separate R1/R2 requests. First token is primary. No gate, exit or follow-up. "
              "Decision covers timing only. Quality and exactness on Y and W require separate acceptance."))
    print(out,len(hardware),"workers",len(timings),"timings",result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True),args.stage,args.out.resolve())
