"""S4 CPU acceptance. Reconstruct window masks, question layouts and readout provenance.

Trace hashes, BF16 comparisons and distances are GPU measurements. Replay
checks here compare them across factorial cells, donors, views and menus.
"""
from collections import Counter
import json
import math

import numpy as np

from . import inc_field as w, inc_text_source_check as check
from .cohort import Sample
from .config import EXP, digest
from .inc_account import table
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, PARENTS, inputs, read, require
from .inc_relay import selected
from .questions import NONE
from .runlog import write_json


def design(p, role, route, coords, visible):
    src = p["visible" if route=="matched" else role]["view_id"]
    data = coords[src+"::binary"]
    a = data["choices"]["a"]
    order = sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]
    cells = sorted(order)
    require(len(a["dev"])==576 and order==a["order"] and cells==a["cells"]
            and data["qid"]==src+"::binary" and a["donor"]==p["support"]["R1"], "J7 H24 rank")
    grid = np.arange(576).reshape(6,4,6,4).transpose(0,2,1,3).reshape(36,16)
    active = np.isin(grid,cells).any(axis=1)
    windows = active.nonzero()[0].tolist()
    mask = np.repeat(~active,64)
    cov = np.asarray(visible["coverage"],dtype=float).ravel()
    require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0,
            "invalid visible-area map")
    def covered(c):
        return (float(cov[c].sum()/cov.sum()),int(not np.any(cov[~np.isin(np.arange(576),c)])))
    fraction, full = covered(cells)
    wide, full_window = covered(grid[active].ravel())
    import hashlib
    return dict(pair_id=p["pair_id"],role=role[0].upper(),route=route,
                product=p["product"],camera=p["camera"],batch=p["batch"],
                code=visible["defect_code"],bin=visible["area_bin"],windows=len(windows),
                cells=json.dumps(cells),window_ids=json.dumps(windows),mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                coverage=fraction,window_coverage=wide,coverage_full=full,window_full=full_window)


def designs(sample,coords):
    result = {}
    for p in sample.pairs:
        v = sample.items[p["visible"]["view_id"]]
        for route,role in w.ROUTES:
            result[p["pair_id"],role,route] = design(p,role,route,coords,v)
    own = [z for z in result.values() if z["role"]=="V"]
    other = [z for z in result.values() if z["role"]=="N" and z["route"]=="own"]
    require(len(result)==1080 and sum(z["windows"] for z in own)==4340 and sum(z["windows"] for z in other)==4629
            and sum(z["coverage_full"] for z in own)==81 and sum(z["window_full"] for z in own)==281
            and sum(z["coverage"]==0 for z in own)==29 and sum(z["window_coverage"]==0 for z in own)==4,
            "X geometry differs from the initial selection audit")
    return result


def shard(sample,folder,proof):
    root, wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/field.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_field","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/field.jsonl"
    n,sha = 40*len(batch),digest(path)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch) and n>0 and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==w.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=w.k7.AUDIT), "shard acceptance")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=n,sha256=sha)


def dose(z,n):
    angle,l2,norm = (z[k] for k in ("angle","l2","norm"))
    require(all(math.isfinite(x) for x in (angle,l2,norm)) and 0<=angle<=math.pi+1e-5
            and 0<=norm<=l2+1e-4*max(1,l2) and l2>=0 and type(z["changed"]) is int
            and 0<=z["changed"]<=n and ((l2>0)==(z["changed"]>0))
            and (l2>0 or angle==norm==0), "invalid distance or changed count")


def audit_traces(traces, design, own):
    """Verify dynamic prefixes, immutable source halves and both factorial marginals."""
    route = design["route"]
    outside = 64*(36-design["windows"])
    directions = ("next","prev") if route=="own" else ("next",)
    require(set(traces)=={(d,a) for d in directions for a in ("00","01","10","11")},
            "incomplete trace grid")
    anchor = traces["next","11"]
    for (d,arm), t in traces.items():
        delta = t["delta"]
        dose(delta,24)
        require(t["mask"]==design["mask"] and len(t["taps"])==4
                and all(check.sha(t[k]) for k in ("base","output","merged")) and t["base"]==anchor["base"]
                and (t["output"]==t["base"])==(arm=="11")== (delta["changed"]==0)
                and (t["merged"]==own["raster"][1])==(arm=="11"), "wrong visual endpoint")
        if arm=="11":
            require(t==anchor,"donor changed the all-own output")
        # Late interventions cannot alter the three earlier writes or H31 interior.
        early = traces[d,arm[0]+"1"]["taps"]
        require(t["taps"][:3]==early[:3] and t["taps"][3]["inner_sha"]==early[3]["inner_sha"]
                and t["taps"][3]["inner_changed"]==early[3]["inner_changed"],"late source changed prefix")
        if arm[0]=="1":
            require(t["taps"][:3]==anchor["taps"][:3],"changed clean prefix")
        for i,(k,step) in enumerate(zip((7,15,23,31),t["taps"],strict=True)):
            bit = arm[int(k==31)]
            baseline = anchor["taps"][i]
            dose(step,outside)
            require(step["layer"]==k and step["bit"]==bit and step["rows"]==outside
                    and check.sha(step["inner_sha"]) and check.sha(step["exterior_sha"])
                    and type(step["inner_changed"]) is int and 0<=step["inner_changed"]<=2304-outside
                    and type(step["vs_clean"]) is int and 0<=step["vs_clean"]<=outside
                    and (step["inner_sha"]==baseline["inner_sha"])==(step["inner_changed"]==0)
                    and (step["exterior_sha"]==baseline["exterior_sha"])==(bit=="1")== (step["vs_clean"]==0),
                    "wrong block, rows or source")
            if k==7 or arm[0]=="1":
                require(step["inner_changed"]==0 and step["changed"]==step["vs_clean"], "non-live clean input")
            if bit=="0":
                both = traces[d,"00"]["taps"][i]
                require(step["exterior_sha"]==both["exterior_sha"] and step["vs_clean"]==both["vs_clean"],
                        "donor rows depend on the previous bit")
    if route=="own":
        require(all(a["exterior_sha"]!=b["exterior_sha"] for a,b in zip(
            traces["next","00"]["taps"],traces["prev","00"]["taps"])), "donors aliased")


def peers(sample,p):
    group = sorted((x for x in sample.pairs if (x["product"],x["camera"])==(p["product"],p["camera"])),
                   key=lambda x:x["pair_id"])
    i = group.index(p)
    require(len(group)==4 and len({x["support"]["R1"] for x in group})==1, "invalid support stratum")
    d = dict(next=group[(i+1)%4],prev=group[i-1])
    require(len({p["visible"]["group_id"],p["normal"]["group_id"],
                 *(a["normal"]["group_id"] for a in d.values())})==4, "donors not independent")
    return d


def evidence(src,model,old,views,seen):
    for key,view in views.items():
        z = src[key]
        anchor = check.raster(old,view)
        require(all(z[k]==x for k,x in anchor.items()) and len(z["taps"])==4 and all(map(check.sha,z["taps"]))
                and seen.setdefault((model,view),z)==z, "wrong clean frame or tap hashes")
    require(src["own"]["raster"][0]==src["donor"]["raster"][0]
            and all(x!=y for x,y in zip(src["own"]["taps"],src["donor"]["taps"])), "support or donor changed")


def accept_pair(sample,p,model,old,lm,qs,coords,menu,fp,records,path,first,plans,seen,doses):
    pid = p["pair_id"]
    donors = peers(sample,p)
    src, = [q for q in sample.by_pair[menu] if q["kind"]=="type" and q["role"]=="normal"]
    order = list(src["menu"].values())
    v = sample.items[p["visible"]["view_id"]]
    for role,item in sample.sides(p):
        qid = item["view_id"]+"::type"
        for m,q in qs[qid].items():
            require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                    and q["menu"][q["truth_letter"]]==q["truth_semantic"]==
                    (v["defect_code"] if role=="visible" else NONE), "wrong menu or truth")
            check.layout(lm,model,q,p,menu,coords[item["view_id"]+"::binary"],old["SS",m,qid][0])
    traces = {(role,route):{} for route,role in w.ROUTES}
    embeds, paths = {}, {}
    for key in w.keys(p):
        line,raw = next(records)
        r = json.loads(raw)
        route,d,arm,m,qid = key
        q = qs[qid][m]
        role = q["role"]
        plan = plans[pid,role,route]
        vqid = p["visible"]["view_id"]+"::type"
        origin = vqid if route=="matched" else qid
        prev,link = old["SS",m,origin]
        own = old["SS",m,qid][0]
        donor = donors[d]["normal"]["view_id"]
        s = r["source"]
        t = s["trace"]
        anchor = route=="own" and arm=="11"
        replay = anchor and first and d=="next"
        reuse = anchor and not replay
        require(r["key"]==list(key) and r["test"]=="inc-field" and r["model"]==model and r["status"]=="passed"
                and r["support"]=="R1" and r["direction"]==d and r["arm"]==arm and r["route"]==route
                and r["variant"]==m and r["parent"]==link and r["fingerprint"]==fp
                and r["input"]==prev["input"] and r["replay"]==replay and ("reused_from" in r)==reuse
                and math.isfinite(r["seconds"]) and r["seconds"]>=0
                and (not reuse or (r["seconds"]==0 and r["reused_from"]==prev["key"]))
                and all(r[k]==own[k] for k in (*w.k7.IDENTITY,"body_sha256","asked_id"))
                and q["body"]==qs[origin][m]["body"], "identity, template, parent or reuse")
        evidence(s,model,old,dict(own=q["view_id"],donor=donor),seen)
        sel,base = r["selection"],prev["selection"]
        hashes = [*base["row_hashes"][:2],t["output"],base["row_hashes"][3]]
        require(sel==dict(base,query_pixels=s["own"]["pixels"],row_hashes=hashes,embeds_sha256=sel["embeds_sha256"])
                and sel["ref_pixels"]==own["selection"]["ref_pixels"] and check.sha(sel["embeds_sha256"])
                and sel["query_cells"]==json.loads(plan["cells"]) and s["windows"]==json.loads(plan["window_ids"])
                and traces[role,route].setdefault((d,arm),t)==t
                and embeds.setdefault((m,plan["cells"],t["output"]),sel["embeds_sha256"])==sel["embeds_sha256"],
                "window, menu, SS layout or delivered tensor")
        if anchor:
            require(sel==base and w.k7.response(r)==w.k7.response(prev),"J8 replay or reuse mismatch")
        if route=="own":
            require(t["base"]==base["row_hashes"][2], "wrong selected anchor")
        z = check.answer(r,lm,qs[qid]["base"])
        info = check.j8.semantic(z,v["defect_code"])
        info.pop("correct")
        index = dict(model=model,pair_id=pid,role=role[0].upper(),route=route,direction=d,arm=arm)
        paths.setdefault((role,route,d,arm),line)
        yield dict(**index,menu=m,product=p["product"],camera=p["camera"],batch=p["batch"],
                   code=v["defect_code"],bin=v["area_bin"],question_id=qid,menu_pair_id=menu,
                   truth=q["truth_semantic"],truth_letter=z["letter"],path=str(path),line=line,
                   replay=int(replay),reused=int(reuse),**info,donor_pair=donors[d]["pair_id"],donor_view=donor,
                   first_token=z["first"],library_token=z["library"],steps=z["steps"],seconds=r["seconds"],
                   rows_sha=t["output"],input_sha=sel["embeds_sha256"],**t["delta"],
                   **{k:plan[k] for k in ("windows","coverage","window_coverage","coverage_full","window_full")})
    for (role,route),grid in traces.items():
        plan = plans[pid,role,route]
        audit_traces(grid,plan,seen[model,p[role]["view_id"]])
        for (d,arm),t in grid.items():
            for step in t["taps"]:
                doses.append(dict(model=model,pair_id=pid,role=role[0].upper(),route=route,direction=d,arm=arm,
                                  path=str(path),line=paths[role,route,d,arm],**step))
    # Both use S_V and therefore the same exterior rows of the same next-normal trajectory.
    first_grid = traces["visible","own"]["next","00"]["taps"]
    other_grid = traces["normal","matched"]["next","00"]["taps"]
    require(all(a["exterior_sha"]==b["exterior_sha"] for a,b in zip(first_grid,other_grid)),
            "matched exterior source changed")


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    menus,qs,coords,proof = inputs(sample)
    plans = designs(sample,coords)
    old = {m:w.k7.originals(sample,m,qs,proof) for m in PARENTS}
    lms = {m:check.tokenizer(m) for m in PARENTS}
    missing = {m:set(menus) for m in PARENTS}
    shards,seen,cases,doses = {},{},[],[]
    for folder in runs:
        model,batch,path,meta = shard(sample,folder.resolve(strict=True),proof)
        shards[str(path)] = meta
        with path.open() as stream:
            records = enumerate(stream,1)
            n = len(cases)
            for i,p in enumerate(batch):
                pid = p["pair_id"]
                require(pid in missing[model],"duplicate pair")
                missing[model].remove(pid)
                cases.extend(accept_pair(sample,p,model,old[model],lms[model],qs,coords,menus[pid],meta["meta"],
                                         records,path,i==0,plans,seen,doses))
            require(next(records,None) is None and len(cases)==n+meta["rows"],"missing or extra records")
    counts = Counter("replay" if r["replay"] else "reused" if r["reused"] else "new" for r in cases)
    require(not any(missing.values()) and len(cases)==28800 and len(doses)==57600 and len(seen)==1440
            and counts==dict(new=23040,replay=4*len(shards),reused=5760-4*len(shards)), "S4 coverage")
    out.mkdir()
    table(out/"design.csv",plans.values())
    table(out/"cases.csv",cases)
    table(out/"dose.csv",doses)
    write_json(out/"audit.json",dict(schema="e002/field-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=w.k7.AUDIT,shards=shards,
        rows=len(cases),counts=counts,checker=digest(__file__),arms=list(w.ARMS),menus=list(MENUS),
        dependencies={k:digest(EXP/"e002"/(k+".py")) for k in ("inc_text_source_check","inc_label_grid_check",
            "inc_order_check","inc_counterpart_check","inc_account","inc_score","scoring")},
        sha={n:digest(out/n) for n in ("cases.csv","design.csv","dose.csv")},
        note="All labels index the original examples. Matched N uses V coordinates, matched V aliases own.next. "
             "Coverage uses the V mask in each route. BF16 hashes and distances are device attestations.",
        dose="cases compares 24 merger rows with the unperturbed recipient at the same coordinates. "
             "dose compares exterior rows before and after each write. inner_changed and vs_clean compare live "
             "interior and delivered exterior respectively with the unperturbed recipient at that depth."))
    print(out,len(cases),counts)


if __name__=="__main__":
    run(**w.k7.j8.arguments(check=True))
