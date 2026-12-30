"""V6. Verify physical attention observations and construct paired scores after inference."""
import argparse
from collections import defaultdict, Counter
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_influence as w, inc_cascade_check as c
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import require,read,sha
from .runlog import tensor_digest,write_json

TAPS = tuple(map(str,w.GLOBAL))


def window_layout(x):
    x = np.asarray(x,dtype=float)
    require(x.size==576 and np.isfinite(x).all(),"raster cells")
    return x.reshape(6,4,6,4).transpose(0,2,1,3).reshape(36,16)


def local(basic):
    require(set(basic)==set(w.BASIC),"geometric controls")
    values = {}
    for k,v in basic.items():
        win = window_layout(v)
        require(len(v)==576 and win.min()>=-.0001 and win.max()<=2.0001,"cosine distance")
        values[k] = np.sort(np.clip(win,0,2),axis=1)[:,-4:].mean(1)
    return values


def normalized(x):
    x = np.asarray(x,float)
    require(x.shape==(4,36) and np.isfinite(x).all() and x.min()>=0,"score vector")
    scales = x.mean(1)
    require(scales.min()>0,"zero-mean layer")
    return scales,(x/scales[:,None]).mean(0)


def vectors(part):
    for k,x in local(part["basic"]).items():
        yield (k,"all"),(x,{})
    for k in w.FAMILIES:
        mat = np.array([part["windows"][t][0][k] for t in TAPS])
        scale,total = normalized(mat)
        joint = {g:np.array([a[t][0][k][0] for t in TAPS]) for g,a in part["joint"].items()}
        for j,t in enumerate(TAPS):
            yield (k,t),(mat[j],{g:y[j] for g,y in joint.items()})
        yield (k,"all"),(total,{g:(y/scale).mean() for g,y in joint.items()})


def target(x,cov):
    require(x.shape==cov.shape==(36,) and 0<=cov.min()<=cov.max()<=1 and
            np.isclose(cov.sum(),1.),"coverage vector")
    top = np.argsort(-x,kind="stable")[:3]
    area = min(1.,float(cov[top].sum()))
    return dict(hit1=int(cov[top[0]]>0),hit3=int(area>0),area1=cov[top[0]],area3=area,
                leader=int(top[0]),top3=" ".join(map(str,top)),s1=float(x[top[0]]),s3=float(x[top].mean()),
                top_tie=int((x==x[top[0]]).sum()>1))


def cases(meta,coverage,trial,donor,data):
    n = window_layout(coverage).sum(1)
    require(n.min()>=0 and n.sum()>0,"empty target")
    cov = n/n.sum()
    visible = dict(vectors(data["visible"]))
    normal = dict(vectors(data["normal"]))
    require(len(visible)==64 and visible.keys()==normal.keys(),"signals")
    for key,(v,jv) in visible.items():
        x,jn = normal[key]
        values = {}
        for g,p in (("t","truth"),("p","placebo")):
            for side,score,joint in (("v",v,jv),("n",x,jn)):
                field = g.upper()+side
                values[field] = float(score[trial[p]].mean()) if trial["eligible"] else ""
                values["J"+field] = joint.get(g,"")
        top = target(v,cov)
        neg = target(x,cov)
        yield dict(**meta,donor=donor,signal=key[0],tap=key[1],**values,**top,
                   N_s1=neg["s1"],N_s3=neg["s3"],N_leader=neg["leader"],N_top3=neg["top3"])


def check_controls(root,z,entry,old,proof):
    s = z["support"]
    path = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(c.view_key(entry["view_id"])+".pt")
    proof[str(path)] = digest(path)
    require(old[s][str(path)]==proof[str(path)],"full cache")
    x = torch.load(path,weights_only=True,map_location="cpu")
    require(x["manifest"]==w.X_MANIFEST and tuple(x["taps"])==c.TAPS and
            x["view_id"]==entry["view_id"] and x["support_view_id"]==entry["ref"] and x["support"]==s
            and x["pixels_sha256"]==entry["query_pixels"] and x["ref_z"]==entry["ref_z_sha"]
            and tensor_digest(x["z"])==entry["query_sha"],"cache alignment")
    for k in w.BASIC:
        idx = c.TAPS.index(int(k[1:]))
        f = x["dev"][idx] if k[0]=="h" else 1.-x["top5_cos"][idx,:,0]
        require(f.tolist()==z["parts"]["match"]["basic"][k],"cache signal drift "+k)


def physical(package,sources,recipients):
    score,check = package
    require(set(score)==set(w.FAMILIES) and all(len(series)==sources and
            all(0<=a<math.inf for a in series) for series in score.values()),"response array")
    for key in ("mass_old","mass_new"):
        require(max(score[key])<=1.00001,"attention mass")
    require(check["n_sources"]==sources and check["n_receivers"]==recipients and
            all(math.isfinite(x) and x>=0 for x in check.values()) and
            check["max_norm_error"]<=2e-5 and check["max_row_error"]<=2e-5 and
            check["max_col_error_per_row"]==check["max_col_error"]/recipients<=2e-5 and
            0<=check["zero_mass_heads"]<=sources*2*16,"attention marginals")
    return check


def probes(probe,layer,expected,match,first):
    if not first:
        require(not probe,"extra direct check")
        return {}
    require(set(probe)==set(expected)|({"identity"} if match else set()),"missing direct check")
    if match:
        ctrl = probe["identity"]
        require(set(ctrl)=={"k","v","kv","k_ind","v_ind","kv_ind"} and
                all(d==0 for d in ctrl.values()),"identity reproduction")
    out = {}
    for region,scores in expected.items():
        pos = w.spot(int(layer))[0][0] if region=="single" else 0
        direct = probe[region]
        require(set(direct)=={"k","v","kv","mass_old","mass_new"},"brute force keys")
        errs = []
        for k,x in direct.items():
            err = abs(x-scores[k][pos])
            require(0<=x<math.inf and err<=2.e-5+2.e-4*abs(x),"direct replacement "+k)
            errs.append(err)
        out[region] = max(errs)
    return out


def check_part(part,trial,match,first,quality):
    wins,joint,spot = (part[k] for k in ("windows","joint","probes"))
    expected = w.joint_windows(trial) if match else {}
    require(set(wins)==set(TAPS) and set(spot)==(set(TAPS) if first else set())
            and set(joint)==set(expected) and all(set(x)==set(TAPS) for x in joint.values()),"attention coverage")
    for t in TAPS:
        packets = dict(single=wins[t],**{g:p[t] for g,p in joint.items()})
        errors = probes(spot.get(t,{}),t,{g:a[0] for g,a in packets.items()},match,first)
        for g,item in packets.items():
            n,u = (36,2240) if g=="single" else (1,64*len(expected[g][1]))
            check = physical(item,n,u)
            quality[t,g].append(dict(**check,brute=int(g in errors),direct_error=errors.get(g,0.)))
            if g!="single":
                ids = expected[g][0]
                for k in ("k_l2","v_l2"):
                    value = np.mean([wins[t][0][k][j] for j in ids])
                    require(np.isclose(value,item[0][k][0],rtol=2e-5,atol=1e-5),"source rows")
    for k,x in part["basic"].items():
        quality[k,"cells"].append(dict(min_cos_dist=min(x),negative_cells=int((np.array(x)<0).sum())))


def summarize(quality):
    for (tap,g),records in sorted(quality.items()):
        row = dict(tap=tap,region=g,n=len(records))
        for k in records[0]:
            x = [z[k] for z in records]
            if k in ("zero_mass_heads","brute","negative_cells"):
                row[k] = sum(x)
            elif k in ("min_cos_dist","n_receivers"):
                row[k] = min(x)
            else:
                row[k] = max(x)
        yield row


def verify_item(z,header,s,entry,trial,donors,refs,traces,first,quality):
    v = entry["view_id"]
    require(z["key"]==[v] and z["status"]=="passed" and set(z["parts"])==set(w.DONORS)
            and all(z[k]==x for k,x in header.items()),"item identity")
    trace = z["trace"]
    w.vi.check_trace(trace)
    require(trace["z"]==entry["query_sha"] and trace["pixels"]==entry["query_pixels"] and
            traces.setdefault(v,trace)==trace,"stock query")
    for kind,d in zip(w.DONORS,w.SUP[s],strict=True):
        part = z["parts"][kind]
        rid = donors[d]
        rt = part["trace"]
        w.vi.check_trace(rt)
        require(part["ref"]==rid and (rt["pixels"],rt["z"])==refs[rid] and traces.setdefault(rid,rt)==rt and
                all(rt[k]==trace[k] for k in ("layout","cos","sin")),"stock reference")
        check_part(part,trial,kind=="match",first,quality)
    for t in TAPS:
        a,b = (z["parts"][k]["windows"][t][0]["mass_old"] for k in w.DONORS)
        require(a==b,"pre-swap mass changed")


def sources(root,proof):
    sample = w.Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==w.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"manifest")
    for k in ("supports.jsonl",):
        lock = {n:h for h,n in (s.split() for s in (sample.data/"MANIFEST.sha256").read_text().splitlines())}
        require(sha(read(sample.data/k,proof))==lock[k],"support manifest")
    for rel in ("isolate-input/audit.json","isolate-input/inputs.jsonl",
                "subspace-design/audit.json","subspace-design/inputs.jsonl"):
        read(root/"summary"/rel,proof)
    for rows in (sample.items,sample.support_rows):
        for obj in rows.values():
            path = sample.data/obj["image"]
            proof[str(path)] = digest(path)
            require(proof[str(path)]==obj["image_sha256"],"image")
    entries,_ = w.b8.index(root)
    old = {}
    for s in w.SUP:
        a = c.load(root/f"summary/g7direct{s[1]}/audit.json",proof)
        require(a["source"]==str(root/"dataset") and a["manifest"]==h and a["support"]==s,"control cache")
        old[s] = a["hashes"]
    return sample,pairs,w.geometry.index(root),w.views.allocation(sample),entries,w.parents(entries),old


def audit(root,stage):
    proof = {}
    sample,pairs,geom,donors,entries,refs,old = sources(root,proof)
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    module = "e002.inc_influence"
    require(all(j["cmd"][0]==module for j in spec["jobs"]),"mixed stage")
    traces,total,seen = {},Counter(),set()
    all_quality = defaultdict(lambda:defaultdict(list))
    output,workers,taps = [],[],{}
    for folder,ids,s,files,cmd in c.jobs(root,stage,w.X_MANIFEST,proof,module):
        path = folder/"provenance/influence.json"
        cfg = c.load(path,proof)
        fp = proof[str(path)]
        require(cfg==w.header(root/"dataset",folder/"pairs.json",s,files) and
                cmd==[module,"--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),
                      "--support",s],"worker config")
        stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
        latest = c.load(folder/"logs/latest.json",proof)
        require(stats["event"]=="end" and stats["name"]=="inc-influence" and stats["status"]=="passed" and
                latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
        archive = folder/"provenance/items.jsonl"
        proof[str(archive)] = digest(archive)
        peak = stats["notes"]["peak_bytes"]
        mem = {k:stats["notes"][k] for k in ("loaded_bytes","init_peak_bytes","peak_bytes")}
        require(min(peak,mem["init_peak_bytes"])>=mem["loaded_bytes"]>0 and stats["notes"]==
                dict(certificates=proof[str(archive)],n=2*len(ids),**mem),"archive integrity")
        count = Counter(pairs=len(ids),references=len({donors[i][d] for i in ids for d in w.SUP[s]}))
        quality = all_quality[s]
        archived = set()
        with archive.open("rb") as stream:
            for i in ids:
                require((i,s) not in seen,"duplicate")
                seen.add((i,s))
                pair,trial = pairs[i],geom[i,s]
                eligible = int(trial["eligible"])
                require(trial["support_id"]==pair["support"][s] and
                        trial["eligible"]==geom[i,"R1"]["eligible"]==geom[i,"R2"]["eligible"],"geometry")
                data = {}
                for role,item in sample.sides(pair):
                    v = item["view_id"]
                    entry = entries["qwen",s,v]
                    z = json.loads(next(stream))
                    head = dict(pair_id=i,role=role,image=item["image_sha256"],fingerprint=fp,support=s)
                    first = i==ids[0] and role=="visible"
                    verify_item(z,head,s,entry,trial,donors[i],refs,traces,first,quality)
                    check_controls(root,z,entry,old,proof)
                    data[role] = z["parts"]
                    count.update(queries=1,windows=288,joint=8*eligible,brute=int(first)*(8+8*eligible),
                                 identity=int(first)*4)
                cov = sample.items[pair["visible"]["view_id"]]["coverage"]
                fields = {k:pair[k] for k in ("pair_id","product","camera","batch","code","bin")}
                fields.update(support=s,eligible=eligible,
                              same_p=int(eligible and geom[i,"R1"]["placebo"]==geom[i,"R2"]["placebo"]))
                for name in w.DONORS:
                    output.extend(cases(fields,cov,trial,name,{k:x[name] for k,x in data.items()}))
            require(not stream.read(1) and dict(count)==stats["counts"],"ledger or trailing records")
        for v in sorted({donors[i][w.SUP[s][0]] for i in ids} |
                        ({pairs[i][side]["view_id"] for i in ids for side in ("visible","normal")}
                         if s=="R1" else set())):
            key = traces[v]["taps"]["h16"]
            path = folder/"provenance/h16"/(key+".bf16")
            require(path.resolve()==path and path.stat().st_size==576*4*1280*2,"H16 archive")
            proof[str(path)] = digest(path)
            require(proof[str(path)]==key,"H16 digest")
            archived.add(path)
            row = dict(view_id=v,kind="support" if v in sample.support_rows else "query",sha256=key,
                       path=str(path.relative_to(root)),pixels=traces[v]["pixels"],z=traces[v]["z"])
            require(taps.setdefault(v,row)["sha256"]==key,"H16 copies differ")
        require(set((folder/"provenance/h16").iterdir())==archived,"H16 shard inventory")
        total.update(count)
        workers.append(dict(shard=folder.name,support=s,**mem,**count))
    require(len(seen)==720 and len(traces)==900 and len(output)==92160 and total["joint"]==11232,"coverage")
    q = [dict(support=s,**z) for s,data in sorted(all_quality.items()) for z in summarize(data)]
    require(set(taps)==set(traces) and len(taps)==900,"H16 inventory")
    return proof,total,dict(physical=q,workers=workers,scores=output,taps=[taps[v] for v in sorted(taps)])


def save(root,stage,out):
    require(__debug__ and stage=="influence01" and out==root/"summary/influence" and not out.exists(),"fresh V6")
    proof,total,tabs = audit(root,stage)
    out.mkdir()
    for k,records in tabs.items():
        table(out/(k+".csv"),records)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(__file__),root=str(root),
        manifest=w.X_MANIFEST,modules={str(m.__file__):digest(m.__file__) for m in
                                    (w,w.op,w.vi,w.views,w.geometry,w.b8,w.signals,c)},
        inputs=proof,stage=stage,n=360,counts=dict(total),sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="36 row-major windows. Unmodified native Qwen. Donors match or same object at adjacent "
              "camera. Every layer divided by its own per-image 36-window mean before averaging. "
              "J-prefixed values are joint T/P against U and use the same divisor. Controls h7/16 "
              "and g16/24 average top four cells per window. The native 36-window vector ignores labels. "
              "The same worker computes separate mask-dependent joint probes. Only the full joint "
              "source has a fixed receiver marginal in joint _ind. Hit and area use actual coverage."))
    print(out,{k:len(x) for k,x in tabs.items()},dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="influence01")
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
