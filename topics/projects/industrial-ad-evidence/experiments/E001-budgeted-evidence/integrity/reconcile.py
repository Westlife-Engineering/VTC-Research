"""Read-only E001 evidence reconciliation. No imports from recorded source, no data loads.

Use --check, optionally --out DIR (new directory outside repository under ROOT/integrity)
and --scope prior/registry.json to re-audit just that immutable registration set.
"""
import argparse
from collections import Counter,defaultdict
import datetime as dt
from graphlib import TopologicalSorter,CycleError
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import time

HERE=Path(__file__).resolve().parents[1]
REG=HERE/"results/runs"
ROOT=Path.home()/"vtc-runs/industrial-ad-evidence/E001-budgeted-evidence"
MMAD_PATH=Path.home()/"vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl"
MMAD_SHA="7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
MMAD_RELEASE=("jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97"
              "+jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102")
ID=re.compile("[0-9]{8}T[0-9]{6}Z-gpu39-[a-f0-9]{32}")
UUID=re.compile("GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
ROLES={"manifest.jsonl","extension.jsonl","extra.jsonl","visibility.jsonl","trainfit.jsonl"}
DOCUMENTED={"20261226T214355Z-gpu39-4784ab20d3374dd6a9b45cc25b0b1318":
            "20261226T214403Z-gpu39-3b0948a81a3d4251854ad91e4513d154"}


def unique(pairs):
    obj=dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def stamp(x):
    t=dt.datetime.fromisoformat(x)
    if not t.tzinfo:
        raise ValueError("naive timestamp")
    return t.timestamp()


def iso():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def dummy_origin(rid,record):
    """A committed-format toy fixture must be the exact source file in this Run."""
    path=Path(record["manifest"])
    rel=Path("sealaudit/fixture.json")
    specs={"Q09a":("sealaudit/probe.py","synthetic-control@Q09-v1","generated-only","none@Q09-v1"),
           "DINO81a-mock":("transfercheck/mock.py","synthetic","mock","none@D81a-mock")}
    spec=specs.get(record["tag"])
    if (not spec or record["script"]!=[spec[0]] or
            record["kind"]!="analysis" or record["gpus"] or path!=ROOT/rel):
        return False
    want="295468084a9a1a1a0d87ae12d399ea192bd7e8597ac949b9668c89bce42350b8"
    raw=ROOT/"runs"/rid
    fixture=raw/"source"/rel
    cfg=read(raw/"config.json")
    return (record["manifest_sha"]==want and record["receipts"]=={"fixture.json":want}
            and (cfg["tag"],cfg["dataset"],cfg["split"],cfg["model"])==(record["tag"],*spec[1:])
            and all(not p.is_symlink() and p.is_file() and digest(p)==want for p in (fixture,path,HERE/rel))
            and read(fixture)==dict(protocol="Q09-v1",scope="generated dummy packets only",count=4,bytes=32))


def legacy_text_origin(rid,record):
    """MG01 used a dummy registration file. Its actual questions live in the generator.

    Preserve the provenance warning for the historical receipt. This is deliberately
    narrower than a tag-based rule. New controls must have their own input manifest.
    """
    if rid!="20261227T061649Z-gpu39-fda613ea67494974859e4c737fb642ed":
        return False
    rel=Path("sealaudit/fixture.json")
    raw=ROOT/"runs"/rid
    src=raw/"source"
    want="295468084a9a1a1a0d87ae12d399ea192bd7e8597ac949b9668c89bce42350b8"
    cfg=read(raw/"config.json")
    return (record["tag"]=="MG01-gold" and record["script"]==["workorder/gold.py"]
            and record["kind"]=="inference" and record["parents"]==[] and
            record["gpus"]==["GPU-5884d538-1597-aa95-e2c8-70212d85d9ce"]
            and Path(record["manifest"])==ROOT/rel and record["manifest_sha"]==want
            and record["receipts"]=={rel.name:want}
            and all(p.is_file() and not p.is_symlink() and digest(p)==want for p in (ROOT/rel,src/rel,HERE/rel))
            and (cfg["tag"],cfg["dataset"],cfg["split"],cfg["model"])==
                ("MG01-gold","synthetic","mock","Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3")
            and digest(src/"workorder/gold.py")=="acecfe25d2cc763e890e65b7af208c95c42a57b39c5862047f9717f64928b1d3"
            and digest(raw/"summary.json")=="7fb72c3155ce4f08194f3b09588b59c98a41aa12fd7eefa9a9c275ba544b7efd"
            and digest(raw/"gold.csv")=="dc61d519a29aed63b8d0ed7d70e51d799cf50419082c0676935305aae8ca87d9")


def inventory(folder):
    # Never follow symlinks from a raw Run, including unlisted additions.
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"not a plain directory {folder}")
    paths={}
    for base,dirs,files in os.walk(folder,followlinks=False,onerror=raise_oserror):
        for name in dirs+files:
            path=Path(base)/name
            if path.is_symlink():
                raise ValueError(f"symlink {path}")
        for name in files:
            path=Path(base)/name
            if not path.is_file():
                raise ValueError(f"not regular {path}")
            a=path.stat()
            h=digest(path)
            b=path.stat()
            if (a.st_ino,a.st_size,a.st_mtime_ns)!=(b.st_ino,b.st_size,b.st_mtime_ns):
                raise ValueError(f"changed during read {path}")
            paths[str(path.relative_to(folder))]=(a.st_size,h)
    return paths


class Audit:
    def __init__(self):
        self.issues=[]
        self.index={}
        self.counts=Counter()
        self.generated={}
        self.setup={}
        self.edges={}
        self.uuids=defaultdict(list)
        self.failures=[]
        self.receipts=Counter()
        self.id=""

    def verify(self,ok,message,warning=False):
        if not ok:
            self.issues.append(dict(run=self.id,level="warning" if warning else "error",message=message))

    def run(self,rid,r,data):
        self.id=rid
        early="attempts" in r
        out=ROOT/("roles" if early else "runs")/rid
        check=self.verify
        check(r["run_id"]==rid and ID.fullmatch(rid) and r["experiment_id"]=="E001","identity")
        check(r["artifact_uri"]==str(out),"artifact_uri")
        files=inventory(out)
        check(data==files["run.json"],"registry and raw run.json bytes differ")
        check(read(out/"run.json")==r,"raw run.json JSON differs")
        self.counts["raw_files"]+=len(files)
        self.counts["raw_bytes"]+=sum(n for n,_ in files.values())
        key="evidence.json" if early else "artifacts.json"
        manifest=read(out/key)
        byte_key="bytes" if early else "size_bytes"
        entries={k:(v[byte_key],v["sha256"]) for k,v in manifest.items()}
        expected=set(entries)|{"run.json",key}
        if not early:
            src=read(out/"source.json")
            expected.update("source/"+name for name in src)
            for name,h in src.items():
                file="source/"+name
                check(file in files and files[file][1]==h,"snapshot hash "+name)
                self.counts["source_files"]+=1
                self.counts["source_bytes"]+=files[file][0]
        check(expected==files.keys(),f"inventory discrepancy {sorted(expected^set(files))[:10]}")
        for name,pair in entries.items():
            check(files.get(name)==pair,"artifact hash or size "+name)
            self.counts["evidence_items" if early else "artifact_items"]+=1
            self.counts["evidence_bytes" if early else "artifact_bytes"]+=pair[0]
            if r["status"]=="passed" and Path(name).name in ROLES:
                self.generated.setdefault((Path(name).name,pair[1]),[]).append(rid)
        anchors=set()
        for x in r["evidence"]:
            name=str(Path(x["uri"]).relative_to(out))
            check(x["retention"]=="key" and x["state"]=="available" and
                  files.get(name)==(x["size_bytes"],x["sha256"]),"evidence "+name)
            anchors.add(name)
            self.counts["anchors"]+=1
        check(key in anchors and len(anchors)==len(r["evidence"]),"evidence index")
        parents=r["parent_run_ids"]
        check(len(parents)==len(set(parents)) and rid not in parents,"duplicate or self parent")
        self.edges[rid]=parents
        self.index[rid]=dict(tag=r.get("tag",r.get("node")),status=r["status"],kind=r["kind"],
                             parents=parents,legacy=early,gpu_hours=r["gpu_hours"])
        if early:
            self.legacy(out,r,files)
        else:
            self.current(out,r,files,anchors)

    def legacy(self,d,r,files):
        check=self.verify
        info=read(d/"begin.json")
        check(info["run_id"]==self.id and info["node"]==r["node"],"role reservation")
        check("CPU" in r["hardware"] and r["gpu_hours"]==0,"legacy hardware")
        check((d/"git").read_text().strip()==r["git_commit"],"legacy code revision")
        last=Path(r["snapshot_uri"]).relative_to(d)
        key="config.json" if (d/"config.json").exists() else str(last/"extension.json")
        check(files[key][1]==r["config_hash"],"role config")
        if "config" in r:
            check(read(d/key)==r["config"],"inline config")
        tree=files[str(last.parent/"source.sha")][1]
        check(tree==r["working_tree_hash"] and r["evaluator_revision"].endswith(tree),"role snapshot")
        check(str(Path(r["samples"]).parent)==str(ROOT/"roles") and
              (Path(r["samples"]).name,r["sample_sha256"]) in self.generated,"role release")
        check(r["status"]=="passed" and r["attempts"][-1]["exit_code"]==0,"legacy terminal status")
        intervals=[]
        commands=[]
        for a in r["attempts"]:
            loc=Path(a["source_hashes"]).relative_to(d)
            name=loc.parent
            prefix="ref." if a["stage"].startswith("ref") else ""
            check(str(name/(prefix+"log")) in files and a["log"]==str(d/name/(prefix+"log")),"legacy log")
            for k,raw in (("command",prefix+"command"),("exit_code",prefix+"exit"),("start","start"),("end",prefix+"end")):
                check((d/name/raw).read_text().strip()==str(a[k]),"attempt mismatch "+str(name)+" "+k)
            src=set()
            for entry in (d/loc).read_text().splitlines():
                h,path=entry.split(None,1)
                key=str(Path(path).relative_to(d))
                check(files[key][1]==h,"legacy source "+key)
                src.add(Path(key).name)
                self.counts["legacy_source_entries"]+=1
            args=shlex.split(a["command"])
            limit=int(args[args.index("timeout")+3].removesuffix("s"))
            cmd=Path(args[args.index("-B")+1])
            check(cmd.name in src and cmd.parent.name=="roles" and "CUDA_VISIBLE_DEVICES=" in args,"legacy command")
            start,end=stamp(a["start"]),stamp(a["end"])
            check(0<=end-start<=limit<=r["acceptance"]["max_timeout_s"]<=1800,"legacy timeout")
            intervals.append((start,end))
            commands.append(a["command"])
            if a["exit_code"]:
                self.failures.append(dict(run=self.id,stage=a["stage"],reason=a["failure_reason"]))
        check(r["command"] in commands,"legacy primary command")
        span=intervals[-1][1]-intervals[0][0]
        check(0<=span<=1800,"legacy span")
        self.index[self.id].update(start=intervals[0][0],end=intervals[-1][1],gpus=[],
                                   attempts=len(intervals),span=span,wall_s=sum(b-a for a,b in intervals))

    def current(self,d,r,files,anchors):
        check=self.verify
        c=read(d/"config.json")
        a=read(d/"attempt.json")
        v=r["acceptance"]
        env=c["env"]
        meta=r["environment"]
        check(anchors==({"artifacts.json","summary.json","stdout.log"} & files.keys()) and
              "stdout.log" in anchors,"raw evidence anchors")
        check(v["summary_and_log"]==str(d/"artifacts.json"),"acceptance anchor")
        check(r["config_hash"]==files["config.json"][1],"config hash")
        for k,field in (("run_id","run_id"),("tag","tag"),("parent_run_ids","parent_run_ids"),
                        ("launch","command"),("git_commit","git_commit"),("split","split"),
                        ("model","model_revision"),("dataset","dataset_revision"),("source","working_tree_hash")):
            check(c[k]==r[field],"config field "+k)
        h=files["source.json"][1]
        check(c["source"]==h and r["evaluator_revision"]=="E001 source.json sha256:"+h,"source revision")
        check(r["snapshot_uri"]==str(d/"source") and c["cwd"]==str(HERE),"source paths")
        for k,h in c["setup"].items():
            if k not in ("pip-freeze.txt","weights.sha256"):
                check(False,"unknown setup key")
                continue
            if k not in self.setup:
                self.setup[k]=digest(ROOT/"setup"/k)
            check(meta[k]==h,"setup hash "+k)
            check(h==self.setup[k],"setup file has changed "+k,True)
        check(meta["freeze"]==str(ROOT/"setup/pip-freeze.txt"),"freeze path")
        args=shlex.split(r["command"])
        cut=args.index("--")
        opts,argv=args[:cut],args[cut+1:]
        def opt(k,default=None):
            return opts[opts.index(k)+1] if k in opts else default
        pa=[opts[i+1] for i,j in enumerate(opts) if j=="--parent"]
        check(opts[0]=="./run" and pa==r["parent_run_ids"] and opt("--tag")==r["tag"] and
              opt("--id",self.id)==self.id and opt("--split","ref/fit/dev")==c["split"] and
              opt("--model",c["model"])==c["model"] and opt("--dataset",c["dataset"])==c["dataset"],
              "launch options")
        script=str(Path("source")/argv[0])
        check(script in files and c["command"]==[meta["python"],"-B","-u",str(d/script),*argv[1:]],
              "command entry or argv")
        for k,value in {"IED_ROOT":str(ROOT),"IED_EXP":str(HERE),"IED_RUN":self.id,"IED_OUT":str(d)}.items():
            check(env[k]==value,"environment "+k)
        check(str(d/"source") in env["PYTHONPATH"].split(":"),"source PYTHONPATH")
        path=opt("--manifest-path",str(ROOT/"roles"/(opt("--manifest","manifest")+".jsonl")))
        # dispatch resolves alternate absolute paths before persisting config.
        path=os.path.normpath(path)
        sample=r["samples"]
        check(path==sample["manifest"]==c.get("manifest",path)==env.get("IED_MANIFEST",path)
              and sample["scope"]==str(d/"config.json") and c["manifest_sha256"]==sample["sha256"],
              "manifest paths or hash")
        bundle=c.get("role_receipts",{})
        if "role_receipts" in c:
            check(bundle.get(Path(path).name)==sample["sha256"],"manifest receipt")
        self.receipts[Path(path).name,sample["sha256"]]+=1
        self.index[self.id].update(manifest=path,receipts=bundle,manifest_sha=sample["sha256"])
        for k in ("wall_s","exit_code","reason"):
            check(v[k]==a[k],"attempt "+k)
        check(v["started"]==a["start"]==c["start"],"start")
        check(a["status"]==r["status"] and r["status"] in ("passed","failed","incomplete"),"attempt status")
        if r["status"]=="passed":
            check(a["exit_code"]==0 and not a["reason"] and "summary.json" in anchors,"passed status")
        else:
            check(a["exit_code"]!=0 or bool(a["reason"]),"nonpass reason or rc")
        start=stamp(a["start"])
        end=stamp(a["end"])
        wall=a["wall_s"]
        check(0<=wall<=v["atom_limit_s"]==c["hard_deadline_s"]==1800 and
              0<c["worker_stop_s"]<1800 and 0<=end-start<=1800,"atom limit")
        check(abs(end-start-wall)<1,"elapsed timestamp versus monotonic wall",True)
        metrics=read(d/"report-metrics.json") if "report-metrics.json" in files and r["status"]=="passed" else []
        check(metrics==r.get("metrics",[]),"published metrics")
        for m in metrics:
            src=m["source"].split("#")[0]
            check(src in files and math.isfinite(m["value"]),"metric source "+src)
        self.counts["published_metrics"]+=len(metrics)
        gpu=c["hardware"]
        check(r["hardware"]==dict(host="gpu39",**gpu),"hardware config")
        cpu="--cpu" in opts
        n=0 if cpu else int(opt("--gpu-count","1"))
        check(n in (0,1,2) and (n!=2 or r["kind"]=="evaluation"),"card count")
        check(opt("--kind","analysis" if cpu else "inference")==r["kind"],"kind")
        devs=gpu.get("devices",[] if cpu else [gpu])
        ids=[g["uuid"] for g in devs]
        check(len(ids)==len(set(ids))==n and ",".join(ids)==gpu["uuid"]==env["CUDA_VISIBLE_DEVICES"],"device UUIDs")
        check(env["IED_GPU"]==str(gpu.get("index",-1))==opt("--gpu",env["IED_GPU"]),"GPU index")
        check(math.isclose(r["gpu_hours"],n*wall/3600,abs_tol=1e-12),"GPU hours")
        for g in devs:
            check(UUID.fullmatch(g["uuid"]) and g["used_mib"]<64 and not g["util"] and
                  "2080 Ti" in g["name"],"device or prelaunch idle check")
            self.uuids[g["uuid"]].append((start,start+wall,self.id,g["index"]))
        raw_span=(d/"run.json").stat().st_mtime-start
        check(0<=raw_span<=1800,"raw registration mtime outside 1800s span",True)
        self.index[self.id].update(start=start,end=end,wall_s=wall,raw_span_s=raw_span,gpus=ids,attempts=1,
                                   script=argv,exit_code=a["exit_code"],role_receipts="role_receipts" in c)

    def graph(self,pending):
        tags=defaultdict(list)
        children=defaultdict(list)
        isolated=[]
        checked_mmad = False
        for rid,parents in self.edges.items():
            self.id=rid
            v=self.index[rid]
            tags[v["tag"]].append(rid)
            for p in parents:
                children[p].append(rid)
                self.verify(p in self.index,"missing parent "+p)
                if p in self.index and "end" in self.index[p] and "start" in v:
                    self.verify(self.index[p]["end"]<=v["start"]+.01,"parent ends after child start "+p,True)
            if "manifest" not in v:
                continue
            path=Path(v["manifest"])
            h=v["manifest_sha"]
            if path.parent==ROOT/"roles":
                self.verify((path.name,h) in self.generated,"primary receipt lacks role origin")
                for key,value in v["receipts"].items():
                    self.verify((key,value) in self.generated,"auxiliary receipt lacks role origin "+key)
            elif path==ROOT/"sealaudit"/"fixture.json":
                if legacy_text_origin(rid,v):
                    self.verify(False,"historical MG01-gold placeholder manifest, source-defined text controls (Q12a)",True)
                else:
                    self.verify(dummy_origin(rid,v),"synthetic fixture, input, or source mismatch")
            elif path==MMAD_PATH:
                if not checked_mmad:
                    self.verify(path.resolve()==MMAD_PATH and digest(path)==MMAD_SHA,"MMAD input bytes")
                    checked_mmad=True
                self.verify(h==MMAD_SHA and v["receipts"]=={path.name:h} and
                            read(ROOT/"runs"/rid/"config.json")["dataset"]==MMAD_RELEASE,
                            "MMAD revision or manifest receipt")
            else:
                origin=path.parent.name
                self.verify(path.parent.parent==ROOT/"runs" and origin in self.index and
                            self.index[origin]["status"]=="passed" and
                            read(path.parent/"artifacts.json")[path.name]["sha256"]==h,
                            "external manifest lacks raw origin")
        failed={}
        for rid,v in self.index.items():
            self.id=rid
            if not v["parents"] and not children[rid]:
                isolated.append(rid)
            if v["status"]!="passed":
                retry=DOCUMENTED.get(rid)
                if retry:
                    self.verify(retry in self.index and self.index[retry]["status"]=="passed" and
                                self.index[retry].get("script")==v.get("script") and
                                self.index[retry]["parents"]==v["parents"] and
                                all(x in (HERE/"results/stopping/REPORT.md").read_text() for x in [rid,retry]),
                                "documented U03 retry")
                passed=[]
                queue=list(children[rid])
                seen=set()
                while queue:
                    j=queue.pop()
                    if j in seen:
                        continue
                    seen.add(j)
                    if self.index[j]["status"]=="passed":
                        passed.append(j)
                    else:
                        queue.extend(children[j])
                underway=[r["run"] for r in pending if rid in r.get("parents",())]
                failed[rid]=dict(tag=v["tag"],status=v["status"],direct=children[rid],pending=underway,
                                 first_passed=passed,documented=retry)
                self.verify(bool(passed or retry or underway),"failure without linked passing follow-up",True)
        self.id="all"
        try:
            list(TopologicalSorter(self.edges).static_order())
        except CycleError:
            self.verify(False,"parent cycle")
        devices={}
        for uuid,calls in sorted(self.uuids.items()):
            indices={row[3] for row in calls}
            self.verify(len(indices)==1,"inconsistent GPU indices "+uuid)
            devices[uuid]=dict(indices=sorted(indices),runs=len(calls),seconds=sum(t-s for s,t,_,_ in calls))
            prev=None
            for row in sorted(calls):
                if prev:
                    self.verify(prev[1]<=row[0]+.001,f"GPU overlap {uuid} {prev[2]} {row[2]}")
                if not prev or row[1]>prev[1]:
                    prev=row
        vals=list(self.index.values())
        modern=[v for v in vals if not v["legacy"] and "wall_s" in v]
        legacy=[v for v in vals if v["legacy"] and "wall_s" in v]
        self.verify(len(vals)==len(modern)+len(legacy),"partial reconciliation")
        self.verify(len({x for d in devices.values() for x in d["indices"]})==len(devices),"GPU UUID/index mapping")
        repeats={k:l for k,l in tags.items() if len(l)>1}
        for k,ids in repeats.items():
            self.verify(sum(self.index[i]["status"]=="passed" for i in ids)<=1,"repeated success tag "+k,True)
        return dict(status=Counter(v["status"] for v in vals),kinds=Counter(v["kind"] for v in vals),
                    regular=len(modern),legacy=len(legacy),counts=self.counts,
                    receipts=[dict(name=k[0],sha256=k[1],runs=v) for k,v in sorted(self.receipts.items())],
                    regular_with_role_bundle=sum(v["role_receipts"] for v in modern),
                    regular_max_raw_span_s=max((v["raw_span_s"] for v in modern),default=0),
                    regular_wall_s=sum(v["wall_s"] for v in modern),
                    regular_max_s=max((v["wall_s"] for v in modern),default=0),
                    legacy_attempt_s=sum(v["wall_s"] for v in legacy),
                    legacy_max_span_s=max((v["span"] for v in legacy),default=0),
                    attempts=sum(v["attempts"] for v in modern+legacy),
                    devices=devices,card_counts=Counter(str(len(v["gpus"])) for v in modern+legacy),
                    gpu_hours=math.fsum(v["gpu_hours"] for v in vals),
                    failed_gpu_hours=math.fsum(v["gpu_hours"] for v in vals if v["status"]!="passed"),
                    roots=[i for i,p in self.edges.items() if not p],isolated=isolated,
                    edges=sum(map(len,self.edges.values())),leaves=sum(not children[i] for i in self.index),
                    repeated_tags=repeats,failed=failed,legacy_failed_stages=self.failures)


def raise_oserror(exc):
    raise exc


def unregistered():
    # Inventory only. No contents of ongoing outputs outside config metadata.
    result=[]
    for root in [ROOT/"roles",ROOT/"runs"]:
        for path in sorted(root.iterdir()):
            if not ID.fullmatch(path.name) or not path.is_dir() or (REG/(path.name+".json")).exists():
                continue
            rec=dict(run=path.name,location=root.name)
            cfg=path/"config.json"
            age=time.time()-path.stat().st_mtime
            if cfg.is_file() and not cfg.is_symlink():
                try:
                    v=read(cfg)
                    rec.update(tag=v["tag"],start=v["start"],parents=v["parent_run_ids"])
                    age=time.time()-stamp(v["start"])
                except (KeyError,OSError,ValueError):
                    pass
            rec["age_s"]=int(age)
            if (path/"run.json").is_file():
                state="raw_unregistered"
            elif (path/"attempt.json").is_file():
                state="terminal_not_registered"
            else:
                state="no_terminal"
            rec["state"]=state
            rec["overdue"]=age>1800
            result.append(rec)
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check",action="store_true",required=True)
    a.add_argument("--out",type=Path,help="New directory below E001 raw root/integrity/")
    a.add_argument("--scope",type=Path,help="registry.json from an earlier check")
    opts=a.parse_args()
    if opts.out:
        dest=opts.out.resolve()
        dest.relative_to(ROOT/"integrity")
        dest.mkdir(mode=0o700,exist_ok=False,parents=True)
    started=iso()
    elapsed=time.monotonic()
    cpu=time.process_time()
    audit=Audit()
    before={p.stem for p in REG.glob("*.json")}
    prior=read(opts.scope) if opts.scope else None
    registry={}
    for rid in sorted(prior if prior is not None else before):
        audit.id=rid
        try:
            if not ID.fullmatch(rid):
                raise ValueError("unexpected registry basename")
            path=REG/(rid+".json")
            if path.is_symlink():
                raise ValueError("registry is a symlink")
            data=path.read_bytes()
            entry=dict(bytes=len(data),sha256=sha256(data).hexdigest())
            registry[rid]=entry
            if prior is not None:
                audit.verify(prior[rid]==entry,"registry changed since scope")
            audit.run(rid,json.loads(data,object_pairs_hook=unique),(len(data),entry["sha256"]))
        except (OSError,KeyError,TypeError,AttributeError,IndexError,ValueError) as exc:
            audit.verify(False,type(exc).__name__+": "+str(exc))
    pending=unregistered()
    try:
        report=audit.graph(pending)
    except (OSError,KeyError,TypeError,AttributeError,IndexError,ValueError) as exc:
        report={}
        audit.verify(False,"graph "+type(exc).__name__+": "+str(exc))
    after={p.stem for p in REG.glob("*.json")}
    audit.id="all"
    audit.verify(not before-after,"registration removed during audit")
    audit.verify(not any(r["overdue"] for r in pending),"overdue unregistered raw directory")
    errors=sum(i["level"]=="error" for i in audit.issues)
    script=Path(__file__).resolve()
    report.update(start=started,end=iso(),script_sha256=digest(script),script=str(script),
                  command=sys.argv,registered=len(registry),scope_omitted=len(before-set(registry)),
                  registered_during=sorted(after-before),pending=pending,
                  errors=errors,warnings=len(audit.issues)-errors,issues=audit.issues,
                  wall_s=time.monotonic()-elapsed,cpu_s=time.process_time()-cpu)
    if opts.out:
        for key,obj in [("registry",registry),("audit",report),("records",audit.index)]:
            (dest/(key+".json")).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
        (dest/"reconcile.py").write_bytes(script.read_bytes())
        (dest/"sha256.txt").write_text("".join(digest(p)+"  "+p.name+"\n" for p in sorted(dest.iterdir())))
    print(json.dumps({k:report[k] for k in ("start","end","registered","status","counts","gpu_hours",
                                           "attempts","wall_s","cpu_s","errors","warnings") if k in report}))
    for item in audit.issues[:10]:
        print(item)
    if errors:
        sys.exit(1)


if __name__=="__main__":
    main()
