"""D65b2/3. Trusted host. The worker receives no path, ticket, cohort, role split or truth."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from blind.guard import require,stable,digest,fetch,dump
from common import OUT,expired,save
from roles.data import load_rgb
from scorecard import parents,read
from sealproof.build import SRC,TRUSTED
from sealproof.custody import verified,verify_stream
from sealproof.events import MODES,command,setting,plan
from sealstage.rules import binary,trusted

ENV=("PATH","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","OPENBLAS_NUM_THREADS",
     "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","TOKENIZERS_PARALLELISM","NVIDIA_TF32_OVERRIDE",
     "IED_STOP_AT","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","PYTHONDONTWRITEBYTECODE","PYTHONNOUSERSITE")
WORK=OUT/"actor"


def inputs(build,export,check,mode):
    source=trusted(build,"DINO65b1-build")
    contract=fetch(source,"contract.json")
    h=source[1]["contract.json"]["sha256"]
    chain,panel,rgb=verified(export,check)
    require((contract["export"],contract["check"])==(export,check),"export chain")
    require(contract["panel"]==chain[1]["panel.json"]["sha256"] and
            contract["rgb"]==chain[1]["private/rgb.json"]["sha256"],"panel lock")
    require(read(build)["contract"]==h and contract["plans"]==source[1]["plans.json"]["sha256"],"plan lock")
    for name in TRUSTED:
        require(digest((SRC/name).read_bytes())==contract["source"][name],"changed host "+name)
    rows=plan(panel,mode)
    require(stable(fetch(source,"plans.json")[mode])==stable(rows),"plan replay")
    return source,contract,h,chain,panel,rgb,rows


def install(source,contract):
    WORK.mkdir()
    for rel,signature in contract["package"].items():
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts,"package path")
        path=WORK/rel
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(binary(source,"bundle/"+rel),path)
        path.chmod(0o400)
        require(digest(path.read_bytes())==signature,"package lock")


def answer(proc):
    data=proc.stdout.readline(65000)
    require(data.endswith(b"\n"),"missing response")
    obj=json.loads(data)
    require(stable(obj)+b"\n"==data,"noncanonical response")
    return obj


def bound(cmd,reply,want):
    require(type(reply) is dict and set(reply)=={"binding","command","nonce","received","result"},"reply keys")
    require(reply["nonce"]==cmd["nonce"] and reply["command"]==digest(stable(cmd)),"command binding")
    require(reply["received"]==want,"input binding")
    require(digest(stable({k:v for k,v in reply.items() if k!="binding"}))==reply["binding"],"result binding")


def run_worker(proc,run,mode,paths,h,panel,rgb,rows,journal):
    batches={b["batch"]:b for b in panel}
    current=None
    settings={}
    receipts=[]
    timings={}
    for j,item in enumerate(rows):
        expired()
        b,phase,arm,q=item
        if b!=current:
            current=b
            samples={}
            timings[b]=[]
            print("batch",len(timings),"at",j,flush=True)
        if arm!="all" and b not in settings:
            settings[b]=setting(batches[b],samples)
        cmd=command(mode,run,h,j,item,None if arm=="all" else settings[b][arm])
        record=paths[q]
        require(record["id"]==q and set(record)=={"id","path","width","height","file_sha256","rgb_sha256","rgb_schema"},"route")
        raw=load_rgb(record).tobytes()
        sent=digest(raw)
        require(sent==rgb[q] and len(raw)==3145728,"sender RGB")
        t=time.perf_counter_ns()
        proc.stdin.write(stable(cmd)+b"\n")
        proc.stdin.write(raw)
        proc.stdin.flush()
        reply=answer(proc)
        elapsed=(time.perf_counter_ns()-t)*1.e-6
        bound(cmd,reply,sent)
        r=dict(batch=b,phase=phase,arm=arm,ticket=q,ordinal=j,sent=sent,received=reply["received"])
        receipts.append(r)
        obj=dict(input=r,action=cmd,response=reply,roundtrip_ms=elapsed)
        journal.write(stable(obj)+b"\n")
        if phase=="sample":
            scores=reply["result"]["scores"]
            require(stable(samples.setdefault(q,scores))==stable(scores),"padding disagreement")
        timings[b].append(elapsed)
    verify_stream(panel,rgb,rows,receipts)
    dump(OUT/"settings.json",settings)
    return {k:sum(v) for k,v in timings.items()}


def main():
    mode=sys.argv[1]
    require(mode in MODES,"session mode")
    build,export,check=parents()[:3]
    source,contract,h,chain,panel,rgb,rows=inputs(build,export,check,mode)
    paths=fetch(chain,"private/routes.json")
    require(set(paths)==set(rgb),"route set")
    if mode!="probe":
        pilot=parents()[3]
        proof=trusted(pilot,"DINO65b2-probe")
        require(read(pilot)["contract"]==h and read(pilot)["mode"]=="probe","pilot binding")
        binary(proof,"actor/runtime.json")
    install(source,contract)
    env={k:os.environ[k] for k in ENV if k in os.environ}
    launch=[sys.executable,"-I","-u","-B",str(WORK/"receiver.py")]
    public={k:v for k,v in env.items() if k not in ("IED_STOP_AT","CUDA_VISIBLE_DEVICES")}
    dump(OUT/"launch.json",dict(flags=launch[1:-1],entry="receiver.py",environment=public))
    with sp.Popen(launch,cwd=WORK,env=env,close_fds=True,stdin=sp.PIPE,stdout=sp.PIPE) as proc:
        try:
            init=answer(proc)
            require(init["head"]==contract["package"]["head.npz"],"wrong head")
            dump(OUT/"init.json",init)
            with (OUT/"journal.jsonl").open("xb") as log:
                times=run_worker(proc,os.environ["IED_RUN"],mode,paths,h,panel,rgb,rows,log)
            proc.stdin.write(stable(dict(op="finish"))+b"\n")
            proc.stdin.close()
            last=answer(proc)
            require(proc.wait(timeout=60)==0 and proc.stdout.read(1)==b"","abnormal exit or trailing output")
        finally:
            if proc.poll() is None:
                proc.kill()
    v=digest((WORK/"runtime.json").read_bytes())
    require(stable(last)==stable(dict(closed=True,count=len(rows),runtime=v)),"close binding")
    require({p.relative_to(WORK).as_posix() for p in WORK.rglob("*") if p.is_file()}==
            set(contract["package"])|{"occupancy.json","runtime.json"},"unexpected working file")
    for rel,key in contract["package"].items():
        require(digest((WORK/rel).read_bytes())==key,"material changed")
    shutil.copyfile(WORK/"occupancy.json",OUT/"occupancy.json")
    save("summary.json",dict(build=build,export=export,check=check,mode=mode,count=len(rows),contract=h,
         runtime=v,journal=digest((OUT/"journal.jsonl").read_bytes()),roundtrip_ms=times,
         timing="Internal synchronized host RGB to CPU decision and required positive pixel IDs. "
                "Transport and trusted checks outside measurement, per request roundtrip also logged.",
         scope="Development rehearsal. Not an independent confirmation or hostile-code barrier."))


if __name__=="__main__":
    main()
