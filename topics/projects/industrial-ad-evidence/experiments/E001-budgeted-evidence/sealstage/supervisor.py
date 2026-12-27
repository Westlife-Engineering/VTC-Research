"""DINO54c/d. Trusted host, separate CUDA process. Never relay source ids/roles/labels."""
from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from common import OUT,expired,save,sha
from blind.guard import parent,require,stable,dump,fetch
from roles.data import load_rgb
from scorecard import parents,read
from sealstage.rules import ASSET,ARMS,binary,panel_for,trusted

WORK=OUT/"actor"
COMMAND=Path(__file__).with_name("actor.py")
ALLOWED=("PATH","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","TOKENIZERS_PARALLELISM","NVIDIA_TF32_OVERRIDE",
    "IED_STOP_AT","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","PYTHONDONTWRITEBYTECODE","PYTHONNOUSERSITE")


def setup(head):
    a=parent(ASSET,"DINO1-assets")
    d=WORK/"public"/"runs"/ASSET
    d.mkdir(parents=True)
    for k in ("run.json","artifacts.json","summary.json"):
        src=binary(a,k) if k=="summary.json" else a[0]/k
        shutil.copyfile(src,d/k)
    chain=trusted(head,"DINO54a-head")
    w=binary(chain,"head.npz")
    require(sha(w.read_bytes())==read(head)["pack"],"estimator receipt")
    shutil.copyfile(w,WORK/"head.npz")
    return sha(w.read_bytes())


def answer(proc):
    data=proc.stdout.readline(65000)
    require(data.endswith(b"\n"),"actor response missing or overlong")
    o=json.loads(data)
    require(stable(o)+b"\n"==data,"actor canonical response")
    return o


@contextmanager
def start(headsha):
    env={k:os.environ[k] for k in ALLOWED if k in os.environ}
    env.update(IED_OUT=str(WORK),IED_ROOT=str(WORK/"public"))
    with subprocess.Popen([sys.executable,"-I","-u","-B",str(COMMAND)],cwd=WORK,env=env,close_fds=True,
             stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            report=answer(proc)
            require(report["head"]==headsha,"actor model")
            save("runtime.json",report)
            yield proc
            proc.stdin.write(stable({"finish":True})+b"\n")
            proc.stdin.close()
            require(answer(proc)==dict(closed=True),"close acknowledgement")
            require(proc.wait(timeout=45)==0 and proc.stdout.read(1)==b"","actor exit")
        finally:
            if proc.poll() is None:
                proc.kill()
    shutil.copyfile(WORK/"occupancy.json",OUT/"occupancy.json")


def cycle(index,ids,mode):
    if mode=="dense":
        for k in ARMS:
            for i in reversed(range(len(ids))):
                yield "dense",k,ids[i]
        return
    for phase in ("warm","forward","reverse"):
        order=list(range(len(ids)))
        if phase=="warm":
            order=order[:10]
        if phase=="reverse":
            order.reverse()
        for i in order:
            arms=ARMS if (i+index)%2==0 else ARMS[::-1]
            if phase=="reverse":
                arms=arms[::-1]
            for k in arms:
                yield phase,k,ids[i]


def bench(proc,paths,batch,j,mode,outputs):
    def payload(uid):
        expired()
        r=paths[uid]
        require(r["id"]==uid and set(r)=={"id","path","width","height","file_sha256","rgb_sha256","rgb_schema"},"routing fields")
        return load_rgb(r).tobytes()
    proc.stdin.write(stable({"start":len(batch["donors"])})+b"\n")
    for uid in batch["ref"]+batch["train"]+batch["donors"]:
        proc.stdin.write(payload(uid))
    proc.stdin.flush()
    init=answer(proc)
    ids=batch["dev"][:10] if mode=="probe" else batch["dev"]
    events=[]
    seen={}
    for phase,k,uid in cycle(j,ids,mode):
        raw=payload(uid)
        proc.stdin.write(stable(dict(arm=k,dense=phase=="dense"))+b"\n")
        proc.stdin.write(raw)
        proc.stdin.flush()
        reply=answer(proc)
        pixels=reply.pop("ordered")
        code=None
        if pixels is not None:
            blob=base64.b64decode(pixels,validate=True)
            a=np.frombuffer(blob,dtype="<i4")
            require(a.shape==(2048,) and a.min()>=0 and a.max()<1024**2 and len(set(a))==2048,"bad delivery")
            code=sha(blob)
            outputs.setdefault(code,a)
        reply["pixels"]=code
        pred={name:v for name,v in reply.items() if name!="latency"}
        require(seen.setdefault((k,uid),pred)==pred,"repeated request changed")
        events.append(dict(phase=phase,arm=k,ticket=uid,**reply))
    require(len(seen)==len(ids)*2,"coverage")
    print(j,len(ids),len(events),len(outputs),flush=True)
    return dict(batch=batch["batch"],init=init,events=events)


def main():
    mode=sys.argv[1]
    require(mode in ("probe","live","dense"),"schedule")
    source,head,asset=parents()[:3]
    require(asset==ASSET,"encoder id")
    manifest,panel=panel_for(source)
    paths=fetch(manifest,"private/routes.json")
    require(set(paths)=={v for b in panel for k in ("ref","train","donors","dev") for v in b[k]},"all routes")
    headsha=setup(head)
    link=None
    if mode=="dense":
        live=trusted(parents()[3],"DINO54c-live")
        link=live[1]["seal.json"]["sha256"]
    outputs={}
    groups=[]
    with start(headsha) as proc:
        for j,batch in enumerate(panel[:1] if mode=="probe" else panel):
            groups.append(bench(proc,paths,batch,j,mode,outputs))
    codes=sorted(outputs)
    matrix=np.stack([outputs[k] for k in codes]) if codes else np.empty((0,2048),dtype="<i4")
    np.save(OUT/"pixels.npy",matrix)
    (OUT/"pixels.npy").chmod(0o400)
    actor=sha(COMMAND.read_bytes())
    wrapper=sha(Path(__file__).read_bytes())
    obj=dict(mode=mode,panel=manifest[1]["panel.json"]["sha256"],model=headsha,asset=ASSET,actor=actor,
             wrapper=wrapper,labels_read=False,live=link,batches=groups,digests=codes,pixels=sha((OUT/"pixels.npy").read_bytes()))
    sealed=dump(OUT/"seal.json",obj)
    save("summary.json",dict(source=source,asset=ASSET,head=head,headsha=headsha,mode=mode,seal=sealed,live=link,
        events=sum(len(b["events"]) for b in groups),outputs=len(codes),batch=1,warm=10 if mode!="dense" else 0,
        actor=actor,wrapper=wrapper,boundary="PIL RGB through synchronized host alarm and 2048 pixels on positive. Excludes IPC and hashing.",
        limits="Same account. Process separation, allowlisted environment and tickets do not supply OS-level isolation."))


if __name__=="__main__":
    main()
