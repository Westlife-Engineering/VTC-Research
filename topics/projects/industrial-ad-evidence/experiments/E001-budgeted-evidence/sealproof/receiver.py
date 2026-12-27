"""D65b. Minimal standalone command handler for raw RGB messages under -I."""
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and Path.cwd()==BASE
    assert not {"IED_ROOT","IED_EXP","IED_MANIFEST","PYTHONPATH","IED_RUN"} & set(os.environ)
    # Local sealed modules take precedence over the dependency site.
    sys.path[:0]=[str(BASE),str(Path.home()/"vtc-envs/e008-train/site")]
    CHANNEL=os.fdopen(os.dup(1),"wb",buffering=0)
    os.dup2(2,1)

import hashlib
import json
import math
import re
import time
from PIL import Image
import torch
from layers import require,stable,sha,observe,timed
from device import Predictor,ARMS


def stamp_file(filename):
    h=hashlib.sha256()
    with filename.open("rb") as f:
        for block in iter(lambda:f.read(2097152),b""):
            h.update(block)
    return h.hexdigest()


def module_snapshot():
    """Record actual origins, including shared objects visible in the process map."""
    origins={}
    objects=set()
    missing=set()
    with open("/proc/self/maps") as f:
        for row in f:
            parts=row.strip().split(maxsplit=5)
            if len(parts)==6 and parts[-1].startswith("/") and ".so" in parts[-1]:
                name=parts[-1]
                if name.endswith(" (deleted)"):
                    missing.add(Path(name).name)
                else:
                    objects.add(str(Path(name).resolve()))
    def identity(raw):
        p=Path(raw).resolve()
        if p.is_relative_to(BASE):
            return "@/"+str(p.relative_to(BASE))
        require("/vtc-runs/" not in str(p) and "VTC-Research-" not in str(p),"project import")
        return str(p)
    for name,mod in tuple(sys.modules.items()):
        origin=vars(mod).get("__file__") if isinstance(mod,type(sys)) else None
        if not isinstance(origin,str) or origin.startswith("<"):
            continue
        p=Path(origin).resolve()
        if p.is_file():
            origins[name]=identity(p)
            objects.add(str(p))
        else:
            missing.add(name)
    for name in ("__main__","device","layers","fastpixels","fastpixels.coeff","fastpixels.runtime"):
        require(origins[name].startswith("@/"),"nonlocal predictor source")
    files={identity(p):stamp_file(Path(p)) for p in sorted(objects)}
    return dict(interpreter=identity(sys.executable),binary=stamp_file(Path(sys.executable)),
        python=sys.version,origins=origins,files=files,unresolved=sorted(missing),
        roots=[identity(p) for p in sys.path],flags=list(sys.flags),
        device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
        tf32=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32,
        algorithms=torch.are_deterministic_algorithms_enabled(),torch=torch.__version__,
        cuda=torch.version.cuda,cpu_threads=torch.get_num_threads())


def write(obj):
    msg=stable(obj)+b"\n"
    require(len(msg)<65000,"response too long")
    require(CHANNEL.write(msg)==len(msg),"short response")


def incoming():
    line=sys.stdin.buffer.readline(4096)
    require(line.endswith(b"\n"),"command truncated")
    data=json.loads(line)
    require(type(data) is dict and stable(data)+b"\n"==line,"canonical command")
    return data


def receive(net):
    buffered=[]
    ready=False
    seen=set()
    n=0
    while True:
        require(time.monotonic()<float(os.environ["IED_STOP_AT"]),"time limit")
        cmd=incoming()
        if cmd=={"op":"finish"}:
            require(ready and not buffered,"incomplete setup")
            return n
        op=cmd["op"]
        token=cmd["nonce"]
        require(re.fullmatch(r"[a-f0-9]{64}",token) and token not in seen,"nonce")
        seen.add(token)
        if op in ("sample","support"):
            require(set(cmd)=={"op","nonce"},"setup arguments")
        else:
            require(op=="query" and set(cmd)=={"op","nonce","arm","dense","rule"},"request keys")
            require(cmd["arm"] in ARMS and type(cmd["dense"]) is bool,"request type")
            rule=cmd["rule"]
            require(set(rule)=={"mean","sd","cut","strict"} and rule["sd"]>1.e-8,"rule")
            for k,v in rule.items():
                require(k=="strict" and v is None or type(v) is float and math.isfinite(v),"nonfinite rule")
        raw=sys.stdin.buffer.read(3145728)
        require(len(raw)==3145728,"image length")
        image=Image.frombytes("RGB",(1024,1024),raw)
        observed=sha(image.tobytes())
        require(observed==sha(raw),"RGB decode")
        if op=="support":
            ready=False
            buffered.append(image)
            result=None
            if len(buffered)==8:
                result=net.support(buffered)
                buffered=[]
                ready=True
        else:
            require(ready and not buffered,"bank not ready")
            if op=="sample":
                scores,latency=timed(lambda:net.sample(image))
                result=dict(scores=scores,latency=latency)
            else:
                result=net.query(image,cmd["arm"],cmd["dense"],cmd["rule"])
        body=dict(nonce=token,command=sha(stable(cmd)),received=observed,result=result)
        write(dict(**body,binding=sha(stable(body))))
        n+=1


@torch.inference_mode()
def main():
    with observe():
        net=Predictor()
        write(dict(ready=net.startup,head=stamp_file(BASE/"head.npz")))
        n=receive(net)
        manifest=stable(module_snapshot())+b"\n"
        with (BASE/"runtime.json").open("xb") as f:
            f.write(manifest)
    write(dict(closed=True,count=n,runtime=sha(manifest)))


if __name__=="__main__":
    main()
