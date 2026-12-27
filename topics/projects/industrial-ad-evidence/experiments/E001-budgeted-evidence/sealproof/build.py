"""D65b1. Derive a minimal standalone predictor and bind the private event plan."""
import ast
from pathlib import Path
import shutil
import subprocess as sp
from blind.guard import stable,digest,dump,parent,require
from common import OUT,save
from scorecard import parents,read
from sealproof.custody import verified
from sealproof.events import ARMS,MODES,plan
from sealstage.rules import ASSET,binary,trusted

SRC=Path(__file__).resolve().parents[1]
FILES={
    "common.py":"sha",
    "blind/guard.py":"require stable",
    "smalltower/assets.py":"REPO REV ROOT PIN verify",
    "smalltower/encoder.py":"TAPS Small",
    "accelerated/static.py":"Capture",
    "accelerated/bench.py":"stamp timed",
    "smalltower/stream.py":"Program request",
    "smalltower/service.py":"TILES upload",
    "smalltower/bounds.py":"MARGIN",
    "smalltower/search.py":"order Bank",
    "smalltower/peaks.py":"raster PeakBank",
    "mapfusion/subpixel.py":"SUB move",
    "subpatch/online.py":"DELTA neighborhoods grid local",
    "subpatch/features.py":"COORDS quantize average",
    "subpatch/service.py":"local_features",
    "reviewpath/live.py":"style",
    "reexpand/core.py":"apply",
    "timing.py":"profile_host observe",
}
DIRECT={"fastpixels/"+k:"fastpixels/"+k for k in ("__init__.py","runtime.py","coeff.py")}
DIRECT.update({"sealproof/device.py":"device.py","sealproof/receiver.py":"receiver.py"})
TRUSTED=("sealproof/build.py","sealproof/events.py","sealproof/custody.py","sealproof/session.py",
         "roles/data.py","sealstage/rules.py","scorecard.py","common.py","blind/guard.py")
CPP="reviewpath/pixels.cpp"
INTRO='''"""Standalone definitions selected in source order by the sealed build."""
import contextlib,hashlib,json,os,threading,time
import subprocess as sp
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoImageProcessor,Dinov2Model
from fastpixels import resize

def read(name):
    assert name=="asset.json"
    return json.loads(Path(__file__).with_name(name).read_bytes())

def save(name,data):
    assert name=="occupancy.json"
    with Path(name).open("xb") as f:
        f.write(stable(data)+b"\\n")
'''


def selected():
    output=[INTRO]
    for rel,choice in FILES.items():
        tree=ast.parse((SRC/rel).read_bytes(),filename=rel)
        seen=[]
        for node in tree.body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)):
                name=node.name
            elif isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id
            else:
                continue
            if name in choice.split():
                output.append(ast.unparse(node))
                seen.append(name)
        require(seen==choice.split(),"symbol order "+rel+str(seen))
    raw=("\n\n".join(output)+"\n").encode()
    compile(raw,"layers.py","exec")
    return raw


def index(folder):
    return {p.relative_to(folder).as_posix():digest(p.read_bytes()) for p in sorted(folder.rglob("*")) if p.is_file()}


def compile_bundle(target,head):
    target.mkdir()
    for rel,name in DIRECT.items():
        out=target/name
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(SRC/rel,out)
    (target/"layers.py").write_bytes(selected())
    asset=binary(parent(ASSET,"DINO1-assets"),"summary.json")
    shutil.copyfile(asset,target/"asset.json")
    packed=binary(trusted(head,"DINO54a-head"),"head.npz")
    require(digest(packed.read_bytes())==read(head)["pack"],"head archive")
    shutil.copyfile(packed,target/"head.npz")
    args=["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",str(SRC/CPP),"-o",str(target/"pixels.so")]
    sp.run(args,check=True)
    meta=dict(compiler=sp.check_output(["g++","--version"],text=True).splitlines()[0],args=args,
              source=digest((SRC/CPP).read_bytes()),gcc=digest(Path(shutil.which("g++")).resolve().read_bytes()))
    allowed={"__future__","os","sys","contextlib","hashlib","json","math","re","threading","time","subprocess",
             "base64","ctypes","pathlib","functools","numpy","PIL","torch","transformers","triton","device","layers","fastpixels"}
    for path in target.rglob("*.py"):
        code=path.read_bytes()
        compile(code,str(path),"exec")
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Import):
                require(all(x.name.split(".")[0] in allowed for x in node.names),"import path")
            elif isinstance(node,ast.ImportFrom):
                require(not node.level and node.module.split(".")[0] in allowed,"from path")
    return meta


def main():
    export,check,head,asset=parents()[:4]
    require(asset==ASSET,"asset id")
    chain,panel,rgb=verified(export,check)
    all_plans={k:plan(panel,k) for k in MODES}
    require({k:len(v) for k,v in all_plans.items()}=={"live":3552,"dense":1854,"probe":146},"lengths")
    setup=compile_bundle(OUT/"bundle",head)
    plan_hash=dump(OUT/"plans.json",all_plans)
    contract=dict(version="D65b/1",export=export,check=check,head=head,asset=asset,arms=ARMS,
          panel=chain[1]["panel.json"]["sha256"],rgb=chain[1]["private/rgb.json"]["sha256"],
          source={p:digest((SRC/p).read_bytes()) for p in sorted(set(FILES)|set(DIRECT)|set(TRUSTED)|{CPP})},
          package=index(OUT/"bundle"),compiler=setup,plans=plan_hash,
          method="B11. 8 references. 16 scale. ceil(.95*n) and ceil(.95*(n+1)), strict >, missing above n. "
                 "B3 aligned novelty, top 392, sorted compact order. VH average of six development predictions.",
          interpretation="Development rehearsal only. Trusted same-account process. No hostile-code isolation.")
    h=dump(OUT/"contract.json",contract)
    save("summary.json",dict(contract=h,files=len(contract["package"]),steps={k:len(v) for k,v in all_plans.items()},
                  batch_count=len(panel),tickets=len(rgb),origin=export,check=check,head=head,compiler=setup))


if __name__=="__main__":
    main()
