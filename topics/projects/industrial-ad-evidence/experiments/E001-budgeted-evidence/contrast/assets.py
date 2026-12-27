"""M01. Verify local locked checkpoints and ask whether the two vision towers differ."""
import hashlib
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from common import expired,save
from scorecard import table

MODEL_ROOT=Path.home()/"vtc-assets/models-by-rev/Qwen"
REVISIONS={"3B":"66285546d2b821cf421d4f5eb2576359d3770cd3","7B":"cc594898137f460bfe9f0759e9844b3ce807cfb5"}


def directory(size):
    return MODEL_ROOT/f"Qwen2.5-VL-{size}-Instruct@{REVISIONS[size][:12]}"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for s in iter(lambda:f.read(4<<20),b""):
            h.update(s)
    return h.hexdigest()


def tensor(folder,index,key):
    with safe_open(str(folder/index[key]),framework="pt",device="cpu") as f:
        return f.get_tensor(key)


def lock():
    return Path(os.environ["IED_EXP"]).parents[2]/"industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json"


def main():
    files={}; idx={}; base=lock(); source=json.loads(base.read_bytes())
    for name,rev in REVISIONS.items():
        row=source["models"][name]
        assert rev==row["revision"]
        d=directory(name)
        fileinfo={}
        for file,spec in row["files"].items():
            expired()
            path=d/file
            size=path.stat().st_size
            actual=digest(path)
            print(name,file,size,actual==spec["sha256"])
            assert size==spec["bytes"] and actual==spec["sha256"],(name,file,actual)
            fileinfo[file]=dict(bytes=size,sha256=actual,mtime=path.stat().st_mtime_ns)
        files[name]=fileinfo
        idx[name]=json.loads((d/"model.safetensors.index.json").read_bytes())["weight_map"]
        assert len(idx[name])==row["tensor_count"]
        save("verified.json",dict(files=files,lock=digest(base),revisions=REVISIONS))
    names={k for k in idx["3B"] if k.startswith("visual.")}
    assert names=={k for k in idx["7B"] if k.startswith("visual.")}
    diff=[]
    for k in sorted(names):
        expired()
        a,b=[tensor(directory(n),idx[n],k) for n in ("3B","7B")]
        same_shape=a.shape==b.shape
        row=dict(key=k,shape3=str(list(a.shape)),shape7=str(list(b.shape)),same_shape=same_shape,
                 dtype3=str(a.dtype),dtype7=str(b.dtype),equal=(same_shape and torch.equal(a,b)))
        if same_shape:
            delta=a.float()-b.float()
            row.update(n=a.numel(),changed=int(torch.count_nonzero(delta)),
                       max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/a.float().norm().clamp_min(1e-12)))
        diff.append(row)
    table("tower.csv",diff)
    q=[r for r in diff if not r["key"].startswith("visual.merger.")]
    save("summary.json",dict(files={n:len(d) for n,d in files.items()},tensors=len(diff),
                              tower=len(q),tower_equal=sum(r["equal"] for r in q),
                              changed_elements=sum(r["changed"] for r in q),tower_elements=sum(r["n"] for r in q),
                              merger_equal=sum(r["equal"] for r in diff if r not in q),
                              preproc_equal=files["3B"]["preprocessor_config.json"]["sha256"]==files["7B"]["preprocessor_config.json"]["sha256"]))


if __name__=="__main__":
    main()
