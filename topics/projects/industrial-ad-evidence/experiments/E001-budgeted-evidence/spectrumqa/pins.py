"""OP00: rehash both revisions, pin the executable subset of Fourier-Compressor."""
import hashlib
import json
import os
from pathlib import Path
import sys

from common import OUT, expired, sha, save
from multitask.panel import panel
from scorecard import parents, read

LOCK = "0891b0b28432285fc9a8661585ae45c4032bcf6554889204f0a00ea9d87d6e36"
SITE = Path.home()/"vtc-envs/fourier-llava/env/lib/python3.10/site-packages"
COMMIT = "3e30ffa8dd24fde54f1326cacf217529344f6a16"
NAMES = dict(base="training_base", adapted="official_fourier_reference")
PANEL = "20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907"
MF = "20261227T062201Z-gpu39-3623649b98db4c90b194de89428bb8bb"


def metadata(path):
    s=path.stat()
    return [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_dev,s.st_ino]


def blob(x):
    return hashlib.sha1(f"blob {len(x)}\0".encode()+x).hexdigest()


def verify(deep):
    path=Path(os.environ["IED_EXP"]).parents[2]/"fourier-backbone-landscape/experiments/E008-qwen25vl-3b-fourier-finetune/models.lock.json"
    assert sha(path.read_bytes())==LOCK
    lock=json.loads(path.read_bytes())
    upstream=lock["upstream"]["fourier_compressor"]
    url=json.loads((SITE/"fourier_compressor-0.1.0.dist-info/direct_url.json").read_bytes())
    assert url["vcs_info"]["commit_id"]==upstream["commit"]==COMMIT
    src={}
    for k,h in upstream["git_blob_sha1"].items():
        if k.startswith("fourier_compressor/") and k.endswith(".py"):
            data=(SITE/k).read_bytes()
            assert blob(data)==h
            src[k]=sha(data)
    assert len(src)==8
    for k,h in [("fourier_compressor/__init__.py","aac74e3931c96034675ac7dfaeefa123df9ce2a29fc69dbb634c7f6148bb5657"),
                ("fourier_compressor/integrations/__init__.py",sha(b""))]:
        assert sha((SITE/k).read_bytes())==h
        src[k]=h
    models={}
    for arm,key in NAMES.items():
        obj=lock["models"][key]
        root=Path(obj["gpu39_path"]).expanduser()
        meta={}
        for k,n in obj["file_sizes_bytes"].items():
            expired()
            p=root/k
            st=metadata(p)
            assert n==st[0] and not p.is_symlink()
            if k in obj["lfs_sha256"]:
                digest=obj["lfs_sha256"][k]
                if deep:
                    print("rehash",arm,k,flush=True)
                    m=hashlib.sha256()
                    with p.open("rb") as f:
                        for chunk in iter(lambda:f.read(4<<20),b""):
                            m.update(chunk)
                    assert m.hexdigest()==digest
            else:
                data=p.read_bytes()
                assert blob(data)==obj["git_blob_sha1"][k]
                digest=sha(data)
            assert st==metadata(p)
            meta[k]=dict(sha256=digest,stat=st)
        assert all(p.name in meta or p.name in {".gitattributes","README.md","LICENSE"} for p in root.iterdir())
        assert sum(s["stat"][0] for s in meta.values())==obj["total_bytes"]
        models[arm]=dict(model=obj["repo"]+"@"+obj["revision"],path=str(root),files=meta)
    return dict(models=models,lock=LOCK,source=src,commit=COMMIT,url=url)


def validated(run,arm):
    pins=verify(False)
    assert pins==read(run)["validated"]
    model=pins["models"][arm]
    assert model["model"]==json.loads((OUT/"config.json").read_bytes())["model"]
    from fourier_compressor.integrations.qwen_vl.qwen2_5 import apply_to_qwen2_5_vl
    from fourier_compressor.integrations.qwen_vl.helpers import compress_one_image
    for name,module in tuple(sys.modules.items()):
        if name.split(".")[0]=="fourier_compressor":
            p=Path(module.__file__).resolve()
            assert pins["source"][str(p.relative_to(SITE))]==sha(p.read_bytes())
    return model["path"],apply_to_qwen2_5_vl,compress_one_image


if __name__=="__main__":
    assert parents()[:2]==[PANEL,MF]
    rows=panel(PANEL,"pilot")
    assert len(rows)==24 and sum(len(r["questions"]) for r in rows)==119
    assert read(MF)["panel"]==PANEL and read(MF)["n"]==24
    save("summary.json",dict(validated=verify(True),n=len(rows),parent=parents()))
