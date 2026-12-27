"""OE00. Pin MQT extension and reused LLaVA stack before GPU work."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

from common import OUT,parent_file,read_jsonl,save,sha
from otherfamily.assets import legacy,pinned,options,location,VISION
from scorecard import parents,read

HOME=Path.home()
REV="089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee"
SRC="92c35d063912fd5e21d64713b710dfb6bdbdf95a"
WEIGHTS=HOME/"vtc-assets/models-by-rev"/("gordonhu/MQT-LLaVA-7b@"+REV[:12])
PROJ=HOME/"vtc-assets/baseline-sources"/("mqt-"+SRC)/"projector.py"
HASH="851fbfd00fac6035b4507ef6e576d12f3fea87f88635eae225b5b6daa5be3b34"
COMPAT=Path(os.environ["IED_EXP"]).parents[2]/"fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep/llava_compat.py"
FILES=dict(zip(("config.json","model-00001-of-00003.safetensors","model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors","model.safetensors.index.json","special_tokens_map.json","tokenizer.model","tokenizer_config.json"),(
"f2d6edbe9804ad52103f2bb425e52c7846bf08e3",
"386799fbd9e310fad880f9c517dd73c483586768669bc2a23065a1c4713fca5c",
"f932a6463bfaea600a04829d0e5a4f498cd490c96801687d86b91c068d9d6a1e",
"34e8e6d5c612e69064fdd1ee87db1a8d5c5e416b29705c56265722cd081f4e74",
"663725e56241a08e8da95865578b4f3c3899200e",
"14761dcf1466dc232bd41de9c21d4c617b15755e",
"9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
"2d53c0f8edb049fa98763ee75652fafa68bf7f42"),strict=True))


def check(ref,full):
    assert WEIGHTS.resolve(strict=True).name==REV and {f.name for f in WEIGHTS.iterdir()}==set(FILES)
    assert sha(PROJ.read_bytes())==HASH==json.loads((PROJ.parent/"sha256.json").read_bytes())["projector.py"]
    pinned(False,ref["assets"])
    extra={}
    for name,digest in FILES.items():
        p=WEIGHTS/name
        assert p.resolve(strict=True).name==digest,(name,p.resolve(),digest)
        st=p.stat()
        extra[name]=dict(size=st.st_size,time=st.st_mtime_ns,hash=digest)
        if full:
            if len(digest)==64:
                h=hashlib.sha256()
                with p.open('rb') as f:
                    for buf in iter(lambda:f.read(4<<20),b''):
                        h.update(buf)
            else:
                h=hashlib.sha1(b"blob %d\0"%st.st_size+p.read_bytes())
            assert h.hexdigest()==digest
    freeze=subprocess.check_output([sys.executable,"-m","pip","freeze"])
    assert sha(freeze)==ref["freeze"]
    (OUT/"pip-freeze-effective.txt").write_bytes(freeze)
    return dict(projector=str(PROJ),source=SRC,sha256=HASH,model=REV,path=str(WEIGHTS),clip=location(VISION),
            freeze=sha(freeze),files=extra,compat=sha(COMPAT.read_bytes()))


def main():
    env=legacy()
    me,oc,label=parents()[:3]
    receipt=check(read(me),True)
    from transformers import AutoTokenizer
    from slotqa.design import panel,questions
    from slotqa.measure import KEYS
    tok=AutoTokenizer.from_pretrained(str(WEIGHTS),use_fast=False,local_files_only=True)
    opts={k:options(tok,dict(prompt=t,answers=KEYS[k])) for k,t in questions().items()}
    index=json.loads((WEIGHTS/"model.safetensors.index.json").read_bytes())["weight_map"]
    q=[k for k in index if k.startswith("model.query_abstractor.")]
    vis=[k for k in index if k.startswith("model.vision_tower.")]
    assert len(q)==13 and len(vis)==391 and not any(k.startswith("model.mm_projector.") for k in index)
    assert {index[k] for k in q+vis}=={"model-00003-of-00003.safetensors"}
    rows=panel(oc)
    path=parent_file(label,"labels.jsonl")
    assert sha(path.read_bytes())==read(label)["labels"]
    labels=read_jsonl(path)
    assert [r["ticket"] for r in labels]==[r["ticket"] for r in rows]
    pilot=[r["ticket"] for r in labels if r["index"]<=2]
    assert len(pilot)==10
    save("summary.json",dict(inputs=parents(),env=env,receipt=receipt,opts=opts,query=q,
           n=len(rows),pilot=pilot,visual=len(vis),tokens={k:v["suffix"] for k,v in opts.items()}))


if __name__=="__main__":
    main()
