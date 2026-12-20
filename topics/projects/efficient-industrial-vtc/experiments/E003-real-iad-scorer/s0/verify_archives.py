"""Verify the local 1024px download against its pinned Hugging Face metadata manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zipfile

REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
EXPECTED = "09e400b65c60055e16d3f5031f39cf4757369529959702de53b0b2c6aebdd8ef"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            checksum.update(block)
    return checksum.hexdigest()


def check(root, out, manifest):
    start = time.time()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert digest(manifest)==EXPECTED
    originals = manifest.read_text().splitlines()
    assert len(originals) == 31
    info, seen = [], set()
    with (out/"archives.tsv").open("x") as output:
        for line in originals:
            sha,size,name = line.split("\t")
            assert name=="realiad_jsons.zip" or re.fullmatch("realiad_1024/[a-z0-9_]+[.]zip",name)
            path = root/name
            assert path.resolve().is_relative_to(root.resolve()) and name not in seen
            seen.add(name)
            st = path.stat()
            assert st.st_size == int(size) and digest(path)==sha, name
            assert path.stat().st_mtime_ns==st.st_mtime_ns
            with zipfile.ZipFile(path) as z:
                count = sum(not item.is_dir() for item in z.infolist())
            info.append(dict(name=name,bytes=st.st_size,sha256=sha,files=count))
            print(name,st.st_size,count,"ok",flush=True)
            print(line,file=output,flush=True)
    assert "realiad_jsons.zip" in seen and digest(out/"archives.tsv")==EXPECTED
    done = time.time()
    data = dict(dataset="Real-IAD/Real-IAD",revision=REVISION,expected_manifest_sha256=EXPECTED,
                root=str(root),argv=sys.argv,started=start,ended=done,elapsed_s=done-start,
                bytes=sum(v["bytes"] for v in info),files=info,script_sha256=digest(Path(__file__)))
    with (out/"verified.json").open("x") as handle:
        json.dump(data,handle,sort_keys=True,indent=2)
        handle.write("\n")
    print("verified",len(info),data["bytes"],done-start,digest(out/"verified.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--manifest",type=Path)
    args=p.parse_args()
    check(args.root,args.out,args.manifest or args.root/".download/manifest.tsv")
