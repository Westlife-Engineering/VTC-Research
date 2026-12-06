"""Materialize the pinned HF file tree under the dataset_path used by native YAML."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

root = Path("/root/autodl-tmp/vtc-lmms-clean")
name = sys.argv[1]
rev = {"MME": "d6c9023f017b564f7b3ccccf5348166bce8fdbcd",
       "textvqa": "9c0699cd19768ac5ab97568f6b3cbac4c0062884"}[name]
repo = "lmms-lab-encoder/" + name
host = "https://hf-mirror.com"
url = f"{host}/api/datasets/{repo}/tree/{rev}?recursive=true"
entries = json.load(urlopen(url, timeout=45))
for item in entries:
    if item["type"] != "file" or item["path"] == ".gitattributes":
        continue
    if name == "textvqa" and item["path"] != "README.md" and not item["path"].startswith("data/validation-"):
        continue
    path = root / "datasets" / "lmms-lab" / name / item["path"]
    if name == "textvqa" and item["path"] == "README.md":
        path = root / "src" / "upstream-textvqa-card.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        for attempt in range(8):
            if temp.exists() and temp.stat().st_size == item["size"]:
                break
            link = f"{host}/datasets/{repo}/resolve/{rev}/{item['path']}?download=true&t={int(time.time())}"
            status = subprocess.run(["curl","-fLsS","--retry","2","--connect-timeout","12","--speed-limit","4096","--speed-time","45","-C","-","-o",str(temp),link])
            if status.returncode == 0:
                break
            time.sleep(2)
    else:
        temp = path
    digest = hashlib.sha256() if "lfs" in item else hashlib.sha1(f"blob {item['size']}\0".encode())
    with temp.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    expected = item["lfs"]["oid"] if "lfs" in item else item["oid"]
    if temp.stat().st_size != item["size"] or digest.hexdigest() != expected:
        raise ValueError(f"Integrity mismatch: {path}")
    if temp != path:
        temp.rename(path)
    print(rev,item["path"],item["size"],expected,flush=True)

if name == "textvqa":
    import yaml
    upstream = (root / "src/upstream-textvqa-card.md").read_text()
    _, front, body = upstream.split("---", 2)
    header = yaml.safe_load(front)
    info = header["dataset_info"]
    info["splits"] = [s for s in info["splits"] if s["name"] == "validation"]
    assert info["splits"][0]["num_examples"] == 5000
    for key in ("download_size", "dataset_size"):
        info.pop(key, None)
    cfg = header["configs"][0]
    cfg["data_files"] = [s for s in cfg["data_files"] if s["split"] == "validation"]
    (root / "datasets/lmms-lab/textvqa/README.md").write_text("---\n"+yaml.safe_dump(header,sort_keys=False)+"---"+body)
