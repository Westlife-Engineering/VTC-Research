import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path("/home/zengzx/vtc-fourier-eval")

def checked(path, row):
    if not path.exists() or path.stat().st_size != row["size"]:
        return False
    h = hashlib.sha256() if row["sha256"] else hashlib.sha1()
    if not row["sha256"]:
        h.update(("blob %d\0" % row["size"]).encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == (row["sha256"] or row["blob"])

def fetch(row):
    p = ROOT / row["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    if not checked(p, row):
        tmp = p.with_name(p.name + ".part")
        url = "https://hf-mirror.com/" + row["url"]
        subprocess.run(["curl","-fLsS","--retry","2","--connect-timeout","15","--speed-limit","1024","--speed-time","90","-C","-","-o",str(tmp),url+"?download=true&ts="+str(int(time.time()))], check=True)
        if not checked(tmp, row):
            raise ValueError("integrity check failed: " + str(tmp))
        os.replace(str(tmp), str(p))
    print("verified", row["size"], row["path"], flush=True)

if __name__ == "__main__":
    rows = json.loads((ROOT / "assets.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, rows))
