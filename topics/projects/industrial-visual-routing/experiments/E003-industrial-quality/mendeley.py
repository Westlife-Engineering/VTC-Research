"""Renew public archive URL and fetch from official S3 with resumable byte ranges."""

import requests, os, sys, zipfile, hashlib, time, concurrent.futures as ft
from pathlib import Path

root = Path(os.environ["IA"]) / "TRODO/1"
url = "https://data.mendeley.com/public-api/zip/6y8m379mkt/download/1"


def part(i, size=4 * 1024 * 1024):
    fn = root / f"outer-{i:03}.part"
    for rep in range(15):
        try:
            lo = i * size
            r = requests.get(url, allow_redirects=False, timeout=15)
            assert r.status_code == 302
            u = r.headers["location"]
            assert u.startswith("https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/")
            res = requests.get(u, headers={"Range": f"bytes={lo}-{lo + size - 1}"}, timeout=(12, 35))
            assert res.status_code == 206, res.status_code
            n = int(res.headers["Content-Range"].split("/")[-1])
            assert len(res.content) == min(size, n - lo)
            fn.write_bytes(res.content)
            print(i, time.time(), len(res.content), n, flush=True)
            return (n + size - 1) // size
        except Exception as e:
            print(i, rep, type(e).__name__, e.args if isinstance(e, AssertionError) else "", flush=True)
            time.sleep(min(rep + 1, 10))
    raise IOError(i)


n = part(0)
with ft.ThreadPoolExecutor(5) as pool:
    list(pool.map(part, range(1, n)))
path = root / "outer.zip"
with path.open("wb") as out:
    for i in range(n):
        out.write((root / f"outer-{i:03}.part").read_bytes())
with zipfile.ZipFile(path) as z:
    print(z.namelist())
    b = z.read(next(x for x in z.namelist() if x.endswith("trodo-v01.zip")))
assert (
    hashlib.sha256(b).hexdigest() == "fe8a7f9c441a9ba246a07e0eb69d7617c59ec5d502d398ee6cb89972041fb93f"
)
(root / "trodo-v01.zip").write_bytes(b)
print("VERIFIED")
