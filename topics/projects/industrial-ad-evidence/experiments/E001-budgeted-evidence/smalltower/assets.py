"""DINO1. Fetch one fixed, non-executable checkpoint, verify before publishing."""
from pathlib import Path
import hashlib,os,shutil
from common import expired,save

REPO="facebook/dinov2-small"
REV="ed25f3a31f01632728cabb09d1542f84ab7b0056"
ROOT=Path.home()/"vtc-assets/models-by-rev"/(REPO+"@"+REV[:12])
PIN={
   "model.safetensors":(88249960,"ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
   "config.json":(547,"5664b325e6258d3960fad8c4c1cff958f3cc2272"),
   "preprocessor_config.json":(436,"ff5b47c2edcd1d3556d63c01a65d93b58b9efce1"),
}


def verify(path,key):
    n,h=PIN[key]
    assert path.is_file() and path.stat().st_size==n
    sha=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1048576),b""):
            sha.update(part)
    if len(h)==64:
        assert sha.hexdigest()==h
    else:
        # Git blob object id in the pinned repository metadata.
        assert hashlib.sha1(b"blob "+str(n).encode()+b"\x00"+path.read_bytes()).hexdigest()==h
    return dict(sha256=sha.hexdigest(),bytes=n,pin=h)


def fetch(key):
    import requests
    target=ROOT/key
    if target.exists():
        return dict(host="local",**verify(target,key))
    tmp=target.with_suffix(target.suffix+"."+os.environ["IED_RUN"]+".part")
    for host in ("huggingface.co","hf-mirror.com","hf-mirror.com"):
        expired()
        try:
            url=f"https://{host}/{REPO}/resolve/{REV}/{key}"
            with requests.get(url,timeout=(5,90),stream=True) as r:
                print(key,host,r.status_code,flush=True)
                r.raise_for_status()
                with tmp.open("xb") as f:
                    for part in r.iter_content(chunk_size=1048576):
                        expired()
                        f.write(part)
                        assert f.tell()<=PIN[key][0]
            d=verify(tmp,key)
            os.link(tmp,target)
            return dict(host=host,**d)
        except (requests.RequestException,AssertionError) as exc:
            # Do not record redirected temporary signed URLs.
            print(key,host,type(exc).__name__,flush=True)
        finally:
            tmp.unlink(missing_ok=True)
    raise RuntimeError("Failed verification or download: "+key)


def main():
    assert shutil.disk_usage(ROOT.parents[1]).free>2**30
    ROOT.mkdir(parents=True,exist_ok=True)
    files={k:fetch(k) for k in PIN}
    assert all(verify(ROOT/k,k)["sha256"]==files[k]["sha256"] for k in files)
    save("summary.json",dict(model=REPO,revision=REV,location=str(ROOT),files=files,
        origin=f"https://huggingface.co/{REPO}/tree/{REV}",trust_remote_code=False,
        policy="Use SHA256 from the published LFS object and both Git blob identifiers from repository metadata."))


if __name__=="__main__":
    main()
