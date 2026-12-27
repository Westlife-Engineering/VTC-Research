"""Small validation primitives for the Q6 development simulation."""
from hashlib import sha256
from pathlib import Path
import json
import os
import re

PRODUCTS = ("bottle_cap","usb_adaptor","end_cap","tape","plastic_plug","audiojack")
COUNTS = (43,43,106,102,107,105)
PHASES = ("extra","trainfit","fit","dev")
SIZES = (8,16,16)
PIN = {
    "manifest":"ae2c09067306f3eb936d52db455f895e37c894a62f368b60299a754bed200c53",
    "extension":"d31479a0e57fbef62bb29b88033ef97bb3680322cf69e38aab4fbb455493b750",
    "extra":"7c89dfaf7ec3d2bbb6cef81b4c7b21d83e20ddc1d4dec3da6502ed79486c54ad",
    "trainfit":"e0b09fdcc0675cb75141972af6db52241799083edd3effbf43cec4b85b206581",
}


def require(ok,problem):
    if not ok:
        raise ValueError(problem)


def digest(raw):
    return sha256(raw).hexdigest()


def stable(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def dump(path,obj):
    with path.open("xb") as f:
        f.write(stable(obj)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)
    return digest(path.read_bytes())


def checked(raw,expected):
    require(digest(raw)==expected,"receipt digest")
    obj = json.loads(raw)
    require(raw==stable(obj)+b"\n","non-canonical JSON or duplicate key")
    return obj


def parent(folder,tag):
    # A previous run's writable artifacts.json alone is not a trust anchor.
    from common import ROOT
    require(bool(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu39-[a-f0-9]{32}",folder)),"bad parent")
    base = ROOT/"runs"/folder
    path = Path(os.environ["IED_EXP"])/"results"/"runs"/(folder+".json")
    ref = json.loads(path.read_bytes())
    require(ref["run_id"]==folder and ref["status"]=="passed" and ref["tag"]==tag,"unaccepted run")
    registered = {Path(e["uri"]).name:e for e in ref["evidence"]}
    raw = (base/"artifacts.json").read_bytes()
    require(digest(raw)==registered["artifacts.json"]["sha256"],"unanchored artifact index")
    return base,json.loads(raw)


def fetch(chain,name):
    base,hashes = chain
    path = base/name
    require(path.resolve().is_relative_to(base.resolve()) and not path.is_symlink(),"path")
    return checked(path.read_bytes(),hashes[name]["sha256"])


def ticket(token):
    require(isinstance(token,str) and bool(re.fullmatch(r"[0-9a-f]{32}",token)),"non-anonymous ticket")


def check_panel(panel):
    seen = set()
    counts = []
    require(type(panel) is list and len(panel)==6,"panel length")
    for batch in panel:
        require(set(batch)=={"batch","items"},"batch fields")
        items = batch["items"]
        require(type(items) is list,"item list")
        counts.append(len(items)-sum(SIZES))
        for value in (batch["batch"],*items):
            ticket(value)
            require(value not in seen,"duplicate anonymous ticket")
            seen.add(value)
    require(sorted(counts)==sorted(COUNTS),"panel counts")


def selected(origin,raw):
    """Scan bytes of a pinned mixed manifest. Never deserialize an ineligible line."""
    require(origin in PIN and digest(raw)==PIN[origin],"input lock")
    names = PRODUCTS[:2] if origin=="manifest" else PRODUCTS[2:] if origin=="extension" else PRODUCTS
    roles = ("fit","dev") if origin in ("manifest","extension") else (origin,)
    prefixes = tuple(b'"product": "'+v.encode()+b'"' for v in names)
    filters = tuple(b'"role": "'+v.encode()+b'"' for v in roles)
    for line in raw.splitlines():
        if any(v in line for v in prefixes) and any(v in line for v in filters):
            row = json.loads(line)
            validate(row,names,roles)
            yield row


def validate(r,names=PRODUCTS,roles=PHASES):
    p,role = r["product"],r["role"]
    require(p in PRODUCTS and p in names and role in PHASES and role in roles,"forbidden group")
    cohort = "initial" if p in PRODUCTS[:2] else "expand"
    require(r.get("cohort","initial")==cohort and r["camera"]=="C1","forbidden cohort")
    require(r["e003"] in ("train","design") and r.get("p0_role")!="confirm","prior conflict")
    require((r["width"],r["height"])==(1024,1024),"dimensions")
    require(role=="dev" or (not r["label"] and not r["tiny"] and not r["mask_pixels"]),"non-normal support")
    require(r["label"] in (0,1) and bool(r["label"])==bool(r["mask_pixels"]),"label metadata")
    require(bool(r["tiny"])==(0<400*r["mask_pixels"]<1024**2),"tiny metadata")
    source = "test" if role=="dev" or (role=="fit" and cohort=="initial") else "train"
    require(r["official_pool"]==source,"unexpected source")
