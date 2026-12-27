"""DINO54. Development rehearsal only. Opaque tickets, independent of product names."""
import json
from pathlib import Path
import os
import re
from blind.guard import require,ticket,digest,parent,fetch

ASSET="20261226T223952Z-gpu39-57d04efff7c3407098e6055c8b9711b8"
FIT="20261227T005958Z-gpu39-752ea5fbddb740cf88e5d6113e460ef1"
POOL="20261227T011707Z-gpu39-1fbca6f4baef4dbd83831afe3bc5f750"
POOL_SHA="68442eb64411f7d400bba10ee4ef1346d56ebeffb21e449b4b488d7ccd5a4610"
DEV=(43,43,106,102,107,105)
SIZES=(27,28,29,30,31,32)
ARMS=("native","compressed")
GROUPS=("ref","train","donors","dev")


def check_panel(panel):
    require(isinstance(panel,list) and len(panel)==6,"batches")
    seen=set()
    counts=[]
    for b in panel:
        require(type(b) is dict and set(b)=={"batch",*GROUPS},"batch fields")
        require(all(type(b[k]) is list for k in GROUPS),"ticket lists")
        require(len(b["ref"])==8 and len(b["train"])==16,"setup cardinality")
        counts.append((len(b["donors"]),len(b["dev"])))
        for v in [b["batch"]]+[j for k in GROUPS for j in b[k]]:
            ticket(v)
            require(v not in seen,"repeated ticket")
            seen.add(v)
    require(sorted(counts)==list(zip(SIZES,DEV,strict=True)),"panel counts")
    return seen


def trusted(run,base):
    file=Path(os.environ["IED_EXP"])/"results"/"runs"/(run+".json")
    tag=json.loads(file.read_bytes())["tag"]
    require(re.fullmatch(re.escape(base)+r"(-r[1-9][0-9]*)?",tag) is not None,"wrong parent tag")
    return parent(run,tag)


def binary(chain,filename):
    base,hashes=chain
    f=base/filename
    require(f.resolve().is_relative_to(base.resolve()) and not f.is_symlink(),"path")
    h=hashes[filename]
    require(f.stat().st_size==h["size_bytes"] and digest(f.read_bytes())==h["sha256"],"binary anchor")
    return f


def panel_for(source):
    chain=trusted(source,"DINO54b-export")
    panel=fetch(chain,"panel.json")
    check_panel(panel)
    return chain,panel
