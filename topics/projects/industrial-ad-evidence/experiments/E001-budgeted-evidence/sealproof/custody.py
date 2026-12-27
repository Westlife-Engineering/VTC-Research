"""D65a public interface. Never read a label, secret, or route in verified()."""
from collections import Counter
from pathlib import Path
import re
from blind.guard import COUNTS,PRODUCTS,PIN,digest,fetch,parent,require,stable,ticket

SIZES=(31,27,32,29,30,30)
SLOTS=("ref","train","donors","dev")
N=829
EXPORT="DINO65a-export"
CHECK="DINO65a-check"
FILES={"panel":"panel.json",**{k:"private/"+k+".json" for k in ("rgb","labels","routes","shuffle")}}

def verify_panel(panel):
    """Non-identifying structure only. Actual batch identity is checked against sources."""
    require(type(panel) is list and len(panel)==len(PRODUCTS),"batch count")
    seen=set()
    counts=[]
    for b in panel:
        require(type(b) is dict and set(b)=={"batch",*SLOTS},"batch fields")
        require(all(type(b[s]) is list for s in SLOTS),"lists required")
        require(len(b["ref"])==8 and len(b["train"])==16,"fixed support counts")
        counts.append((len(b["donors"]),len(b["dev"])))
        for code in [b["batch"]]+[q for slot in SLOTS for q in b[slot]]:
            ticket(code)
            require(code not in seen,"duplicate ticket")
            seen.add(code)
    require(Counter(counts)==Counter(zip(SIZES,COUNTS,strict=True)) and len(seen)==N+6,"panel counts")
    return seen

def validate_rgb(panel,rgb):
    ids=verify_panel(panel)-{b["batch"] for b in panel}
    require(type(rgb) is dict and set(rgb)==ids,"RGB ticket scope")
    require(all(type(u) is str and re.fullmatch("[0-9a-f]{64}",u) for u in rgb.values()),"invalid RGB digest")
    require(len(set(rgb.values()))==len(ids),"duplicate RGB")

def verified(export,check):
    """Return (export_chain, panel, rgb) after the successful, matching custody check."""
    def registered(run,base):
        from common import ROOT
        import json,os
        from pathlib import Path
        require(bool(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu39-[a-f0-9]{32}",run)),"run id")
        rec=json.loads((Path(os.environ["IED_EXP"])/"results"/"runs"/(run+".json")).read_bytes())
        require(re.fullmatch(re.escape(base)+r"(-r[1-9][0-9]*)?",rec["tag"]),"custodian tag")
        return parent(run,rec["tag"])
    chain=registered(export,EXPORT)
    audit=registered(check,CHECK)
    receipt=fetch(audit,"check.json")
    # summary.json is written via common.save (readable JSON, not canonical).
    from sealstage.rules import binary
    import json
    info=json.loads(binary(audit,"summary.json").read_bytes())
    cfg=json.loads(binary(audit,"config.json").read_bytes())
    require(cfg["parent_run_ids"][0]==export and info["source"]==export,"check parents")
    require(info["receipt"]==audit[1]["check.json"]["sha256"],"custody receipt digest")
    require(receipt["accepted"] is True and receipt["source"]==export and receipt["count"]==N,"custody status")
    require(receipt["locks"]==PIN and receipt["interface"]==digest(Path(__file__).read_bytes()),"custody version")
    for name,path in FILES.items():
        require(receipt[name]==chain[1][path]["sha256"],"custody artifact binding")
    panel=fetch(chain,"panel.json")
    rgb=fetch(chain,"private/rgb.json")
    validate_rgb(panel,rgb)
    return chain,panel,rgb

def verify_stream(panel,rgb,expected,records):
    """Each expected entry is (batch, phase, arm, ticket). Ordered strict receipt stream."""
    validate_rgb(panel,rgb)
    batches={q:b["batch"] for b in panel for s in SLOTS for q in b[s]}
    require(type(records) is list and len(records)==len(expected),"receipt count")
    for j,((batch,phase,arm,q),r) in enumerate(zip(expected,records,strict=True)):
        require(batches.get(q)==batch,"stale batch")
        want=dict(batch=batch,phase=phase,arm=arm,ticket=q,ordinal=j,sent=rgb[q],received=rgb[q])
        require(type(r) is dict and stable(r)==stable(want),"ordered input mismatch")
    return True
