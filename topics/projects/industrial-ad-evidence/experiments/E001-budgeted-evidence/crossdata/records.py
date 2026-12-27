"""Only the approved development scenes, training references and training statistics."""
import os
import math
from pathlib import Path
from common import parent_file,read_jsonl,sha

V03="20261226T205051Z-gpu39-cf54d569ddeb4d1db8e16f979d6d16f1"
LOCK="872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d"
CATS=("fabric","rice","sheet_metal","vial")
TAPS=(16,20,23,24)


def samples(p):
    assert p in CATS
    path=parent_file(V03,"a2.jsonl")
    assert Path(os.environ["IED_MANIFEST"])==path and sha(path.read_bytes())==LOCK
    records=[r for r in read_jsonl(path) if r["product"]==p]
    refs=records[:8]
    rest=records[8:]
    assert all(x["role"]=="extra" for x in refs) and all(x["role"]=="trainfit" for x in rest[:16])
    assert all(x["role"]=="dev" for x in rest[16:])
    return refs,rest


def grids(sample,side):
    assert side in (392,672)
    s=side//28
    a=math.sqrt(sample["width"]/sample["height"])
    return dict(square=[s,s],aspect=[round(s/a),round(s*a)])
