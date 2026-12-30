"""Check support and query tensor identities in A8, from the three original waves."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
from .config import digest
from .runlog import write_json


def check(root):
    folder=root/'summary/corners'
    query=dict(core12=12,q16=72,full=576)
    reference=dict(pool=16,full=576)
    keys={a+"."+b for a in query for b in reference}
    q=defaultdict(dict)
    raw={}
    for wave in ("core01","control01","dense01"):
        for path in sorted((root/"work"/wave).glob("*/answers/native.jsonl")):
            raw[str(path)]=digest(path)
            with path.open() as f:
                for line in f:
                    z=json.loads(line)
                    a=z["arm"]
                    if a not in keys:
                        continue
                    k=(z["support"],z["question_id"])
                    assert a not in q[k]
                    s=z["selection"]
                    h=s["row_hashes"]
                    u,v=a.split(".")
                    assert z["input"]["rows_query"]==query[u] and z["input"]["rows_ref"]==reference[v]
                    q[k][a]=(tuple(h[:2]),tuple(h[2:]),s["template_sha256"],s["source_hash"],
                             z["body_sha256"],s["support_view_id"])
    assert len(q)==8540
    for g in q.values():
        assert set(g)==keys and len({z[2:] for z in g.values()})==1
        for a in query:
            assert g[a+".pool"][1]==g[a+".full"][1]
        for b in reference:
            assert len({g[a+"."+b][0] for a in query})==1
    return dict(keys=len(q),rows=len(q)*6,sources=raw,arms=sorted(keys),
                audit=digest(folder/"audit.json"),passed=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    base=args.root.resolve()
    result=check(base)
    dest=base/"summary/corners/corner-identity.json"
    if args.verify:
        assert result==json.loads(dest.read_bytes())
    else:
        assert not dest.exists()
        write_json(dest,result)
    print(result["keys"],result["rows"],len(result["sources"]))
