"""PL01. Compare route execution with line and point counterfactuals at equal area."""
from collections import Counter
import json

import numpy as np

from common import OUT, expired, parent_file, read_jsonl, save, sha
from scorecard import parents, read, table
from traceqa.panel import WORDS, points, geometry
from traceqa.read import items, frame, ARMS, PROMPT
from traceqa.route import assess, projected, rotate, tip_error

BINARY = ("valid","said","consistent","axis","center","tips","half","joint")
ROUTES = ("path","turn","disk","word_path","true_angle","true_mid","true_axis","true_word",
          "oracle_disk","oracle_turn","oracle")


def count(rows,k):
    return sum(r[k] for r in rows)


def summary(rows):
    def mean(k):
        x = [r[k] for r in rows if r[k] is not None]
        return round(float(np.mean(x)),6) if x else None
    return dict(n=len(rows),**{k:count(rows,k) for k in BINARY},**{k:mean(k) for k in ROUTES},
                **{k:mean(k) for k in ("center_error","tip_error","angle_error","ratio")},
                **{k+"_half":sum(r[k]>=.5 for r in rows) for k in ROUTES[1:]},
                **{k+"_win":sum(r["path"]>r[k] for r in rows) for k in ("turn","disk")},
                **{k+"_loss":sum(r["path"]<r[k] for r in rows) for k in ("turn","disk")})


def pairs(rows):
    groups = list(zip(rows[::2],rows[1::2],strict=True))
    assert all(x["id"]==y["id"] and [x["rotation"],y["rotation"]]==[0,1] for x,y in groups)
    assert all(WORDS.index(x["label"])^2==WORDS.index(y["label"]) for x,y in groups)
    z = {k:sum(a[k] and b[k] for a,b in groups) for k in BINARY}
    z["word_rotates"] = sum(bool(a["word"] and b["word"] and WORDS.index(a["word"])^2==WORDS.index(b["word"])) for a,b in groups)
    z["ends_rotate"] = int(sum(bool(a["valid"] and b["valid"] and
          tip_error(rotate(a["predicted"]),np.array(b["predicted"]))<=28) for a,b in groups))
    return dict(n=len(groups),**z)


def transitions(a,b):
    out = {}
    for k in BINARY:
        out[k+"_gain"] = sum(not x[k] and y[k] for x,y in zip(a,b,strict=True))
        out[k+"_loss"] = sum(x[k] and not y[k] for x,y in zip(a,b,strict=True))
    return dict(n=len(a),**out)


def matched(rows):
    return [dict(arm=arm,subset=subset,**summary(z)) for arm,data in rows.items()
            for subset,z in [("all",data),("spoke_right",[r for r in data if r["said"]]),
                 ("spoke_wrong",[r for r in data if not r["said"]]),
                 ("paired_valid",[r for i,r in enumerate(data) if all(x[i]["valid"] for x in rows.values())]),
                 ("straight",[r for r in data if r["label"] in WORDS[::2]]),
                 ("diagonal",[r for r in data if r["label"] in WORDS[1::2]]),
                 *((name,[r for r in data if r["category"]==name]) for name in sorted({r["category"] for r in data}))]
            if z]


def main():
    ids = parents()
    rid = ids[0]
    s = read(rid)
    assert s["prompt"]==PROMPT and s["arms"]==list(ARMS) and s["calls"]==80
    p = s["inputs"][0]
    raw = read_jsonl(parent_file(rid,"routes.jsonl"))
    rows = {a:[] for a in ARMS}
    assert len({d["template"] for d in raw})==1
    with (OUT/"measures.jsonl").open("x") as f:
        for (r,turn),row in zip(items(p),raw,strict=True):
            expired()
            assert (r["id"],turn)==(row["id"],row["turn"])
            assert sha(frame(r,turn).tobytes())==row["rgb"]
            x = points(r)
            assert geometry(x)=={k:r[k] for k in geometry(x)}
            g = geometry(rotate(x)) if turn else geometry(x)
            truth = np.array(g["ends"])
            if turn:
                assert tip_error(rotate(r["ends"]),truth)<1e-6
            pixels = projected(rotate(x) if turn else x)
            for arm in ARMS:
                a = row["arms"][arm]
                assert a["positions"]==(list(range(196)) if arm=="full" else [i for i in range(196) if i%2==0 and i//14%2==0])
                z = assess(truth,pixels,g["word"],a["answer"])
                d = dict(id=r["id"],rotation=turn,category=r["category"],label=g["word"],arm=arm,**z)
                rows[arm].append(d)
                print(json.dumps(d,allow_nan=False),file=f)
    table("quality.csv",matched(rows))
    table("both.csv",[dict(arm=a,**pairs(v)) for a,v in rows.items()])
    table("change.csv",[dict(scope=scope,**transitions(*data)) for scope,data in [
        ("image",list(rows.values())),("pair",[[{k:x[k] and y[k] for k in BINARY}
                 for x,y in zip(v[::2],v[1::2],strict=True)] for v in rows.values()])]])
    save("summary.json",dict(inputs=ids,model=s["model"],repairs=sum(bool(d["repair"]) for d in raw),
        words={a:Counter(str(r["word"]) for r in v) for a,v in rows.items()},
        all={a:summary(v) for a,v in rows.items()}))


if __name__=="__main__":
    main()
