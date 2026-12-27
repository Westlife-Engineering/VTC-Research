"""PK00a. Join frozen free generations to the development annotations offline."""
import json
import re

from common import OUT,parent_file,read_jsonl,save,sha
from multitask.release import BOX,load
from phrasebox.generate import ARMS,PROMPT
from phrasebox.rules import parse,window,cover
from pointqa.boxrules import center
from pointqa.rules import grade
from scorecard import parents,read,table
import runpy
from pathlib import Path
from unprompted.lock import jobs
from unprompted.rubric import classify


def main():
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_phrasebox.py"))
    tests["test_parse"]()
    tests["test_paste"]()
    source,panel = parents()
    h = read(source)
    assert h["prompt"]==PROMPT and h["native"][0]["identical"]
    rows = jobs(h["inputs"][0])
    assert read(h["inputs"][0])["inputs"]==[panel]
    key = {r["ticket"]:r for r in read_jsonl(parent_file(panel,"labels.jsonl")) if r["order"]==0}
    gen = read_jsonl(parent_file(source,"phrases.jsonl"))
    assert len(gen)==len(key)==len({r["ticket"] for r in gen})==24
    bbox = load("mmad_bbox.json",BOX)
    for r,g in zip(rows,gen,strict=True):
        k = key[r["ticket"]]
        assert k["image"]==r["sha256"]==g["image"] and g["ticket"]==r["ticket"]
        assert r["category"]==k["category"]
        z = bbox[k["uid"]]
        b, = z["gt_boxes"]
        truth = [x/z["width" if i%2==0 else "height"] for i,x in enumerate(b)]
        r.update(truth=truth,template=g["template"],arms={},content={})
        for a in ARMS:
            ans = g["arms"][a]
            r["content"][a] = ans["content"]
            item = parse(ans)
            if item:
                words = item["label"]
                hit,gap = grade(item["center"],[truth])
                item.update(tokens=ans["tokens"],hit=hit,gap=gap,
                    length=int(3<=len(words.split())<=8),
                    location=int(bool(re.search(r"\b(top|bottom|left|right|upper|lower|cent(?:er|re)|middle|edge|corner)\b",words,re.I))),
                    broad=int(classify(k["category"],"kind",words,broad=True)==k["defect"]))
                r["arms"][a] = item
    stats = []
    for a in ARMS:
        valid = [r for r in rows if a in r["arms"]]
        for r in valid:
            peers = [s for s in valid if s["category"]==r["category"]]
            other = peers[(peers.index(r)+1)%len(peers)]
            assert other!=r
            report = r["arms"][a]
            xy = report["center"]
            windows = dict(own=window(xy),mirror=window([1-v for v in xy]),
                peer=window(other["arms"][a]["center"]),truth=window(center(r["truth"])))
            report.update(peer=other["ticket"],windows=windows,cover={k:cover(v,r["truth"]) for k,v in windows.items()})
        plain = [r["arms"][a] for r in valid]
        stats.append(dict(source=a,n=len(gen),valid=len(valid),unique=len({s["label"] for s in plain}),
            **{k:sum(s[k] for s in plain) for k in ("length","location","broad","hit")},
            **{k:round(sum(s["cover"][k] for s in plain)/len(plain),5) for k in windows},
            up=sum(s["hit"] and not r["arms"].get("full",{}).get("hit") for r in valid for s in [r["arms"][a]]),
            down=sum(r["arms"].get("full",{}).get("hit",0) and not r["arms"].get(a,{}).get("hit") for r in rows)))
    table("boxes.csv",stats)
    out = OUT/"locked.jsonl"
    with out.open("x") as f:
        for r in rows:
            print(json.dumps(r,separators=(",",":"),allow_nan=False),file=f)
    save("summary.json",dict(inputs=parents(),n=24,stats=stats,sha256=sha(out.read_bytes()),
        same=sum(len(r["arms"])==2 and r["arms"]["full"]["label"]==r["arms"]["mean"]["label"] for r in rows)))


if __name__=="__main__":
    main()
