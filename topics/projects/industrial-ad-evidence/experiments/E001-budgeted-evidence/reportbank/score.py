"""PM01. Paired, post-generation scoring. Identical report prefixes are verified, not assumed."""
from collections import Counter
import re
from statistics import mean,median

from common import parent_file,read_jsonl,save,sha
from phrasebox.generate import PROMPT,CAP
from phrasebox.rules import parse,cover,window
from pointqa.rules import grade
from reportbank.bank import POLICIES,WIDTH,check_prefix
from scorecard import parents,read,table,metric,dump_metrics


def score(a,truth):
    # Same bracket-only repair as PK00b. Keep invalid reports in every denominator.
    raw = a["raw"]
    label = re.search(r'"label"\s*:\s*"([^"\\]+)"',raw)
    x = parse(a)
    y = parse(dict(a,raw=raw.replace("}]]","]}]"))) if not x and raw.count("}]]")==1 else x
    def hit(p):
        return int(bool(p) and grade(p["center"],[truth])[0])
    ratio = cover(window(y["center"]),truth) if y else 0
    gap = grade(y["center"] if y else None,[truth])[1]
    return dict(valid=int(bool(x)),hit=hit(x),repair=int(bool(y) and not x),
         loose=hit(y),label=label[1] if label else None,box=y["box"] if y else None,
         coverage=ratio,gap=gap,trigger=a["trigger"],swaps=len(a["swaps"]),
         tokens=len(a["tokens"]),work=a["work"],eos=int(a["stop"]=="eos"))


def gather(ids,num=2):
    orig,locked = ids[:2]
    assert read(locked)["inputs"][0]==orig
    key = read_jsonl(parent_file(locked,"locked.jsonl"))
    gen = read_jsonl(parent_file(orig,"phrases.jsonl"))
    assert len(gen)==len(key)==24
    receipts = []
    used = set()
    for rid in ids[2:2+num]:
        h = read(rid)
        assert h["inputs"][2]==orig and h["cap"]==CAP and h["prompt"]==PROMPT and tuple(h["arms"])==POLICIES
        path = parent_file(rid,"reports.jsonl")
        assert h["digest"]==sha(path.read_bytes())
        index,count = map(int,h["part"].split("/"))
        assert count==num and h["seen"]==list(range(index,24,num))
        for j,row in zip(h["seen"],read_jsonl(path),strict=True):
            r,g = key[j],gen[j]
            assert r["ticket"]==row["ticket"]==g["ticket"] and r["sha256"]==row["image"]==g["image"]
            assert row["prefix"]==15 and row["tail"]==175 and row["repair"]==g["repair"]
            assert j not in used
            used.add(j)
            branches = row["arms"]
            check_prefix(branches)
            for k,v in row["meta"].items():
                fp = v["footprint"]
                assert fp["k"]==WIDTH[k] and fp["pre"]==15 and fp["layers"]==28
                assert fp["visual_bytes"]==57344*WIDTH[k]
            scored = {a:score(branches[a],r["truth"]) for a in POLICIES}
            for a,v in scored.items():
                k = v["trigger"]
                amounts = (row["tail"],k-1 if k is not None else v["tokens"]-1,
                           v["tokens"]-k if k is not None else 0)
                assert v["work"]==[n*WIDTH[s] for n,s in zip(amounts,a,strict=True)]
                assert v["label"]==scored[a[:2]+a[1]]["label"]
            native = {}
            for a,b in (("FFF","full"),("MMM","mean")):
                z = g["arms"][b]
                x = score(dict(z,trigger=None,swaps=[],work=[]),r["truth"])
                native[a] = dict(score=x,equal=int(z["tokens"]==branches[a]["tokens"]))
            receipts.append((r["category"],scored,native))
    assert len(used)==len(receipts)==24
    assert set(Counter(c for c,z,g in receipts).values())=={4}
    return receipts


def summary(rows,policies=POLICIES,folded=False):
    total,changes,products,checks = [],[],[],[]
    previous = {} if folded else {a:[g[a] for c,x,g in rows] for a in ("FFF","MMM")}
    for a,data in previous.items():
        new = [x[a] for c,x,g in rows]
        old = [d["score"] for d in data]
        checks.append(dict(arm=a,n=len(rows),identical=sum(d["equal"] for d in data),
            same_label=sum(s["label"]==t["label"] for s,t in zip(new,old)),same_box=sum(s["box"]==t["box"] for s,t in zip(new,old)),
            hit_before=sum(d["hit"] for d in old),hit_after=sum(d["hit"] for d in new),
            loose_before=sum(d["loose"] for d in old),loose_after=sum(d["loose"] for d in new)))
    for a in policies:
        d = [x[a] for c,x,g in rows]
        trigger = [v["trigger"] for v in d if v["trigger"] is not None]
        sums = lambda k:sum(v[k] for v in d)
        work = [sum(v["work"][j] for v in d) for j in range(3)]
        same_length = 196*(175*len(rows)+sums("tokens")-len(rows))
        total.append(dict(arm=a,n=len(d),eos=sums("eos"),trigger=len(trigger),trigger_min=min(trigger,default=""),
            trigger_max=max(trigger,default=""),labels=sum(v["label"] is not None for v in d),
            valid=sums("valid"),hit=sums("hit"),repair=sums("repair"),loose=sums("loose"),
            coverage=sums("coverage")/len(rows),median_px=392*median(v["gap"] for v in d),
            tokens=sums("tokens"),swaps=sums("swaps"),visual_prefill=196 if folded else sum(WIDTH[k] for k in sorted(set(a))),
            suffix=work[0],start=work[1],end=work[2],total=sum(work),fraction=sum(work)/same_length))
        for prod in sorted({c for c,x,g in rows}):
            z = [x[a] for c,x,g in rows if c==prod]
            products.append(dict(arm=a,category=prod,n=len(z),valid=sum(v["valid"] for v in z),
                hit=sum(v["hit"] for v in z),loose=sum(v["loose"] for v in z),
                coverage=mean(v["coverage"] for v in z)))
        for b in policies:
            if a==b:
                continue
            items = [(x[a],x[b]) for c,x,g in rows]
            plus = lambda key:sum(t[key]>s[key] for s,t in items)
            minus = lambda key:sum(t[key]<s[key] for s,t in items)
            changes.append(dict(src=a,dst=b,n=len(items),label_same=sum(s["label"] is not None and
                s["label"]==t["label"] for s,t in items),box_same=sum(s["box"] is not None and s["box"]==t["box"] for s,t in items),
                gain=plus("hit"),loss=minus("hit"),bracket_gain=plus("loose"),bracket_loss=minus("loose"),
                coverage_gain=plus("coverage"),coverage_loss=minus("coverage"),gap_closer=minus("gap"),gap_farther=plus("gap")))
    return dict(quality=total,swaps=changes,products=products,controls=checks)


def main():
    ids = parents()
    rows = gather(ids)
    stats = summary(rows)
    for k,v in stats.items():
        table(k+".csv",v)
    save("summary.json",dict(inputs=ids,n=len(rows),policies=POLICIES,controls=stats["controls"]))
    dump_metrics([metric("PM01-location","development24",r["arm"],"strict_center_hit",r["hit"],"images","quality.csv")
                  for r in stats["quality"]])


if __name__=="__main__":
    main()
