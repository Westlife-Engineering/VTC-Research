"""PQ01. Count image swaps, order stability, and changes on the same 2x2 units."""
from collections import Counter
import numpy as np

from common import parent_file,read_jsonl,save
from effectqa.panel import FIELDS,TASK,restore,words
from effectqa.questions import FLAGS
from multitask.grade import item
from scorecard import parents,read,table


def stats(both,letters):
    hits,margin,choice = [],[],[]
    valid = strict = 0
    for side,answers in enumerate(both):
        assert len(answers)==2
        for order,u in enumerate(answers):
            g = item(dict(answer="AB"[side^order],options=["x","y"]),u,letters)
            valid += g["valid"]
            strict += g["strict"]
            hits.append(g["hit"])
            margin.append(g["margin"])
            choice.append(None if not g["valid"] else "AB".index(g["resp"])^order)
    assert len(choice)==4
    diff = np.asarray(margin).reshape(2,2).mean(0)
    stable = sum(choice[i] is not None and choice[i]==choice[i+1] for i in (0,2))
    swaps = sum(None not in (choice[i],choice[i+2]) and choice[i]!=choice[i+2] for i in (0,1))
    return dict(hit=hits,valid=valid,strict=strict,stable=stable,swaps=swaps,
                swap_ok=sum(hits[i]*hits[i+2] for i in (0,1)),
                four=int(all(hits)),direction=int(min(diff)>0),gap=float(diff.mean()),
                tie=int(min(diff)==0))


def collect(panel,run):
    h = read(run)
    assert h["inputs"][0]==panel and h["model"]=="7B" and h["fields"]==list(FIELDS)
    assert h["flags"]=={k:list(v) for k,v in FLAGS.items()}
    assert h["n"]==62 and h["side"]==392 and h["cap"]==8 and len(h["checks"])==12
    pix = dict(full=list(range(196)),mean=[28*i+2*j for i in range(7) for j in range(7)],text=[])
    cases = read_jsonl(parent_file(run,"cases.jsonl"))
    assert len({p["uid"] for p in cases})==len(cases)==h["n"]
    jobs = []
    for i,((d,_),out) in enumerate(zip(restore(panel),cases,strict=True)):
        both = out["cases"]
        assert out["uid"]==d["uid"] and [r["image"] for r in both]==d["digests"]
        assert both[0]["meta"][:6]==both[1]["meta"][:6]
        for row in both:
            for arm,ix in pix.items():
                u = row["arms"][arm]
                assert ix==u["ix"] and len(u["answers"])==(6 if ix else 4)
        result = {}
        for arm in pix:
            for j,task in enumerate(FIELDS[3:] if arm=="text" else FIELDS[:3]):
                data = [row["arms"][arm]["answers"][2*j:2*j+2] for row in both]
                result[task,arm] = stats(data,h["letters"])
        for kind in ("type","appearance"):
            result[kind,"lexical"] = any(
                words(s[kind])&words(t["effect"]) for s in d["answers"] for t in d["answers"])
        result["repair"] = sum(row["repair"] is not None for row in both)
        result["clearer"] = not any(i in ix for ix in FLAGS.values())
        result["source"] = d["source"]
        jobs.append(result)
    return jobs,h


def count(g,group):
    for task in FIELDS:
        base = "full" if task in TASK else "text"
        for arm in (("full","mean") if base=="full" else ("text",)):
            values = [d[task,arm] for d in g]
            row = dict(group=group,task=task,arm=arm,pairs=len(g))
            for k in ("valid","strict","stable","swaps","swap_ok","four","direction","tie"):
                row[k] = sum(t[k] for t in values)
            row["gap"] = np.mean([t["gap"] for t in values])
            row["hits"] = sum(sum(t["hit"]) for t in values)
            for k in ("hit","four","direction"):
                if arm=="mean":
                    delta = np.asarray([u[k] for u in values])-np.asarray([d[task,base][k] for d in g])
                    row[k+"_gain"] = int((delta>0).sum())
                    row[k+"_loss"] = int((delta<0).sum())
                    assert row[k+"_gain"]-row[k+"_loss"]==delta.sum()
            yield row


def links(g,group):
    for k in ("direction","four"):
        def change(d,task):
            return d[task,"mean"][k]-d[task,"full"][k]
        c = Counter((change(d,"appearance"),change(d,"type"),change(d,"effect")) for d in g)
        for (a,t,f),n in sorted(c.items()):
            yield dict(group=group,measure=k,appearance=a,type=t,effect=f,pairs=n)


def upstream(g,group):
    """Report the two visual endpoints within levels of the corresponding text control."""
    for field in ("appearance","type"):
        for measure in ("direction","four"):
            for passes in (False,True):
                sub = [d for d in g if bool(d["given_"+field,"text"]["four"])==passes]
                for before in ("full","mean"):
                    bins = Counter((d[field,before][measure],d["effect",before][measure]) for d in sub)
                    yield dict(group=group,field=field,measure=measure,text_pass=int(passes),
                               arm=before,pairs=len(sub),both=bins[1,1],upstream_only=bins[1,0],
                               effect_only=bins[0,1],neither=bins[0,0])


def main():
    ids = parents()
    g,h = collect(*ids[:2])
    def passed(d,kind):
        return d["given_"+kind,"text"]["four"]
    groups = dict(all=g,clearer=[d for d in g if d["clearer"]])
    for src in sorted({d["source"] for d in g}):
        groups[src] = [d for d in g if d["source"]==src]
    for kind in ("type","appearance"):
        groups[kind+"_text_pass"] = [d for d in g if passed(d,kind)]
    groups["both_pass"] = [d for d in g if passed(d,"type") and passed(d,"appearance")]
    groups["either_fail"] = [d for d in g if not (passed(d,"type") and passed(d,"appearance"))]
    groups["no_literal_overlap"] = [d for d in g if not any(
        d[k,"lexical"] for k in ("type","appearance"))]
    groups["outside_goods"] = [d for d in g if d["source"]!="GoodsAD"]
    scores = [r for tag,sub in groups.items() if sub for r in count(sub,tag)]
    table("scores.csv",scores)
    table("upstream.csv",[r for tag in ("all","clearer","outside_goods") for r in upstream(groups[tag],tag)])
    table("changes.csv",[r for tag,sub in groups.items() for r in links(sub,tag)])
    save("summary.json",dict(inputs=ids,n=len(g),repairs=sum(t["repair"] for t in g),
         checks=h["checks"],groups={k:len(v) for k,v in groups.items()}))


if __name__=="__main__":
    main()
