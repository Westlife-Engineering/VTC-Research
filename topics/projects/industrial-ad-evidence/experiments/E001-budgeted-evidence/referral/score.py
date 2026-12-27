"""RF01–02. A reference should select the right item and locate the right mark."""
from collections import Counter
import sys
import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from pointqa.boxrules import center,evaluate,parse_box,area
from referral.panel import MODES,SIDE,questions,restore
from scorecard import parents,read,table,dump_metrics,metric

WIDTHS=("full","mean")


def place(truth,side):
    assert side in (0,1)
    assert truth and all(0<=x<u<=1 and 0<=y<v<=1 for x,y,u,v in truth)
    return [((x+side)/2,.25+y/2,(u+side)/2,.25+v/2) for x,y,u,v in truth]


def evaluate_one(a,truth,slot,tile=None):
    reason,box=parse_box(a["raw"],a["stop"],SIDE if tile is None else SIDE//2)
    if tile is not None and box is not None:
        box,=place([box],tile)
    xy=center(box)
    hit,gap,iou,overlap,half=evaluate(box,truth[slot])
    other=evaluate(box,truth[1-slot])[0]
    right=int(xy is not None and xy[0]>=.5)
    side=int(xy is not None and right==slot)
    panel=int(side and .25<=xy[1]<.75)
    assert hit<=panel<=side and other+side<=1
    return dict(valid=int(reason=="ok"),reason=reason,side=side,panel=panel,hit=hit,wrong=other,
                gap=gap,overlap=overlap,iou=iou,half=half,area=area(box),
                right=right,tokens=len(a["tokens"]),box=box)


def verify(d,out,question=questions):
    assert out["uid"]==d["uid"] and len(out["layouts"])==2
    x,y=out["layouts"]
    assert x["prompts"]==y["prompts"] and x["templates"]==y["templates"] and x["canvas"]!=y["canvas"]
    for b,p in enumerate((x,y)):
        raw=question(d,b)
        dig={k:sha(q.encode()) for k,q in raw.items()}
        expected=sorted(set(dig.values()))
        assert p["flip"]==b and p["prompts"]==expected
        assert p["route"]=={k:expected.index(s) for k,s in dig.items()}
        n=len(expected)
        assert len(p["templates"])==len(set(p["templates"]))==len(p["words"])==n
        for width,size in zip(WIDTHS,(576,144),strict=True):
            a=p["arms"][width]
            assert a["n"]==size and len(a["answers"])==n


def load(ids,part,question=questions,name="listened.jsonl"):
    rows=restore(ids[0],part)
    assert part in ("pilot","rest") and len(rows)==(16 if part=="pilot" else 32)
    data={}
    for uid in ids[1:]:
        h=read(uid)
        if h.get("inputs",[None])[0]!=ids[0] or h.get("part")!=part or "shard" not in h:
            continue
        assert h["model"]=="7B" and len(h["checks"])==2
        path=parent_file(uid,name)
        assert sha(path.read_bytes())==h["digest"]
        sub=read_jsonl(path)
        expected=rows if h["shard"]=="all" else rows[int(h["shard"])::2]
        assert len(sub)==len(expected)==h["n"]
        for d,out in zip(expected,sub,strict=True):
            expired()
            verify(d,out,question)
            assert d["uid"] not in data
            data[d["uid"]]=out
    assert len(data)==len(rows)
    return [(d,data[d["uid"]]) for d in rows]


def collect(d,out):
    data={}
    for width in WIDTHS:
        for mode in MODES:
            block=[]
            for b,p in enumerate(out["layouts"]):
                truth=[place(d["items"][s^b]["boxes"],s) for s in (0,1)]
                pair=[]
                for j in (0,1):
                    k=mode+str(j)
                    ans=p["arms"][width]["answers"][p["route"][k]]
                    pair.append(evaluate_one(ans,truth,j^b))
                block.append(pair)
            data[mode,width]=block
    return data


def groups(d):
    collision=lambda k:d["items"][0]["notes"][k]==d["items"][1]["notes"][k]
    label="".join("same" if collision(k) else "diff" for k in ("own.F","own.M"))
    return ("all",label,"bothSingle" if all(len(r["boxes"])==1 for r in d["items"]) else "multi",d["category"])


def bits(block,key,unit):
    a=np.array([[x[key] for x in row] for row in block],int)
    if unit=="reply":
        return a.flatten()
    if unit=="layout":
        return a.min(1)
    if unit=="target":
        return a.min(0)
    assert unit=="scene"
    return a.min(keepdims=True).flatten()


def contrasts():
    for w in WIDTHS:
        for a,b in (("own.F","own.M"),("peer.F","peer.M"),("peer.F","own.F"),("peer.M","own.M"),
                    ("own.F","name"),("own.M","name"),("name","side"),("own.F","side")):
            yield (a,w),(b,w)
    for m in MODES:
        yield (m,"full"),(m,"mean")


def summaries(sub,group):
    n=len(sub)
    for mode in MODES:
        for width in WIDTHS:
            key=(mode,width)
            blocks=[z[key] for d,z in sub]
            flat=[x for g in blocks for row in g for x in row]
            reasons=Counter(x["reason"] for x in flat)
            total={k:sum(x[k] for x in flat) for k in
                   ("valid","right","side","panel","hit","wrong","overlap","half","tokens")}
            avg={k:np.mean([x[k] for x in flat]) for k in ("iou","area","gap")}
            joint={k+"_"+unit:sum(int(bits(g,k,unit).sum()) for g in blocks) for k in ("panel","hit")
                   for unit in ("layout","target","scene")}
            same=sum(questions(d,0)[mode+"0"]==questions(d,0)[mode+"1"] for d,z in sub)
            assert joint["panel_scene"]<=n-same and joint["hit_scene"]<=joint["panel_scene"]
            equal=sum(g[b][0]["box"]==g[b][1]["box"] and g[b][0]["valid"] for g in blocks for b in (0,1))
            yield dict(group=group,n=n,source=mode,reader=width,replies=len(flat),same=same,equal=equal,
                **total,**avg,**joint,**{"bad_"+k:reasons[k] for k in
                ("cap","non_json","schema","syntax","range","reverse","empty")})


def compare(sub,group):
    for left,right in contrasts():
        for k in ("panel","hit"):
            for unit in ("reply","scene"):
                def count(side):
                    return np.concatenate([bits(z[side],k,unit) for d,z in sub])
                a,b=count(left),count(right)
                yield dict(group=group,old="/".join(left),new="/".join(right),measure=k,unit=unit,
                      n=len(a),before=sum(a),after=sum(b),gain=sum(b>a),loss=sum(a>b),both=sum(a*b))


def main():
    ids=parents()
    part=sys.argv[1]
    data=load(ids,part)
    records=[(d,collect(d,out)) for d,out in data]
    rows=[]
    changes=[]
    for g in sorted({g for d,z in records for g in groups(d)}):
        sub=[(d,z) for d,z in records if g in groups(d)]
        rows.extend(summaries(sub,g))
        if g=="all" or g.startswith(("same","diff")):
            changes.extend(compare(sub,g))
    counts=[dict(scenes=len(records),layouts=2*len(records),
             repaired=sum(bool(y["repair"]) for _,p in data for y in p["layouts"]),
             questions=sum(len(y["prompts"]) for _,p in data for y in p["layouts"]),
             calls=sum(read(i).get("calls",0) for i in ids[1:] if read(i).get("part")==part))]
    for suffix,rs in (("quality",rows),("changes",changes),("audit",counts)):
        table(suffix+".csv",rs)
    dump_metrics([metric("refer",part,r["source"]+"_"+r["reader"],k,r[k],"count","quality.csv")
                  for r in rows if r["group"]=="all" for k in ("panel","hit","wrong","panel_scene","hit_scene")])
    save("summary.json",dict(inputs=ids,part=part,stats=counts,all=[r for r in rows if r["group"]=="all"]))


if __name__=="__main__":
    main()
