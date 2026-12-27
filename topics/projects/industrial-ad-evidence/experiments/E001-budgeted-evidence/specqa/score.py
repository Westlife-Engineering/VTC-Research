"""NT01. Keep the six originals as clusters across all sample-item comparisons."""
import runpy
import json
from collections import Counter,defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from batchcode.read import WORDS
from common import ROOT,expired,parent_file,read_jsonl,save,sha
from contrast.assets import directory
from scorecard import dump_metrics,metric,parents,read,table
from specqa.design import BITS,CASES,K,LAYOUTS,QUESTIONS,SIDES,targets,parse

PAIR=("direct","invert","all4","reference","item","copy4","external","cancellation",
      "readable_miss","match_copy","pass4","score4","invconsistent","side_identical")
DIRECT=("correct","called_yes","strict","legal","margin","rank","first","is_yn","loaded")
EDGE=("valid","right_flip","wrong_flip","irrelevant_flip","invariant","strong",
      "up","down","tie","shift","noise","correct_copy_flip")
CONTRASTS=(("FF","MF"),("FF","FM"),("FF","MM"),("MF","FM"),("MM","MF"),("MM","FM"),
           ("MM","RM"),("MM","MR"),("RM","FM"),("MR","MF"),("MM","RR"),("RR","FF"),
           ("FF","RF"),("FF","FR"),("RF","MF"),("FR","FM"),("FF","XF"),("FF","FX"))


def verify(h,run):
    panel,assets,anchor=h["inputs"][:3]
    assert tuple(h["layouts"])==LAYOUTS and tuple(h["prompts"])==QUESTIONS
    assert tuple(h["words"])==WORDS and h["n"]==96 and h["encodes"]==24 and h["cap"]==8
    assert h["calls"]==96*len(LAYOUTS)*len(h["groups"])+1
    assert sorted(sum(h["groups"],[]))==list(range(8))
    assert len(h["checks"])==2*len(LAYOUTS)
    assert all(h["positions"][a]==h["positions"][a.replace("R","F")] for a in LAYOUTS)
    assert read(anchor)["model"]==h["model"] and read(anchor)["inputs"][0]==panel
    design={x["id"]:x for x in read_jsonl(parent_file(panel,"design.jsonl"))}
    single={z["image"]:z for z in read_jsonl(parent_file(anchor,"runs.jsonl")) if z["size"]==24}
    raw=read_jsonl(parent_file(run,"qa.jsonl"))
    assert len(single)==24 and len(design)==6 and len(raw)==96
    cache={}
    for r in raw:
        assert tuple(r["arms"])==LAYOUTS and all(len(v)==8 for v in r["arms"].values())
        d=design[r["id"]]
        assert d["product"]==r["product"]
        for img,b in zip(r["images"],r["case"],strict=True):
            assert BITS[b]==tuple(img["selection"])
            assert img==cache.setdefault((r["id"],b),img)
            u=single[img["image"]]
            assert u["id"]==r["id"] and u["selection"]==img["selection"]
            assert all(img["hashes"][k]["content"]==u["arms"][a]["content"]
                       for k,a in (("F","full"),("M","mean")))
            assert img["hashes"]["F"]["ix"]==img["hashes"]["R"]["ix"]
    assert len(cache)==24
    return raw,single,design


def evaluate(meta,answers,truth,tokens):
    pred=[parse(y,k>=4) for k,y in enumerate(answers)]
    good=[int(x==y) for x,y in zip(pred,truth,strict=True)]
    copy=all(good[4:])
    external=[]
    for side in range(2):
        u,v=pred[4+side],pred[6+side]
        external.append("" if not u or not v else "Yes" if u==v else "No")
    derived=all(external[s]==truth[2*s] for s in range(2))
    assert not copy or derived
    out=[]
    for q,y in enumerate(answers[:4]):
        yes,no=y["scores"][:2]
        direction=1 if truth[q]=="Yes" else -1
        signed=(yes-no)*direction
        first=y["tokens"][0]
        out.append(dict(**meta,q=q,side=SIDES[q//2],reverse=q%2,gold=truth[q],output=pred[q],
            raw=y["raw"],score=yes-no,margin=signed,rank=1 if signed>0 else .5 if signed==0 else 0,
            first=int(first==tokens[int(direction==-1)]),is_yn=int(first in tokens[:2]),
            correct=good[q],strict=int(bool(parse(y,strict=True))),legal=int(bool(pred[q])),
            called_yes=int(pred[q]=="Yes"),loaded=int(good[4+q//2] and good[6+q//2])))
    same=all(good[:4])
    pair=dict(**meta,direct=int(all(good[0:4:2])),invert=int(all(good[1:4:2])),all4=int(same),
        reference=int(all(good[4:6])),item=int(all(good[6:])),copy4=int(copy),external=int(derived),
        cancellation=int(derived and not copy),readable_miss=int(copy and not same),
        match_copy=int(all(external[j] and external[j]==pred[2*j] for j in range(2))),
        pass4=int(all(good)),score4=int(all(q["margin"]>0 for q in out)),
        invconsistent=int(all(q["legal"] for q in out) and pred[0]!=pred[1] and pred[2]!=pred[3]),
        side_identical=int(bool(pred[0]) and pred[0]==pred[2]),
        gold=" ".join(truth),actual=" ".join(q or "?" for q in pred),
        digit_tokens=sum(len(y["tokens"]) for y in answers[4:]),
        check_tokens=sum(len(y["tokens"]) for y in answers[:4]))
    return pair,out,pred


def switches(cases):
    edges=[]
    for role in (0,1):
        for idx,ans in cases.items():
            i,j=idx
            for side in (0,1):
                # Each edge is directed from an agreement to a disagreement.
                if BITS[i][side]!=BITS[j][side]:
                    continue
                alt=list(idx)
                alt[role]^=2>>side
                diff=cases[tuple(alt)]
                active=4+2*role+side
                for rev in (0,1):
                    q=side*2+rev
                    aq,bq=ans[1][q],diff[1][q]
                    assert aq["gold"]!=bq["gold"]
                    clean,disturbed=ans[1][q^2],diff[1][q^2]
                    assert clean["gold"]==disturbed["gold"]
                    move=aq["margin"]+bq["margin"]
                    valid=aq["legal"] and bq["legal"]
                    edges.append(dict(product=aq["product"],arm=aq["arm"],role=("sample","test")[role],
                        i=i,j=j,side=SIDES[side],reverse=rev,valid=int(valid),
                        right_flip=int(aq["correct"] and bq["correct"]),
                        wrong_flip=int(valid and not aq["correct"] and not bq["correct"]),
                        irrelevant_flip=int(clean["legal"] and disturbed["legal"] and
                                            clean["output"]!=disturbed["output"]),
                        invariant=int(clean["correct"] and disturbed["correct"]),
                        strong=int(ans[0]["all4"] and diff[0]["all4"]),
                        up=int(move>0),down=int(move<0),tie=int(move==0),shift=move,
                        noise=abs(clean["score"]-disturbed["score"]),
                        correct_copy_flip=int(ans[2][active]==aq["gold_codes"][active-4] and
                                              diff[2][active]==bq["gold_codes"][active-4])))
    assert len(edges)==64
    return edges


def location(cases):
    out=[]
    for role in ("sample","test"):
        for fixed in range(4):
            def choose(mask):
                case=(fixed^mask,fixed) if role=="sample" else (fixed,fixed^mask)
                return cases[case]
            left,right=choose(2),choose(1)
            for rev in (0,1):
                def contrast(z):
                    return (z[1][rev]["score"]-z[1][rev+2]["score"])*(1-2*rev)
                a,b=contrast(left),contrast(right)
                flag="invert" if rev else "direct"
                out.append(dict(product=left[0]["product"],arm=left[0]["arm"],role=role,
                    fixed=fixed,reverse=rev,left=a,right=b,dd=b-a,up=int(b>a),tie=int(b==a),
                    both=int(a<0<b),direct=int(left[0][flag] and right[0][flag]),
                    complete=int(left[0]["all4"] and right[0]["all4"])))
    return out


def reduce_group(rows,keys):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in keys})


def summarize(rows,keys,fields):
    grouped=defaultdict(list)
    for r in rows:
        for group in fields:
            cond=tuple((k,r[k]) for k in group)
            grouped[(r["arm"],cond)].append(r)
    return [dict(arm=a,level=".".join(k for k,v in cond) or "all",**dict(cond),
             **reduce_group(rs,keys)) for (a,cond),rs in grouped.items()]


def contrasts(cases):
    out=[]
    for a,b in CONTRASTS:
        for level in ("all","single"):
            for k in ("all4","direct","copy4","external","reference","item","score4"):
                deltas=Counter()
                v=[]
                for prod in cases:
                    deltas[prod]=0
                    for c in CASES:
                        x,y=(cases[prod][arm][c][0] for arm in (a,b))
                        if level=="single" and x["changed"]!=1:
                            continue
                        d=y[k]-x[k]
                        deltas[prod]+=d
                        v.append(d)
                out.append(dict(base=a,arm=b,subset=level,key=k,n=len(v),gain=v.count(1),lost=v.count(-1),
                    delta=sum(v),low=min(sum(v)-d for d in deltas.values()),high=max(sum(v)-d for d in deltas.values()),
                    pos=sum(d>0 for d in deltas.values()),neg=sum(d<0 for d in deltas.values())))
    return out


def main():
    run,=parents()
    h=read(run)
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_specqa.py"))
    for k,v in tests.items():
        if k.startswith("test_"):
            v()
    # Only compare SHA256 to the interrupted launch. Do not ingest its output as cases.
    replay={}
    if len(h["inputs"])>3:
        failed,=h["inputs"][3:]
        root=ROOT/"runs"/failed
        record=json.loads((root/"run.json").read_bytes())
        assert record["status"]=="incomplete" and record["tag"]=="NT01-panel3"
        recorded=json.loads((root/"artifacts.json").read_bytes())["qa.jsonl"]["sha256"]
        assert sha((root/"qa.jsonl").read_bytes())==recorded
        current=sha(parent_file(run,"qa.jsonl").read_bytes())
        replay=dict(interrupted=failed,first_sha256=recorded,retry_sha256=current,equal=current==recorded)
    raw,single,design=verify(h,run)
    tokenizer=AutoTokenizer.from_pretrained(directory(h["model"]),local_files_only=True)
    solo=[]
    for im,old in single.items():
        t=targets(*([BITS.index(tuple(old["selection"]))]*2),design[old["id"]]["codes"])
        for a,mode in (("F","full"),("M","mean")):
            pred=[parse(z,copy=True) for z in old["arms"][mode]["answers"][:2]]
            solo.append(dict(arm=a,product=design[old["id"]]["product"],image=im,correct=int(tuple(pred)==t[4:6])))
    cases=defaultdict(lambda:defaultdict(dict))
    pairs=[];checks=[];edges=[];places=[];null={}
    for x in raw:
        expired()
        i,j=x["case"]
        truth=targets(i,j,design[x["id"]]["codes"])
        p=x["product"]
        for a,ans in x["arms"].items():
            if "X" in a:
                key=(a,p,i if a[1]=="X" else j)
                assert ans==null.setdefault(key,ans)
            for t in ans:
                assert tokenizer.decode(t["tokens"],skip_special_tokens=True)==t["raw"]
                assert (t["tokens"][-1] in (151643,151645))==(t["stop"]=="eos")
                assert len(t["tokens"])<=8 and len(t["scores"])==len(WORDS)
            meta=dict(product=p,i=i,j=j,arm=a,k=K[a[0]]+K[a[1]],changed=sum(truth[q]=="No" for q in (0,2)),
                      gold_codes=truth[4:])
            z=evaluate(meta,ans,truth,h["tokens"])
            pairs.append(z[0]);checks.extend(z[1])
            cases[p][a][i,j]=z
    assert len(null)==48 and len(cases)==6
    for p in cases:
        for a in LAYOUTS:
            assert tuple(cases[p][a])==CASES
            edges.extend(switches(cases[p][a]))
            places.extend(location(cases[p][a]))
    summary=summarize(pairs,PAIR,[(),("product",),("changed",),("product","changed")])
    fields=summarize(checks,DIRECT,[(),("side",),("reverse",),("side","reverse"),("gold","reverse"),
        ("changed","reverse"),("product","reverse")])
    flips=summarize(edges,EDGE,[("role","reverse"),("role","side","reverse"),("role","product","reverse")])
    locations=summarize(places,("dd","up","tie","both","direct","complete"),[("role","reverse"),("role","product","reverse")])
    table("locations.csv",locations)
    table("contrasts.csv",places)
    for x in flips:
        if (x["arm"]=="XF" and x["role"]=="sample") or (x["arm"]=="FX" and x["role"]=="test"):
            assert x["tie"]==x["n"] and x["right_flip"]==x["irrelevant_flip"]==0
    for name,rows in (("solo",solo),("checks",checks),("pairs",pairs),("edges",edges),("groups",summary),
                      ("questions",fields),("flips",flips),("effects",contrasts(cases))):
        table(name+".csv",rows)
    dump_metrics([metric("specqa","trainfit",r["arm"],k,r[k],"pairs","groups.csv")
        for r in summary if r["level"]=="all" for k in ("direct","all4","copy4","external","score4")])
    save("summary.json",dict(inputs=parents(),n=96,products=6,layouts=LAYOUTS,model=h["model"],tests=True,
        replay=replay,positions=len(h["positions"]),controls=len(null),answers=len(checks)*2,solo={a:sum(x["correct"]
        for x in solo if x["arm"]==a) for a in ("F","M")},cap=sum(z["stop"]=="cap" for r in raw
        for a in r["arms"].values() for z in a),tokens=sum(x["check_tokens"]+x["digit_tokens"] for x in pairs)))


if __name__=="__main__":
    main()
