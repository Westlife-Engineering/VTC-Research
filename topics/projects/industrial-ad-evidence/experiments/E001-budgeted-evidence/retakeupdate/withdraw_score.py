"""RE02. Count literal stale tracking apart from other instability and small margins."""
from pathlib import Path
from statistics import mean,median
import unittest

from common import parent_file, read_jsonl, save, sha
from retakeupdate.read import prompts
from retakeupdate.score import parse
from retakeupdate.withdraw import ARMS, OO, WORDS, base, restore, previous, intervene, triple
from scorecard import parents, read, table

CUT = .10


def classify(before,after,c,a,b):
    x,y=before[c],after[c]
    return dict(change=before!=after, c_flip=x!=y, from_a=x==a and x!=y, to_b=y==b and x!=y,
                tracks=x==a and y==b, opposite=x==b and y==a,
                others_only=x==y and before!=after)


def movement(p,q,a,b):
    i,j=WORDS.index(a),WORDS.index(b)
    return (q[j]-q[i])-(p[j]-p[i])


def grade(g,alt,seq,ref,arm,task):
    c=g["role"][2]
    i,j,width=(0,c,3) if task=="code" else (1+c,0,1)
    a,b=g["words"][0][c],alt[c]
    ans=[u["answers"][i] for u in seq]
    trace=[u["trace"][task] for u in seq]
    for t,y in zip(trace,ans,strict=True):
        assert len(t["greedy"])==len(t["lead"])==len(y["tokens"])<=8
        assert (y["stop"]=="eos")== (y["tokens"][-1] in (151643,151645))
        assert len(t["scores"])==len(y["scores"])==len(WORDS)
    v,w=[parse(z,width) for z in ans]
    goal=g["goal"] if task=="code" else g["goal"][c]
    flags=classify(v,w,j,a,b)
    flip=flags["change"]
    replay=all(t["greedy"]==y["tokens"] for t,y in zip(trace,ans,strict=True))
    gap=min(min(t["lead"]) for t in trace)
    safe=replay and gap>CUT
    out=dict(uid=g["uid"],product=g["product"],arm=arm,task=task,before=v,after=w,goal=goal,
             source_a=a,source_b=b, min_gap=gap, **flags,
             raw_change=ans[0]["tokens"]!=ans[1]["tokens"],both_valid="-" not in v+w,
             a_right=v==goal,b_right=w==goal,gain=v!=goal and w==goal,loss=v==goal and w!=goal,
             repeat_drift=ans[0]["tokens"]!=ref["answers"][i]["tokens"],
             repeat_scores=ans[0]["scores"]!=ref["answers"][i]["scores"],
             replay_mismatch=not replay,flip_unstable=flip and not replay,
             flip_close=flip and replay and not safe,flip_clear=flip and safe,
             clear_tracks=flags["tracks"] and safe,
             clear_c=flags["c_flip"] and safe,clear_b=flags["to_b"] and safe,
             clear_gain=v!=goal and w==goal and safe,clear_loss=v==goal and w!=goal and safe)
    if task=="c":
        out["d1"]=movement(trace[0]["scores"],trace[1]["scores"],a,b)
        out["d4"]=movement(ans[0]["scores"],ans[1]["scores"],a,b)
    return out


def compact(rows):
    assert len(rows)==48
    key=rows[0]
    out=dict(arm=key["arm"],task=key["task"],n=len(rows))
    for name,val in key.items():
        if isinstance(val,bool):
            out[name]=sum(r[name] for r in rows)
    assert out["change"]==out["flip_close"]+out["flip_clear"]+out["flip_unstable"]
    for name in ("change","flip_clear","tracks"):
        out[name+"_products"]=len({r["product"] for r in rows if r[name]})
    if out["task"]=="c":
        d=[r["d1"] for r in rows]
        out.update(positive=sum(t>0 for t in d),negative=sum(t<0 for t in d),
                   mean=mean(d),median=median(d),
                   positive_both=sum(min(r["d1"],r["d4"])>CUT for r in rows),
                   negative_both=sum(max(r["d1"],r["d4"])<-CUT for r in rows),
                   max_batch_diff=max(abs(r["d1"]-r["d4"]) for r in rows))
    return out


def main():
    ids=parents()
    h=read(ids[0])
    assert h["n"]==48 and h["model"]=="3B" and h["prompts"]==prompts(False)
    prior,rows=previous(h["inputs"][0])
    assert h["words"]==list(WORDS) and h["tokens"]==prior["tokens"]
    assert h["slots"]==prior["slots"] and h["positions"]==prior["positions"]
    data=read_jsonl(parent_file(ids[0],"withdraw.jsonl"))
    rgbs={r["id"]:base(r) for r,_ in restore(read(OO)["inputs"][0])}
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                              pattern="test_retakeupdate*.py")
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    assert tests.wasSuccessful() and tests.testsRun>=6
    details=[]
    repeated=shifted=0
    for r,z in zip(rows,data,strict=True):
        g=r["case"]
        assert z["uid"]==g["uid"] and z["alt"]==intervene(g)
        x,y=z["records"]
        assert x["donor"]!=y["donor"] and x["images"][1:]==y["images"][1:]
        for ep,images in zip((x,y),triple(rgbs[g["id"]],g),strict=True):
            assert ep["images"]==[sha(im.tobytes()) for im in images]
            assert list(ep["arms"])==list(ARMS)
            for key in ep["images"]:
                if key in prior["images"]:
                    assert h["images"][key]==prior["images"][key]
        for arm in ARMS:
            u,v=x["arms"][arm],y["arms"][arm]
            ref=r["arms"][arm]
            assert ref["digest"]==u["digest"] and (u["digest"]==v["digest"])==(arm=="P")
            assert not u["changed"] and len(v["changed"])==dict(U=1,K=2,P=0)[arm]
            for l,m in zip(u["answers"],ref["answers"],strict=True):
                repeated+=int(l["tokens"]!=m["tokens"])
                shifted+=int(l["scores"]!=m["scores"])
            for task in ("code","c"):
                details.append(grade(g,z["alt"],(u,v),ref,arm,task))
    groups=[compact([r for r in details if r["arm"]==a and r["task"]==t])
            for t in ("code","c") for a in ARMS]
    table("withdraw.csv",groups)
    table("withdraw_detail.csv",details)
    save("summary.json",dict(inputs=ids,n=len(data),tests=tests.testsRun,cut=CUT,
                              repeats=48*3*4,token_drift=repeated,score_drift=shifted,
                              unique_old=len({z["records"][0]["images"][0] for z in data}),
                              unique_alt=len({z["records"][1]["images"][0] for z in data}),
                              unique_new=len({z["records"][0]["images"][1] for z in data})))


if __name__=="__main__":
    main()
