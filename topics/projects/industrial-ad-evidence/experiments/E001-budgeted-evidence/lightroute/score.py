"""RC. Score only after frozen RGB predictions. No geometry is supplied to the reader."""
import sys
import numpy as np
from common import auc,expired,parent_file,read_jsonl,save
from crossdata.records import CATS,V03
from lightroute.design import ASSET,D45,ARMS,QUESTIONS,WORDS,LIGHTS,panel
from scorecard import parents,read,table
from vten.maskaudit import masks


def geometry(r):
    if not r["label"]:
        return [None,None],None
    w,h = r["width"],r["height"]
    y,x = np.divmod(masks(r),w)
    target = []
    for z,n in ((x,w),(y,h)):
        frac = np.mean(2*z+1>=n)
        target.append(1 if frac>=.9 else 0 if frac<=.1 else None)
    grid = ((2*y+1)*7//(2*h))*7 + ((2*x+1)*7//(2*w))
    return target,np.bincount(grid,minlength=49)/len(x)


def read_pred(run,part,mode):
    meta = read(run)
    assert (meta["mode"],meta["part"])==(mode,part)
    assert meta["inputs"][:3]==[V03,ASSET,D45]
    cfg = read(run,"config.json")
    assert cfg["model"]=="Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dataset"]=="MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7"
    assert tuple(meta["words"])==WORDS and tuple(meta["prompts"])==QUESTIONS and meta["cap"]==1
    methods = ("full",) if mode=="native" else ARMS if mode=="route" else ("full",*ARMS)
    rows = panel(part)
    predictions = read_jsonl(parent_file(run,"pred.jsonl"))
    assert [p["id"] for p in predictions]==[r["id"] for r in rows]
    assert meta["n"]==len(rows) and meta["calls"]==len(rows)*len(methods)
    if mode!="native":
        from reallocateqa.plan import pieces
        from lightroute.routes import routes
        plans = routes(part)
    for p,r in zip(predictions,rows,strict=True):
        assert p["rgb"]==r["rgb_sha256"] and tuple(p["arms"])==methods
        if mode!="native":
            assert p["plans"]==plans[r["id"]]
            assert p["arms"]["repeat"]["selected"]==p["arms"]["own"]["selected"]
        for k,a in p["arms"].items():
            ix = a["selected"]
            assert sorted(set(ix))==ix and len(ix)==(196 if k=="full" else 49)
            if k=="full":
                assert a["content"]==p["visual"]
            elif k=="mean":
                assert ix==[i*28+j*2 for i in range(7) for j in range(7)]
            else:
                plan = p["plans"]["own" if k=="repeat" else k]
                assert ix==[span[0] for span,block in pieces(plan,"hot")]
            assert len(a["answers"])==3
            for ans in a["answers"]:
                assert len(ans["tokens"])==1 and len(ans["scores"])==6
                assert np.isfinite(ans["scores"]).all()
                if ans["tokens"][0] in meta["tokens"]:
                    j = meta["tokens"].index(ans["tokens"][0])
                    assert ans["raw"]==WORDS[j] and ans["scores"][j]==max(ans["scores"])
    print(run,meta["checks"],sum(bool(p["repair"]) for p in predictions))
    assert all(c["name"]!="full" or c["native"] for c in meta["checks"])
    return rows,predictions


def records(part,native,route=None):
    rows,pred = read_pred(native,part,"joint" if part=="rest" else "native")
    if route:
        _,comp = read_pred(route,part,"route")
        for p,q in zip(pred,comp,strict=True):
            assert all(p[k]==q[k] for k in ("id","rgb","pixels","visual","templates","repair"))
            p.update(plans=q["plans"])
            p["arms"].update(q["arms"])
    for start in range(0,len(rows),2):
        expired()
        both = rows[start:start+2]
        assert tuple(r["source_lighting"] for r in both)==LIGHTS and both[0]["group"]==both[1]["group"]
        (a,h),(b,g) = map(geometry,both)
        target = [x if x==y else None for x,y in zip(a,b,strict=True)] + [int(both[0]["label"])]
        for i,weights in enumerate((h,g)):
            r,p = rows[start+i],pred[start+i]
            for name,arm in p["arms"].items():
                row = dict(part=part,product=r["product"],light=LIGHTS[i],arm=name,group=r["group"],
                           tiny=int(r["tiny"]),label=target[2])
                if name in ("own","cross","other"):
                    z = p["plans"][name]
                    row["overlap"] = len(set(z["hot"]) & set(p["plans"]["own"]["hot"]))/4
                    if weights is not None:
                        row.update(fine=weights[z["hot"]].sum(),coarse=weights[np.ravel(z["coarse"])].sum())
                for j,y in enumerate(target):
                    if y is None:
                        continue
                    ans = arm["answers"][j]
                    word = ans["raw"].strip().lower()
                    lo,hi = WORDS[2*j:2*j+2]
                    choice = {lo.lower():0,hi.lower():1}.get(word,-1)
                    diff = ans["scores"][2*j+1]-ans["scores"][2*j]
                    yield dict(**row,task="xyD"[j],y=y,choice=choice,diff=diff,ok=int(choice==y))


def rank(rows):
    vals = []
    for cat in CATS:
        for task in ("x","y","D"):
            group = [r for r in rows if r["product"]==cat and r["task"]==task]
            labels = [r["y"] for r in group]
            if len(set(labels))==2:
                vals.append(auc([r["diff"] for r in group],labels))
    return len(vals),round(float(np.mean(vals)),5) if vals else None


def stats(rows):
    loc = [r for r in rows if r["task"]!="D"]
    det = [r for r in rows if r["task"]=="D"]
    pos = [r for r in det if r["label"]]
    neg = [r for r in det if not r["label"]]
    strata,loc_auc = rank(loc)
    _,det_auc = rank(det)
    out = dict(scenes=len(det),questions=len(loc),correct=sum(r["ok"] for r in loc),
               valid=sum(r["choice"]>=0 for r in loc),first=sum(r["choice"]==0 for r in loc),
               truth_first=sum(r["y"]==0 for r in loc),strata=strata,side_auc=loc_auc,
               pos=len(pos),hits=sum(r["choice"]==1 for r in pos),neg=len(neg),
               fp=sum(r["choice"]==1 for r in neg),det_valid=sum(r["choice"]>=0 for r in det),alarm_auc=det_auc)
    out["side_scenes"] = len({(r["product"],r["group"]) for r in loc})
    for k in ("fine","coarse","overlap"):
        if pos and k in pos[0]:
            data = det if k=="overlap" else pos
            out[k] = round(float(np.mean([r[k] for r in data])),5)
            if k=="fine":
                visible = {(r["product"],r["group"]) for r in loc}
                subset = [r[k] for r in data if (r["product"],r["group"]) in visible]
                out["side_fine"] = round(float(np.mean(subset)),5) if subset else None
    return out


def main():
    mode, = sys.argv[1:]
    ids = parents()
    assert ids[:3]==[V03,ASSET,D45]
    assert mode in ("native","pilot","all")
    jobs = [("pilot",ids[3])] if mode=="native" else [("pilot",ids[3],ids[4])]
    if mode=="all":
        jobs.append(("rest",ids[5]))
    rows = [r for job in jobs for r in records(*job)]
    table("detail.csv",rows)
    results = []
    for sample in (["all","pilot","rest"] if mode=="all" else ["pilot"]):
        for cat in ("all",*CATS) if sample!="pilot" or mode!="all" else ("all",):
            for light in LIGHTS:
                for name in (("full",) if mode=="native" else ("full",*ARMS)):
                    sel = [r for r in rows if (sample=="all" or r["part"]==sample)
                           and (cat=="all" or r["product"]==cat) and r["light"]==light and r["arm"]==name]
                    results.append(dict(split=sample,product=cat,light=light,arm=name,**stats(sel)))
    table("answers.csv",results)
    if mode!="native":
        from lightroute.changes import contrasts,factorial
        samples = {"all":rows,"rest":[r for r in rows if r["part"]=="rest"]} if mode=="all" else {}
        samples["pilot"] = [r for r in rows if r["part"]=="pilot"]
        for key,func in (("changes",contrasts),("factorial",factorial)):
            table(key+".csv",[dict(split=s,**d) for s,x in samples.items() for d in func(x)])
    save("summary.json",dict(mode=mode,inputs=ids,n=len(rows),overall=[x for x in results if x["product"]=="all"]))


if __name__=="__main__":
    main()
