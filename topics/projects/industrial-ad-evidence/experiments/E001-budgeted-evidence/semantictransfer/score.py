"""OS03. Only the scorer sees boxes and gold types. Keep side, margin and generation distinct."""
import numpy as np

from common import expired,parent_file,read_jsonl,save
from handbook.panel import CHAPTERS,entries,retrieve
from handbook.score import prediction,margin
from multitask.release import BOX,load,geometry
from scorecard import dump_metrics,metric,parents,read,table
from semanticbudget.score import overlap
from semantictransfer.design import ARMS,KEYS,LIMIT,AXES,anchors,panel,prompts
from semantictransfer.link import relative


def targets(b,mode):
    geometry(b)
    assert mode in ("whole","center")
    boxes = np.asarray(b["gt_boxes"])
    result = {}
    for a,(axis,size) in enumerate(zip(AXES,(b["width"],b["height"]),strict=True)):
        lo,hi = boxes[:,a],boxes[:,a+2]
        if mode=="whole":
            left,right = (2*hi<=size).all(),(2*lo>=size).all()
        else:
            left,right = (5*(lo+hi)<=4*size).all(),(5*(lo+hi)>=6*size).all()
        if left or right:
            assert not (left and right)
            result[axis] = int(right)
    return result


def decode(ans):
    assert tuple(ans)==KEYS
    result = {}
    for name in (*AXES,"kind"):
        z = [ans[name+str(j)] for j in (0,1)]
        for r in z:
            assert len(r["scores"])==2 and np.isfinite(r["scores"]).all()
            assert 0<len(r["tokens"])<=LIMIT and (r["stop"]=="eos")== (r["tokens"][-1] in (151643,151645))
        result[name] = dict(p=[prediction(r,j,True) for j,r in enumerate(z)],
            loose=[prediction(r,j) for j,r in enumerate(z)],
            z=[margin(r,j) for j,r in enumerate(z)],tokens=sum(len(r["tokens"]) for r in z),
            caps=sum(r["stop"]!="eos" for r in z))
    return result


def collect(ids):
    _,labels,_ = retrieve(ids[0])
    label = {r["ticket"]:r for r in labels}
    boxes = load("mmad_bbox.json",BOX)
    book = entries()
    records,checks,meta = [],[],{}
    for rid in ids[3:]:
        h = read(rid)
        assert h["inputs"]==ids[:3] and h["grid"]==[[1,48,48]] and h["model"]=="7B"
        assert h["keys"]==list(KEYS) and h["arms"]==list(ARMS) and h["cap"]==LIMIT
        assert h["tokens"]==[32,33] and h["calls"]==len(ARMS)*h["n"]
        assert [(x["name"],x["index"],x["native"]) for x in h["checks"]]==[
                   (a,i,a=="full") for a in ARMS for i in (0,5)]
        checks.extend(h["checks"])
        jobs = panel(ids,h["phase"],h["part"])
        assert len(jobs)==h["n"] and {u["category"] for u,m in jobs}==set(h["meta"])
        for (u,levels),r in zip(jobs,read_jsonl(parent_file(rid,"out.jsonl")),strict=True):
            expired()
            c = u["category"]
            t = label[u["ticket"]]
            assert u["ticket"]==r["ticket"] and u["sha256"]==t["digest"]==r["digest"]
            assert c==t["category"]==r["category"] and t["defect"]==CHAPTERS[c][t["kind"]]
            info = h["meta"][c]
            assert info==meta.setdefault(c,info) and info["words"]==prompts(c,book)
            assert len(set(info["template"]))==6 and info["tokens"][::2]==info["tokens"][1::2]
            b = boxes[t["uid"]]
            assert geometry(b)[0]==t["boxes"]
            frac = overlap(b)
            assert tuple(r["arms"])==ARMS
            by = {}
            for a,s in r["arms"].items():
                coords = anchors(levels[a])
                assert coords==s["coords"] and len(coords)==(576 if a=="full" else 144)
                assert len(set(coords))==len(coords)
                by[a] = dict(answers=decode(s["answers"]),fine=frac[levels[a]==2].sum(),
                             layout=levels[a].reshape(6,6))
            records.append(dict(c=c,digest=t["digest"],phase=h["phase"],multi=t["boxes"]>1,
                       kind=t["kind"],repair=bool(r["repair"]),by=by,
                       **{mode:targets(b,mode) for mode in ("whole","center")}))
    assert len(records)==len({r["digest"] for r in records}) in (32,96)
    assert sum(r["phase"]=="pilot" for r in records)==32 and set(meta)==set(CHAPTERS)
    return records,dict(checks=len(checks),top=sum(u["top_match"] for u in checks),
        pair_diff=max(u["pair"] for u in checks),vocab_diff=max(u["diff"] for u in checks),
        repairs=sum(u["repair"] for u in records),text={c:v["tokens"] for c,v in meta.items()})


def pairs(items):
    return np.array([(i,j) for i,(p,x,y) in enumerate(items) for j,(q,t,w) in enumerate(items)
                     if x==t and p["c"]==q["c"] and y==0 and w==1],int).reshape(-1,2)


def contrast(items,arm,idx):
    y = np.array([y for r,k,y in items])
    v = [r["by"][arm]["answers"][k] for r,k,y in items]
    p = np.array([q["p"] for q in v])
    z = np.array([q["z"] for q in v])
    correct = p==y[:,None]
    m = z*(1-2*y[:,None])
    g = z[idx[:,0]]-z[idx[:,1]]
    same = np.array([items[i][0]["kind"]==items[j][0]["kind"] for i,j in idx],bool)
    direction = (g>0).all(1)
    both = correct.all(1)
    data = dict(hit=correct.sum(),invalid=(p<0).sum(),caps=sum(w["caps"] for w in v),
        relaxed=(np.array([q["loose"] for q in v])==y[:,None]).all(1).sum(),
        tokens=sum(w["tokens"] for w in v),both=both.sum(),neither=(~correct).all(1).sum(),
        correct0=both[y==0].sum(),correct1=both[y==1].sum(),
        margin=m.mean(),aligned=(m>0).all(1).sum(),ties=(m==0).sum(),
        gap=g.mean()/2 if len(g) else "",direction=direction.sum(),pair_ties=(g==0).sum(),
        large_direction=(g>.125).all(1).sum(),large_negative=(g<-.125).all(1).sum(),
        four=both[idx].all(1).sum(),matched=same.sum(),matched_dir=direction[same].sum())
    return dict(both=both,direction=direction),data


def change(s,ref):
    result = {}
    for k,new in s.items():
        old = ref[k]
        result[k+"_gain"] = (new&~old).sum()
        result[k+"_loss"] = (~new&old).sum()
    return result


def spatial(items,arm):
    # Box-free at inference. A mechanical vote of fine cells tests whether placement itself carries side.
    votes,ties = [],0
    fine,hit = [],[]
    for r,k,y in items:
        s = r["by"][arm]
        n = (s["layout"]==2).sum(axis=0 if k=="x" else 1)
        d = (n[:3].sum()-n[3:].sum())*(1-2*y)
        votes.append(d>0)
        ties += int(d==0)
        fine.append(s["fine"])
        hit.append(s["answers"][k]["p"]==[y,y])
    return dict(fine=np.mean(fine),votes=sum(votes),vote_tie=ties,
        vote_acc=(sum(votes)+.5*ties)/len(items),touched=sum(x>0 for x in fine),
        touched_right=sum(x>0 and h for x,h in zip(fine,hit)))


def joint(rows,arm):
    valid = [r for r in rows if r["whole"]]
    place,kind = [],[]
    for r in valid:
        q = r["by"][arm]["answers"]
        place.append(all(q[k]["p"]==[y,y] for k,y in r["whole"].items()))
        kind.append(q["kind"]["p"]==[r["kind"]]*2)
    return np.array(place,bool),np.array(kind,bool)


def evaluate(records):
    answers,moves,work,region = [],[],[],[]
    for phase in (("pilot","rest","all") if len(records)==96 else ("pilot",)):
        sub = [r for r in records if phase=="all" or r["phase"]==phase]
        for group in (("all",*CHAPTERS) if phase=="all" else ("all",)):
            expired()
            rows = [r for r in sub if group in ("all",r["c"])]
            base = dict(phase=phase,group=group)
            for task in ("kind","whole","x","y","center"):
                if task=="kind":
                    items = [(r,"kind",r["kind"]) for r in rows]
                else:
                    items = [(r,k,y) for r in rows for k,y in r["center" if task=="center" else "whole"].items()
                             if task not in AXES or task==k]
                if not items:
                    continue
                idx = pairs(items)
                meta = dict(**base,task=task,n=len(items),images=len({r["digest"] for r,k,y in items}),
                            low=sum(y==0 for r,k,y in items),multi=sum(r["multi"] for r,k,y in items),pairs=len(idx))
                stats = {}
                for a in ARMS:
                    stats[a],out = contrast(items,a,idx)
                    answers.append(dict(**meta,arm=a,**out))
                    if task=="whole":
                        region.append(dict(**meta,arm=a,**spatial(items,a)))
                for a,b in [(a,"uniform") for a in ARMS if a!="uniform"]+[("semantic",a) for a in ARMS if a not in ("uniform","semantic")]:
                    moves.append(dict(**meta,arm=a,ref=b,**change(stats[a],stats[b])))
            x,y = joint(rows,"uniform")
            for a in ARMS:
                s,t = joint(rows,a)
                work.append(dict(**base,arm=a,n=len(x),position=s.sum(),kind=t.sum(),joint=(s&t).sum(),
                    p_gain=(s&~x).sum(),p_loss=(x&~s).sum(),k_gain=(t&~y).sum(),k_loss=(y&~t).sum(),
                    joint_gain=(s&t&~(x&y)).sum(),joint_loss=(x&y&~(s&t)).sum(),
                    to_position=(s&~x&~t&y).sum(),to_kind=(x&~s&t&~y).sum()))
    return dict(answers=answers,moves=moves,joint=work,region=region)


def tables(ids):
    # Three immutable inputs followed by one pilot or all three Qwen shards.
    # Full scoring also takes OS01 grade plus LLaVA pilot and optionally rest.
    assert len(ids) in (4,8,9)
    rows,audit = collect(ids[:6])
    out = evaluate(rows)
    if len(ids)>6:
        out["association"] = relative(rows,[*ids[:2],*ids[6:]])
    return out,dict(inputs=ids,n=len(rows),**audit)


def main():
    ids = parents()
    out,summary = tables(ids)
    for name,data in out.items():
        table(name+".csv",data)
    dump_metrics([metric("OS03 "+u["phase"]+" "+u["task"],"mmad",u["arm"],"both orders correct",
                      u["both"],"count","answers.csv") for u in out["answers"]
                 if u["group"]=="all" and u["task"] in ("kind","whole")])
    save("summary.json",summary)


if __name__=="__main__":
    main()
