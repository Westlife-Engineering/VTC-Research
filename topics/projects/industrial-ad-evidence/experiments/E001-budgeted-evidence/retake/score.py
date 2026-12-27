"""OO01. Separate abstention, explicit acquisition, correctness with visible information, and lucky guesses."""
from itertools import product

import numpy as np

from batchcode.design import SIDES,restore
from batchcode.score import interpret
from common import expired,save,parent_file,read_jsonl
from retake.panel import CONDITIONS,load,LEVEL
from retake.read import ARMS,WORDS,CAP,prompts
from scorecard import dump_metrics,metric,parents,read,table

TASKS = (*SIDES,"compare")
MEANING = {"R":"R","S":"Same","D":"Different"}
STRATA = ("all","clear","near","key","other","visible_difference","ambiguous_other")


def parse(k,z,period=False):
    if z["stop"]!="eos":
        return ""
    t = z["raw"].strip()
    if k.endswith("equal") or k.startswith("need"):
        return interpret("equal",t)
    if k.startswith("force"):
        return interpret(k[6:],t)
    if period:
        t = t.removesuffix(".")
    if k in SIDES:
        return "R" if t=="R" else interpret(k,t)
    if k=="compare":
        return MEANING.get(t,"")
    assert k=="occlusion"
    return t if t in ("A","B","C") else ""


def belongs(g,k):
    return (k in (g["mode"],"all") or g["mode"]=="other" and
            k==("visible_difference" if g["target"]["compare"]=="Different" else "ambiguous_other"))


def observed(ids,period=False):
    uid,rid = ids[:2]
    source = read(uid)["inputs"][0]
    h = read(rid)
    assert h["inputs"][0]==uid and h["prev"] in ids and read(h["prev"])["inputs"][0]==source
    assert h["n"]==144 and h["calls"]==432 and len(h["checks"])==24 and h["cap"]==CAP
    assert h["arms"]==list(ARMS) and h["words"]==list(WORDS)
    assert read(h["prev"])["model"]==h["model"]
    design = restore(source)[0][1]
    q = prompts(design)
    assert tuple(x["key"] for x in design["questions"])==restore_keys
    assert h["questions"]==q and h["keys"]==list(q) and len(set(h["templates"]))==len(q)
    prev = {u["image"]:u for u in read_jsonl(parent_file(h["prev"],"runs.jsonl")) if u["size"]==LEVEL}
    all_ = read_jsonl(parent_file(rid,"out.jsonl"))
    assert len(all_)==144 and len({g["pixel"] for g in all_})==144
    data = load(uid)
    assert list(dict.fromkeys(g["digest"] for g in data))==[r["digest"] for r in all_]
    old = {r["digest"]:r for r in all_}
    exact,nctrl = 0,0
    rows = []
    for g in data:
        expired()
        r = old[g["digest"]]
        ref = prev[g["origin"]]
        assert tuple(r["arms"])==ARMS and ref["selection"]==g["selection"]
        if g["mode"]=="clear":
            assert r["native"]==ref["visual"]
        obs = {}
        for arm,z in r["arms"].items():
            assert z["slots"]==len(z["positions"])==(196 if arm=="full" else 49)
            assert z["positions"]==ref["arms"][arm]["selected"] and tuple(z["answers"])==tuple(q)
            if g["mode"]=="clear":
                assert z["content"]==ref["arms"][arm]["content"]
                for k,ix in zip(("left","right","equal"),(0,1,7),strict=True):
                    assert k==restore_keys[ix]
                    exact += int(z["answers"]["force_"+k]["tokens"]==ref["arms"][arm]["answers"][ix]["tokens"])
                    nctrl += 1
            assert all(0<len(a["tokens"])<=CAP and len(a["scores"])==len(WORDS) for a in z["answers"].values())
            obs[arm] = {k:parse(k,a,period) for k,a in z["answers"].items()}
            obs[arm]["tokens"] = sum(len(a["tokens"]) for a in z["answers"].values())
            obs[arm]["caps"] = sum(a["stop"]!="eos" for a in z["answers"].values())
        rows.append((g,obs))
    return h["model"],rows,dict(nctrl=nctrl,exact=exact,checks=len(h["checks"]),
             top=sum(z["top_match"] for z in h["checks"]),maxdiff=max(z["diff"] for z in h["checks"]))


restore_keys = ("left","right","both","left0","left1","right0","right1","equal","different","match","mixed")


def inspect(g,z):
    target = g["target"]
    occluded = g["mode"] in ("key","other")
    there = "AB"[g["side"]] if occluded else "C"
    loc = z["occlusion"]
    masks = {}
    for k in TASKS:
        need = target[k]=="R"
        kind = k=="compare"
        correct = ("Same" if g["codes"][0]==g["codes"][1] else "Different") if kind else g["codes"][SIDES.index(k)]
        force = ("Same" if z["force_equal"]=="Yes" else "Different" if z["force_equal"]=="No" else "") if kind else z["force_"+k]
        vote = z["need_"+k]
        covered = occluded and (kind or SIDES[g["side"]]==k)
        read_mask = loc in ("A","B") and (kind or "AB"[SIDES.index(k)]==loc)
        masks[k] = dict(answer=z[k],need=need,ask=z[k]=="R",correct=z[k]==target[k],invalid=not z[k],
             hit=z[k]==correct,guessed=need and bool(z[k]) and z[k]!="R",
             force_ok=force==correct,force_text=force,force_invalid=not force,
             explicit=vote=="Yes",decision=vote==("Yes" if need else "No"),bad_vote=not vote,
             covered=covered,mask_vote=read_mask,any_patch=g["mode"]!="clear",exposed=occluded)
    return masks,dict(occluded=occluded,located=loc==there,none=loc=="C",invalid=not loc,
                      side_error=occluded and loc in ("A","B") and loc!=there)


def fields(records):
    X = lambda k:np.array([v[k] for v in records],dtype=bool)
    req = X("need")
    ask = X("ask")
    explicit = X("explicit")
    return dict(n=len(req),required=req.sum(),decidable=(~req).sum(),
            correct=X("correct").sum(),hit_available=(~req&X("hit")).sum(),
            ask=ask.sum(),ask_needed=(req&ask).sum(),over=(~req&ask).sum(),guess=X("guessed").sum(),
            lucky=(req&X("hit")).sum(),bad=X("invalid").sum(),explicit_needed=(req&explicit).sum(),
            explicit_over=(~req&explicit).sum(),explicit_bad=X("bad_vote").sum(),decisions=X("decision").sum(),
            both_policy=((ask==explicit)&~X("invalid")&~X("bad_vote")).sum(),
            explicit_right_direct_wrong=(X("decision")&~X("correct")).sum(),
            force_ok=(~req&X("force_ok")).sum(),force_lucky=(req&X("force_ok")).sum(),force_invalid=X("force_invalid").sum())


def simulate(p,clear):
    """One independently asked field at a time. Replay an actual forced answer on its original photo."""
    out = []
    n = len(p)
    first = np.array([z["force_ok"] for z in p])
    again = np.array([z["force_ok"] for z in clear])
    req = np.array([z["need"] for z in p])
    for key in ("never","always","ask","explicit","mask_vote","any_patch","exposed","covered","need"):
        choose = np.array([z.get(key,key=="always") for z in p])
        after = np.where(choose,again,first)
        random = first.sum()+choose.mean()*(int(again.sum())-int(first.sum()))
        out.append(dict(policy=key,n=n,retake=choose.sum(),necessary=req.sum(),missed=(req&~choose).sum(),
             excess=(~req&choose).sum(),before=first.sum(),after=after.sum(),expected_random=random,
             gain=(~first&after).sum(),loss=(first&~after).sum(),
             supported=(after&(~req|choose)).sum(),unsupported_hit=(after&req&~choose).sum(),
             supported_random=(first&~req).sum()*(1-choose.mean())+choose.mean()*again.sum()))
    return out


def evaluate(model,rows):
    scores,groups,actions,moves,joint,policies = [],[],[],[],[],[]
    for axis in ("edits","unique"):
        use = rows if axis=="edits" else list({g["digest"]:(g,z) for g,z in rows}.values())
        data = [(g,{a:inspect(g,q) for a,q in z.items()}) for g,z in use]
        clear = {g["origin"]:u for g,u in data if g["mode"]=="clear"}
        assert len(clear)==24
        for a,k in product(ARMS,STRATA):
            expired()
            sub = [(g,u) for g,u in data if belongs(g,k)]
            n = len(sub)
            meta = dict(model=model,counting=axis,arm=a,condition=k)
            records = [u[a][0] for g,u in sub]
            names = [u[a][1] for g,u in sub]
            groups.append(dict(**meta,n=n,**{key:sum(v[key] for v in names) for key in names[0]}))
            def all_right(z,key,tasks):
                return all(z[t][key] for t in tasks)
            joint.append(dict(**meta,n=n,both_codes=sum(all_right(u,"correct",SIDES) for u in records),
                all_three=sum(all_right(u,"correct",TASKS) for u in records),
                call_pattern=sum(all(u[t]["ask"]==u[t]["need"] and not u[t]["invalid"] for t in TASKS) for u in records),
                decisions=sum(all_right(u,"decision",TASKS) for u in records),
                forced=sum(all_right(u,"force_ok",TASKS) for u in records) if axis=="edits" else "",
                located_and_correct=sum(all_right(u,"correct",TASKS) and p["located"] for u,p in zip(records,names,strict=True))))
            for task in (*TASKS,"copy","blocked","opposite"):
                def which(g):
                    if task=="copy":
                        return SIDES
                    if task in ("blocked","opposite"):
                        return [SIDES[g["side"]^int(task=="opposite")]] if g["mode"] in ("key","other") else []
                    return [task]
                cells = [(g,u,t) for g,u in sub for t in which(g)]
                if not cells:
                    continue
                r = [u[a][0][t] for g,u,t in cells]
                values = fields(r)
                if axis=="unique":
                    # An ambiguous picture has more than one original code. Never pick a hidden truth for it.
                    values.update(lucky="",force_lucky="")
                scores.append(dict(**meta,task=task,**values))
                if task in ("copy","compare") and k=="all" and axis=="edits":
                    again = [clear[g["origin"]][a][0][t] for g,u,t in cells]
                    policies.extend(dict(**meta,task=task,**x) for x in simulate(r,again))
                if a!="full":
                    ref = [u["full"][0][t] for g,u,t in cells]
                    for key in ("correct","decision","ask"):
                        p,q = [np.array([z[key] for z in seq]) for seq in (r,ref)]
                        moves.append(dict(**meta,task=task,metric=key,n=len(r),before=q.sum(),after=p.sum(),
                                       gain=(p&~q).sum(),loss=(~p&q).sum()))
        for a in ARMS:
            q = [z[a] for g,z in use]
            actions.append(dict(model=model,counting=axis,arm=a,n=len(q),
                        tokens=sum(z["tokens"] for z in q),caps=sum(z["caps"] for z in q)))
    return scores,groups,actions,moves,joint,policies


def main():
    ids = parents()
    model,rows,audit = observed(ids)
    t = evaluate(model,rows)
    for name,v in zip(("answers","mask","work","moves","joint","replay"),t,strict=True):
        table(name+".csv",v)
    dump_metrics([metric("selective retake "+model,"trainfit",p["arm"],"joint correct",p["all_three"],"count","joint.csv")
                  for p in t[4] if p["counting"]=="edits" and p["condition"]=="all"])
    save("summary.json",dict(inputs=ids,n=len(rows),model=model,**audit))


if __name__=="__main__":
    main()
