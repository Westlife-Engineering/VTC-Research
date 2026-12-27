"""PG. Decode A/B relative to the larger mask, keeping answer and image order separate."""
import numpy as np

from common import expired, parent_file, read_jsonl, save
from extentqa.read import ARMS, POLICY, ORDERS, POS, panel
from scorecard import parents, read, table, dump_metrics, metric
from viewchoice.score import unpack, LENGTH


def extract(rid,panel_id,signatures):
    h = read(rid)
    mode = h["mode"]
    arms = ARMS[mode]
    assert h["inputs"][0]==panel_id and h["arms"]==list(arms) and h["cap"]==8 and h["side"]==392
    assert h["orders"]==list(map(list,ORDERS))
    rows = panel(panel_id,h["part"])
    assert len(rows)==h["n"]
    data = read_jsonl(parent_file(rid,"readings.jsonl"))
    assert h["calls"]==4*len(arms)*len(rows)+sum(bool(t.get("native")) for t in data[0]["tests"])
    output = []
    for i,(d,x) in enumerate(zip(rows,data,strict=True)):
        expired()
        assert d["uid"]==x["uid"] and [r["id"] for r in d["items"]]==[r["id"] for r in x["info"]]
        a,b = d["items"]
        axis = d["axis"]
        assert a["frac"]>=3*b["frac"]-1e-12 and (a[axis]>b[axis])==d["high"] and abs(a[axis]-b[axis])>=.15
        assert a["defect"]==b["defect"]==d["defect"] and a["category"]==b["category"]==d["category"]
        assert len(x["tests"])==(len(arms) if not i else 0) and all(z["err"]<.2 for z in x["tests"])
        seq = {arm:[] for arm in arms}
        for q in ("larger","smaller",*POS[axis]):
            answers = x["answers"][q]
            assert signatures.setdefault((mode,q),answers["templates"])==answers["templates"]
            assert len(set(answers["templates"]))==2 and answers["templates"][:2]==answers["templates"][2:]
            assert set(answers["arms"])==set(arms)
            for arm in arms:
                z = answers["arms"][arm]
                if arm.startswith("same"):
                    alt = answers["arms"]["copy"+arm[-1]]
                    assert all(a!=b for a,b in zip(z["positions"],alt["positions"],strict=True))
                assert z["n"]==sum(LENGTH[k] for k in POLICY[arm])
                assert signatures.setdefault((mode,q,arm),z["positions"])==z["positions"]
                seq[arm].append([unpack(y,i,j,h["tokens"]) for y,(i,j) in zip(z["y"],ORDERS,strict=True)])
        output.append((d,seq))
    return output,dict(model=h["model"],mode=mode,part=h["part"],n=len(rows),
                       repairs=sum(bool(r["repair"]) for x in data for r in x["info"]),checks=data[0]["tests"])


def assess(z,target):
    # z[pair, question, order, field]. +1 means the larger mask was selected.
    y = z[...,1]
    ok = y==target
    joint = ok.all((1,2))
    correct = z[...,0]*target
    contrast = correct.mean(1)
    first_image = np.array([1-2*i for i,j in ORDERS])
    first_label = np.array([1-2*(i^j) for i,j in ORDERS])
    return ok, joint, dict(n=len(z),answers=y.size,valid=int((y!=0).sum()),bare=int((z[...,2]!=0).sum()),
         choose_first_image=int((y==first_image).sum()),choose_A=int((y==first_label).sum()),
         bare_correct=int((z[...,2]==target).sum()),correct=int(ok.sum()),first=int(ok[:,0].sum()),inverse=int(ok[:,1].sum()),
         both=int(ok.all(1).sum()),all8=int(joint.sum()),all4first=int(ok[:,0].all(1).sum()),
         all4inverse=int(ok[:,1].all(1).sum()),flip=int((y[:,0]*y[:,1]<0).sum()),
         signal=float(contrast.mean()),signal_pos=int((contrast.mean(1)>0).sum()),
         signal_all=int((contrast.min(1)>0).sum()))


def effect(u,v):
    # u allocates more to the larger mask, v to the smaller one.
    shift = (u[...,0]-v[...,0])/2
    common = shift.mean((1,2))
    semantic = (shift[:,0]-shift[:,1]).mean(1)/2
    low,high = np.quantile(semantic[np.random.default_rng(2712).integers(len(u),size=(5000,len(u)))].mean(1),[.025,.975])
    out = dict(n=len(u),per_question=len(u)*4,shared=float(common.mean()),contrast=float(semantic.mean()),
               positive=int((semantic>0).sum()),negative=int((semantic<0).sum()),lo=low,hi=high)
    signed = (shift[:,0]-shift[:,1])/2
    out.update(all_four_positive=int((signed.min(1)>0).sum()),all_four_negative=int((signed.max(1)<0).sum()))
    for col,name in enumerate(("larger_first","larger_second","normal_options","reversed_options")):
        use = [order[col//2]==col%2 for order in ORDERS]
        out[name] = float(signed[:,use].mean())
    for k,tag in enumerate(("first","inverse")):
        a,b = u[:,k,:,1],v[:,k,:,1]
        out[tag+"_shift"] = float(shift[:,k].mean())
        out[tag+"_to"] = int(((a==1)&(b==-1)).sum())
        out[tag+"_away"] = int(((a==-1)&(b==1)).sum())
        out[tag+"_invalid"] = int(((a==0)|(b==0)).sum())
    return out


def summarize(data,base):
    quality,changes = [],[]
    z = {arm:np.asarray([s[arm] for d,s in data]) for arm in data[0][1]}
    sign = np.array([1-2*d["high"] for d,s in data])[:,None,None]
    for task,slice_,direction in [("area",slice(2),1),("position",slice(2,4),sign)]:
        parts = {arm:raw[:,slice_] for arm,raw in z.items()}
        target = direction*np.array([1,-1])[None,:,None]
        for arm,x in parts.items():
            ok,joint,stats = assess(x,target)
            if arm=="full":
                ref,all_ref = ok,joint
            quality.append(dict(**base,task=task,arm=arm,**stats,rescue=int((ok&~ref).sum()),
                          loss=int((ref&~ok).sum()),gain8=int((joint&~all_ref).sum()),loss8=int((all_ref&~joint).sum())))
        for method in ("copy","same"):
            if method+"0" in parts:
                changes.append(dict(**base,task=task,method=method,**effect(parts[method+"0"],parts[method+"1"])))
    return quality,changes


def coordinate_check(rows,base):
    """Paired difference, same minus copy, preserving all prompt orders."""
    for task,sl in (("area",slice(2)),("position",slice(2,4))):
        y = {arm:np.asarray([z[arm] for d,z in rows])[:,sl] for arm in ARMS["coordinates"]}
        def contrast(method):
            shift = (y[method+"0"][...,0]-y[method+"1"][...,0])/2
            return (shift[:,0]-shift[:,1]).mean(1)/2
        delta = contrast("same")-contrast("copy")
        samples = np.random.default_rng(2712).integers(len(delta),size=(5000,len(delta)))
        low,high = np.quantile(delta[samples].mean(1),[.025,.975])
        a,b = [np.stack([y[k+side][...,1] for side in "01"]) for k in ("same","copy")]
        yield dict(**base,task=task,pairs=len(rows),answers=a.size,changed=int((a!=b).sum()),
                   same_minus_copy=float(delta.mean()),lo=low,hi=high,
                   positive=int((delta>0).sum()),negative=int((delta<0).sum()))


def main():
    ids = parents()
    signatures,details,quality,shifts = {},[],[],[]
    shared,checks = {},[]
    for rid in ids[1:]:
        rows,meta = extract(rid,ids[0],signatures)
        details.append(meta)
        panel_key = (meta["mode"],meta["part"])
        uids = [d["uid"] for d,s in rows]
        assert shared.setdefault(panel_key,uids)==uids
        base = {k:meta[k] for k in ("model","mode","part")}
        if meta["mode"]=="coordinates":
            checks.extend(coordinate_check(rows,base))
        for group,selected in [("all",rows)]+[(c,[r for r in rows if r[0]["category"]==c])
                                              for c in sorted({r[0]["category"] for r in rows})]:
            a,b = summarize(selected,dict(**base,group=group))
            quality.extend(a)
            shifts.extend(b)
    table("quality.csv",quality)
    if checks:
        table("coordinates.csv",checks)
    if shifts:
        table("shifts.csv",shifts)
    dump_metrics([metric(r["model"]+"-"+r["mode"]+"-"+r["task"],r["part"],r["arm"],"correct",r["correct"],"answers","quality.csv")
                  for r in quality if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,details=details))

if __name__=="__main__":
    main()
