"""RF03 and RF04. Choose with a single note, test joint assignment, then request a side-specific box."""
import sys
import numpy as np
from common import expired,save
from referral.panel import MODES,which
from referral.score import WIDTHS,bits,collect,contrasts,evaluate_one,groups,load,place
from scorecard import parents,read,table


def choice_block(layouts,width,mode):
    a=[]
    for b,p in enumerate(layouts):
        row=[]
        for i in (0,1):
            ans=p["arms"][width]["answers"][p["route"][mode+str(i)]]
            assert len(ans["tokens"])==1 and len(ans["scores"])==2
            u=ans["raw"]
            pred="LR".index(u) if u in ("L","R") else -1
            gold=b^i
            l,r=ans["scores"]
            gap=(r-l)*(2*gold-1)
            assert pred<0 or pred==int(r>l)
            row.append(dict(choice=pred,hit=int(pred==gold),gap=gap,valid=int(pred>=0),
                            right=int(pred==1),tie=int(r==l),mass=ans["mass"]))
        a.append(row)
    return a


def rebox(scene,original,choices,width):
    """The side request is determined from the prediction before looking at boxes."""
    result=[]
    for b,p in enumerate(original):
        truth=[place(scene["items"][s^b]["boxes"],s) for s in (0,1)]
        row=[]
        for i,v in enumerate(choices[b]):
            q=v["choice"]
            if q<0:
                ans=dict(raw="",stop="no-answer",tokens=[])
            else:
                idx=p["route"]["side"+str(q^b)]
                ans=p["arms"][width]["answers"][idx]
            row.append(evaluate_one(ans,truth,i^b))
        result.append(row)
    return result


def routing(g,sub):
    out=[]
    for mode in MODES:
        for w in WIDTHS:
            blocks=[v["decision"][mode,w] for v in sub]
            flat=[x for bl in blocks for r in bl for x in r]
            m=np.asarray([[[x["gap"] for x in rr] for rr in bl] for bl in blocks],float)
            paired=m.mean(2)
            singles=m.mean(1)
            scores=m.mean((1,2))
            collision=sum(v["dups"][mode] for v in sub)
            native=[v["direct"][mode,w] for v in sub]
            same=[(x,y) for bl,org in zip(blocks,native,strict=True)
                    for row,orr in zip(bl,org,strict=True) for x,y in zip(row,orr,strict=True)]
            joint={"hit_"+k:sum(int(bits(bl,"hit",k).sum()) for bl in blocks) for k in ("target","layout","scene")}
            assert joint["hit_scene"]<=len(sub)-collision
            assert (scores==0).sum()>=collision
            out.append(dict(group=g,source=mode,reader=w,scenes=len(sub),n=len(flat),same=collision,
                  **{s:sum(x[s] for x in flat) for s in ("valid","right","tie","hit")},**joint,
                  assign=int((paired>0).sum()),assign_tie=int((paired==0).sum()),
                  assign_both=int((paired.min(1)>0).sum()),delta_pos=int((scores>0).sum()),
                  delta_zero=int((scores==0).sum()),delta_both=int((singles.min(1)>0).sum()),delta=float(scores.mean()),
                  both_panel=sum(x["hit"] and y["panel"] for x,y in same),
                  only_word=sum(x["hit"] and not y["panel"] for x,y in same),
                  only_box=sum(y["panel"] and not x["hit"] for x,y in same),
                  both_hit=sum(x["hit"] and y["hit"] for x,y in same),
                  mass=float(np.mean([x["mass"] for x in flat]))))
    return out


def changes(g,sub):
    for a,b in contrasts():
        for k in ("reply","scene"):
            def scores(which):
                return np.concatenate([bits(v["decision"][which],"hit",k) for v in sub])
            x,y=scores(a),scores(b)
            yield dict(group=g,old="/".join(a),new="/".join(b),unit=k,n=len(x),
                       before=sum(x),after=sum(y),gain=sum(y>x),loss=sum(y<x))


def cascade(g,sub):
    for mode in MODES:
        for pick in WIDTHS:
            for box in WIDTHS:
                def all_of(key):
                    return [v["combo"][mode,pick,box] if key=="new" else v["direct"][mode,box] for v in sub]
                old,new=all_of("old"),all_of("new")
                h=lambda q:np.concatenate([bits(z,"hit","reply") for z in q])
                x,y=h(old),h(new)
                flat=[t for b in new for row in b for t in row]
                joint={"hit_"+k:sum(int(bits(bl,"hit",k).sum()) for bl in new) for k in ("target","layout","scene")}
                yield dict(group=g,source=mode,pick=pick,box=box,n=len(x),
                    single=sum(x),hit=sum(y),gain=sum(y>x),loss=sum(y<x),
                    direct_half=sum(x["half"] for b in old for row in b for x in row),
                    **{k:sum(t[k] for t in flat) for k in ("valid","panel","wrong","half","tokens")},
                    **joint,iou=np.mean([t["iou"] for t in flat]))


def run(d,bx,ch):
    direct=collect(d,bx)
    qs=which(d,0)
    dups={m:qs[m+"0"]==qs[m+"1"] for m in MODES}
    combo,decision={},{}
    for x,y in zip(bx["layouts"],ch["layouts"],strict=True):
        assert x["canvas"]==y["canvas"]
        for w in WIDTHS:
            for k in ("content","indices","n"):
                assert x["arms"][w][k]==y["arms"][w][k]
    for m in MODES:
        for p in WIDTHS:
            decision[m,p]=choice_block(ch["layouts"],p,m)
            for w in WIDTHS:
                combo[m,p,w]=rebox(d,bx["layouts"],decision[m,p],w)
    return dict(groups=groups(d),decision=decision,direct=direct,combo=combo,dups=dups)


def main():
    ids=parents()
    part=sys.argv[1]
    n=1 if part=="pilot" else 2
    data=load(ids[:n+1],part)
    uid=ids[n+1]
    sel=load([ids[0],uid],part,which,"which.jsonl")
    assert len(read(uid)["labels"])==2 and read(uid)["cap"]==1
    records=[]
    for (d,x),(q,y) in zip(data,sel,strict=True):
        assert d==q
        expired()
        records.append(run(d,x,y))
    rows,diff,labeled=[],[],[]
    for g in sorted({g for v in records for g in v["groups"]}):
        sub=[v for v in records if g in v["groups"]]
        rows.extend(routing(g,sub))
        if g=="all" or g.startswith(("diff","same")):
            diff.extend(changes(g,sub))
            labeled.extend(cascade(g,sub))
    table("choice.csv",rows)
    table("changes.csv",diff)
    table("cascade.csv",labeled)
    save("summary.json",dict(inputs=ids,part=part,n=len(records),all=[x for x in rows if x["group"]=="all"]))


if __name__=="__main__":
    main()
