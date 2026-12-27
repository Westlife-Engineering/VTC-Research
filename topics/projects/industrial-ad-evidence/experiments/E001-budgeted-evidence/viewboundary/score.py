"""OR01. Counterbalanced inspection pairs. Preserve choices, not only signed gaps."""
from pathlib import Path
import runpy
import sys

import numpy as np

from common import parent_file, read_jsonl, save
from scorecard import parents, read, table
from viewchoice.read import ORDERS, panel
from viewchoice.reverse import QUESTIONS
from viewchoice.score import FIRST, LETTER, TRUTH, unpack


def metrics(x,q):
    # x: pair, workpiece within pair, image/order crossing, [logit, answer, bare].
    assert x.shape[1:]==(2,4,3) and q in QUESTIONS
    sign=1 if q=="defect" else -1
    y=sign*TRUTH
    u,a,z=x.transpose(3,0,1,2)
    hit=a*y==1
    joint=hit.all(1)
    swapped=hit[:,:,:2]&hit[:,:,2:]
    options=hit[:,:,::2]&hit[:,:,1::2]
    d=(u*y).mean(1)
    order_turn=(a[:,:,:2]!=0)&(a[:,:,:2]==a[:,:,2:])
    pair_turn=(a[:,0]!=0)&(a[:,0]==-a[:,1])
    return dict(hit=hit,joint=joint,swapped=swapped,options=options,d=d,choice=a,u=u,
                summary=dict(n=len(a),total=a.size,hit=int(hit.sum()),valid=int((a!=0).sum()),
                  bare=int((z!=0).sum()),bare_hit=int((z*y==1).sum()),
                  first=int((a*FIRST==1).sum()),c1=int((a==1).sum()),A=int((a*LETTER==1).sum()),
                  two=int(joint.sum()),turned=int(pair_turn.sum()),two_wrong=int((pair_turn&~joint).sum()),
                  swapped=int(swapped.sum()),order_changed=int(order_turn.sum()),options=int(options.sum()),
                  four=int(hit.all(2).sum()),eight=int(hit.all((1,2)).sum()),
                  D=float(d.mean()),Dpos=int((d.mean(1)>0).sum()),Dpos_order=int((d>0).sum()),
                  D25=int((d>.25).sum()),first_gap=float((u*FIRST).mean()),
                  letter_gap=float((u*LETTER).mean()),camera_gap=float(u.mean()),
                  ties=int((u==0).sum()),strong=int(((u*y)>.25).sum())))


def compare(source,dest):
    difference=(dest["d"]-source["d"]).mean(1)
    both=source["joint"]
    now=dest["joint"]
    a,b=source["choice"],dest["choice"]
    turn=((a!=0)&(b==-a))
    good=(a*FIRST==1)
    robust=turn&(source["u"]*a>.125)&(dest["u"]*b>.125)
    return dict(two_gain=int((~both&now).sum()),two_loss=int((both&~now).sum()),
          to_first=int((turn&~good).sum()),to_second=int((turn&good).sum()),
          robust_first=int((robust&~good).sum()),robust_second=int((robust&good).sum()),
          gain=int((~source["hit"]&dest["hit"]).sum()),loss=int((source["hit"]&~dest["hit"]).sum()),
          D_delta=float(difference.mean()),D_up=int((difference>0).sum()),
          D_down=int((difference<0).sum()),D25_up=int((difference>.25).sum()),D25_down=int((difference<-.25).sum()))


def paired_delta(base,new):
    assert base.shape==new.shape and base.dtype==new.dtype==np.bool_
    gain=(~base&new)
    loss=(base&~new)
    per_pair=(gain.astype(int)-loss.astype(int)).reshape(len(base),-1).sum(axis=1)
    assert new.sum()-base.sum()==gain.sum()-loss.sum()==per_pair.sum()
    return dict(pairs=len(base),n=base.size,ref=int(base.sum()),hit=int(new.sum()),gain=int(gain.sum()),
                loss=int(loss.sum()),net=int(per_pair.sum()),up=int((per_pair>0).sum()),
                down=int((per_pair<0).sum()),unchanged=int((per_pair==0).sum()))


def combined(one,two):
    hit=one["hit"]&two["hit"]
    invert=(one["choice"]!=0)&(one["choice"]==-two["choice"])
    return dict(total=hit.size,both=int(hit.sum()),invert=int(invert.sum()),
                two_both=int(hit.all(1).sum()),four_both=int(hit.all(2).sum()),
                eight_both=int(hit.all((1,2)).sum()),two_Dpos=int(((one["d"]>0)&(two["d"]>0)).sum()),
                mean_D=float((one["d"]+two["d"]).mean()/2))


def report(group,items,arms):
    scores=[];effects=[];joint=[];paired=[]
    allmetrics={}
    for q in QUESTIONS:
        for arm in arms:
            x=np.asarray([r["data"][q][arm] for r in items])
            m=metrics(x,q)
            scores.append(dict(group=group,q=q,arm=arm,**m["summary"]))
            allmetrics[q,arm]=m
        refs=[("native",a) for a in arms[1:]]
        refs.extend([("xy0","t1xy0"),("t1","t1xy0"),("blank_label","blank_all"),("blank_marks","blank_all")])
        for src,dst in refs:
            if src in arms and dst in arms:
                effects.append(dict(group=group,q=q,src=src,dst=dst,**compare(allmetrics[q,src],allmetrics[q,dst])))
    for arm in arms:
        joint.append(dict(group=group,arm=arm,**combined(*(allmetrics[q,arm] for q in QUESTIONS))))
    def events(arm):
        pos,neg=[allmetrics[q,arm] for q in QUESTIONS]
        items={}
        for key,value in zip(QUESTIONS,(pos,neg)):
            items[key+"_single"]=value["hit"]
            items[key+"_two"]=value["joint"]
            items[key+"_swap"]=value["swapped"]
        joint=pos["hit"]&neg["hit"]
        items["both"]=joint
        items["both_two"]=joint.all(axis=1)
        return items
    native=events("native")
    for arm in arms[1:]:
        for metric,values in events(arm).items():
            paired.append(dict(group=group,arm=arm,metric=metric,**paired_delta(native[metric],values)))
    return scores,effects,joint,paired


def collect(run):
    h=read(run)
    p,prior,reverse=h["inputs"][:3]
    assert parents()[0]==p and h["model"]=="7B" and h["orders"]==list(map(list,ORDERS))
    arms=h["arms"]
    assert arms[0]=="native" and h["calls"]==len(arms)*4*h["n"] and h["replay"]==h["n"]*16
    for q,reg in h["registry"].items():
        assert reg["marks"]==[151653,151652] and reg["d"]==16+len(reg["label"])
        for arm,z in reg["layouts"].items():
            assert reg["n"]-z["length"]==dict(drop_marks=2,drop_all=reg["d"]-14).get(arm,0)
            if arm.startswith("blank"):
                assert z==reg["layouts"]["native"]
    def data(r,name):
        return read_jsonl(parent_file(r,name+".jsonl"))
    events=[];checks=[]
    for i,(d,b,c,f) in enumerate(zip(panel(p,h["part"]),data(prior,"choices"),data(reverse,"reverse"),
                                   data(run,"answers"),strict=True)):
        assert d["uid"]==b["uid"]==c["uid"]==f["uid"]
        sides={q:{a:[] for a in arms} for q in QUESTIONS}
        for j,(prev,old,r) in enumerate(zip(b["cases"],c["cases"],f["cases"],strict=True)):
            assert [o["label"] for o in d["views"][j]]==[int(k==j) for k in range(2)]
            assert len(r["checks"])==(2*len(arms) if i==j==0 else 0)
            checks.extend(r["checks"])
            for q in QUESTIONS:
                vals=r["answers"][q]
                ref=old["conditions"]["real"][q]
                assert h["registry"][q]["templates"]==ref["templates"] and vals["native"]==ref["arms"]["mean"]
                if q=="defect":
                    assert vals["native"]==prev["arms"]["mean"]["answers"]
                for arm in arms:
                    sides[q][arm].append([unpack(y,o,m,h["tokens"]) for y,(o,m) in zip(vals[arm],ORDERS,strict=True)])
        events.append(dict(uid=d["uid"],part=h["part"],product=d["product"],camera=d["camera"],data=sides))
    assert len(events)==h["n"] and max(a["err"] for a in checks)<.2
    audit=dict(part=h["part"],n=h["n"],arms=arms,replay=h["replay"],maxerr=max(a["err"] for a in checks),
               tests=len(checks),top=sum(a["top"] for a in checks),registry=h["registry"])
    return events,audit


def main():
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_viewboundary.py"))
    tests=[k for k in suite if k.startswith("test_")]
    for k in tests:
        suite[k]()
    ids=parents()
    outputs=[];audits=[];products=[];checks=[];all_ids=set()
    for run in ids[1:1+int(sys.argv[1])]:
        items,audit=collect(run)
        audits.append(audit)
        assert not all_ids.intersection(r["uid"] for r in items)
        all_ids.update(r["uid"] for r in items)
        outputs.append(report(audit["part"],items,audit["arms"]))
        if audit["part"]=="rest":
            minor=[r for r in items if r["product"]!="plastic_plug"]
            assert len(items)==28 and len(minor)==10
            outputs.append(report("other10",minor,audit["arms"]))
        for prod in sorted({r["product"] for r in items}):
            members=[r for r in items if r["product"]==prod]
            scores=report(audit["part"],members,audit["arms"])[0]
            products.extend(dict(product=prod,**line) for line in scores)
        for q,reg in audit["registry"].items():
            for arm,arm_data in reg["layouts"].items():
                checks.append(dict(group=audit["part"],q=q,arm=arm,n=audit["n"],visual=98,
                            nonvisual=arm_data["length"]-98,total=arm_data["length"],d=reg["d"],
                            t=1 if arm in ("t1","t1xy0") else reg["d"],
                            spatial=0 if arm in ("xy0","t1xy0") else reg["d"]))
    assert len(all_ids)==sum(a["n"] for a in audits)
    table("product.csv",products)
    table("layout.csv",checks)
    for name,rows in zip(("scores","effects","both","paired"),zip(*outputs,strict=True),strict=True):
        table(name+".csv",[x for group in rows for x in group])
    save("summary.json",dict(parents=ids,audits=audits,tests=tests))


if __name__=="__main__":
    main()
