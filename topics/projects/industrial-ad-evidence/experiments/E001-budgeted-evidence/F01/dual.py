"""F01Lc. Post-hoc pit and scratch contrast. Neither selection nor tie resolution sees the true type."""
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from F01.lock import load
from scorecard import parents,read,table,metric,dump_metrics


def auc(x,y):
    m=x[:,None]-y[None,:]
    return ((m>1.e-10)+.5*(abs(m)<=1.e-10)).mean()


def main():
    lock,score,shape,head=parents()[:4]
    info=read(lock)
    assert info["questions"]["codes"][:4]==["AK","BX","CH","HS"]
    allrows=[];pairs=[];discrimination=[]
    for p in P:
        expired()
        z=load(lock,p+".npz")
        f=load(shape,p+".npz")
        h=load(head,p+".npz")
        arms={k:z["values"][:,:,info["methods"].index(k)] for k in
              ("b20","b720","b20+local","b20+specific","local")}
        delta={"first":z["single"],"nine":z["delta"],"wrong":z["wrong"]}
        for k,v in delta.items():
            arms[k]=v[:,:,[0,3]].max(-1)-v.mean(-1)
            arms[k+"abs"]=abs(v[:,:,0]-v[:,:,3])
            for name in (k,k+"abs"):
                a=arms["b20"]; b=arms[name]
                arms["b20+"+name]=a/a[:16].std()+b/b[:16].std()
        choices={k:(x[:,1]>x[:,0]).astype(int) for k,x in arms.items()}
        ix=np.arange(len(z["ids"]))
        branch=choices["b20"]
        margins={k:(v[:,:,0]-v[:,:,3])[ix,branch] for k,v in delta.items()}
        margins["compact"]=-f["morph"][ix,branch,5]
        for name in ("morph","vision","single","D"):
            margins["fit_"+name]=h[name][:,0]-h[name][:,3]
        q={k:v[ix,branch] for k,v in arms.items()}
        alert=z["full"]>z["full"][:16].max()
        # At this point predictions are fixed. Load annotations now.
        rows,hidden,g,_=groups(p)
        np.testing.assert_array_equal(z["ids"],[r["id"] for r in rows+hidden])
        annotation=pd.read_csv(parent_file(score,"cases.csv")).set_index("id")
        ok=g["neg"]
        pits=[];scratches=[]
        for j in range(16,len(rows)):
            r=rows[j]
            if r["label"]:
                a=annotation.loc[r["id"]]
                if a.code=="AK":
                    pits.append(j)
                if a.code=="HS":
                    scratches.append(j)
                hit=[a["first"],a["second"]]
                label=a.code
                assert branch[j]==a["b20"]
            else:
                label="OK"
                hit=[0,0]
            for name,t in choices.items():
                allrows.append(dict(product=p,arm=name,code=label,dual=label in ("AK","HS"),id=r["id"],
                      alarm=bool(alert[j]),tiny=r["tiny"],change=int(t[j]!=branch[j]),base=hit[branch[j]],
                      alt=hit[1-branch[j]],selected=hit[t[j]],second=int(t[j])))
        both=pits+scratches
        for j,k in enumerate(g["ix"]):
            for name,x in q.items():
                pairs.append(dict(product=p,arm=name,dual=hidden[j]["type"] in ("AK","HS"),close=g["close"][j],
                                win=int(x[k]>x[len(rows)+j]),ties=int(x[k]==x[len(rows)+j])))
        for task,pick,pos,neg in (("type",margins,pits,scratches),("normal",q,both,ok)):
            if len(pos) and len(neg):
                for name,x in pick.items():
                    discrimination.append(dict(product=p,arm=name,task=task,n=len(pos),m=len(neg),
                        auc=auc(x[pos],x[neg]),pairs=len(pos)*len(neg),a_pos=int((x[pos]>0).sum()),
                        b_neg=int((x[neg]<0).sum()),ties=int((x[list(pos)+list(neg)]==0).sum())))
    d=pd.DataFrame(allrows)
    lists=[]
    rng=np.random.default_rng(4103)
    for title,idx in (("all",d.code!="OK"),("dual",d.dual),("other",~d.dual&(d.code!="OK")),
              ("normal",d.code=="OK"),("tiny",d.tiny.astype(bool)),("alarm",d.alarm&(d.code!="OK")),
              ("selected",d.alarm&d.dual),("AK",d.code=="AK"),("HS",d.code=="HS")):
        for name,sub in d[idx].groupby("arm"):
            draws=np.zeros(4096)
            expectation=0.
            for p,u in sub.groupby("product"):
                delta=(u.selected-u.base).to_numpy()
                draws+=rng.choice(delta,(4096,len(delta))).sum(1)
                expectation+=u.base.sum()+u.change.mean()*(u.alt-u.base).sum()
                lists.append(dict(scope=title,arm=name,product=p,n=len(u),hit=u.selected.sum(),
                             gain=(delta>0).sum(),loss=(delta<0).sum(),change=u.change.sum(),base=u.base.sum()))
            v=sub.selected-sub.base
            lo,hi=np.quantile(draws,[.025,.975])
            lists.append(dict(scope=title,arm=name,product="all",n=len(sub),hit=sub.selected.sum(),
                              gain=(v>0).sum(),loss=(v<0).sum(),change=sub.change.sum(),base=sub.base.sum(),
                              flip=expectation,lo=lo,hi=hi))
    matched=pd.DataFrame(pairs)
    paired=[]
    for name,r in matched.groupby("arm"):
        for group,t in (("all",r),("dual",r[r.dual]),("close",r[r.dual&r.close])):
            paired.append(dict(scope=group,arm=name,n=len(t),win=t.win.sum(),tie=t.ties.sum()))
    detail=pd.DataFrame(discrimination)
    detail.to_csv(OUT/"products.csv",index=False)
    panel=[]
    for (name,t),d in detail.groupby(["arm","task"]):
        panel.append(dict(task=t,arm=name,products=len(d),n=d.n.sum(),m=d.m.sum(),macro=d.auc.mean(),
                    weighted=np.average(d.auc,weights=d.pairs),a_pos=d.a_pos.sum(),b_neg=d.b_neg.sum(),ties=d.ties.sum()))
    table("contrast.csv",panel)
    table("visibility.csv",paired)
    table("choice.csv",lists)
    scores=[x for x in lists if x["product"]=="all" and x["scope"]=="dual"]
    assert all(x["n"]==90 for x in scores)
    dump_metrics([metric("F01Lc","six-dev",v["arm"],"AK_HS_hit",v["hit"],"items","choice.csv") for v in scores])
    save("summary.json",dict(inputs=parents(),n=506,target=90,methods=list(arms),
                  known="AK and HS picked after inspecting F01L, not independent confirmation"))


if __name__=="__main__":
    main()
