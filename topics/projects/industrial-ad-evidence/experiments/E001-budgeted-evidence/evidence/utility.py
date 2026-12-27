"""H02a. Test learnability of action value, not just predictability of the label."""
import numpy as np
from common import save,expired
from scorecard import parents,read,table,roc_weights,dump_metrics,metric
from evidence.policy import P,RATES,TARGETS,products,batch_calls,fit
from bias.pair_score import summary


def evaluate(d,score,trigger,initial,arm):
    n=len(d.rows)
    neg=d.group["neg"]
    pos=d.group["pos"]
    ix=d.group["ix"]
    tiny=pos[d.group["tiny"][pos]]
    weight=roc_weights(score,neg)
    base=initial>max(initial[:16])
    alarm=score>max(score[:16])
    stats=summary(score[:n],score[n:],**d.group)
    r=dict(product=d.name,arm=arm,calls=int(trigger[d.dev].sum()),fit_calls=int(trigger[d.fit].sum()),
           pos_calls=int(trigger[pos].sum()),neg_calls=int(trigger[neg].sum()),
           tiny_calls=int(trigger[tiny].sum()),hidden_calls=int(trigger[d.hid].sum()),
           macro_tiny=float(weight[tiny].mean()),macro_all=float(weight[pos].mean()),
           v_minus_h=float(weight[ix].mean()-weight[n:].mean()),
           tiny_up=int((alarm[tiny]&~base[tiny]).sum()),tiny_down=int((base[tiny]&~alarm[tiny]).sum()),
           neg_up=int((alarm[neg]&~base[neg]).sum()),neg_down=int((base[neg]&~alarm[neg]).sum()),**stats)
    return r


def aggregate(data):
    total=[]
    for arm in sorted(set(r["arm"] for r in data)):
        q=[r for r in data if r["arm"]==arm]
        assert len(q)==6 and set(z["product"] for z in q)==set(P)
        counts="calls fit_calls pos_calls neg_calls tiny_calls hidden_calls n_pos n_neg n_tiny micro tp fp n win tie near_n near_win near_tie tiny_up tiny_down neg_up neg_down"
        macro="auc_all v_norm h_norm v_h macro_tiny macro_all v_minus_h"
        total.append(dict(arm=arm,**{k:sum(r[k] for r in q) for k in counts.split()},
                          **{k:float(np.mean([r[k] for r in q])) for k in macro.split()}))
    return total


def main():
    h01,l02=parents()
    ds=products(read(h01)["index"],read(l02)["index"])
    data=[]
    for name,d in ds.items():
        expired()
        all_rows=d.rows+d.hidden
        export=dict(ids=[r["id"] for r in all_rows],base={},models={},scores={},calls={},priorities={})
        z=np.zeros(len(all_rows),bool)
        for start in ("b20","two"):
            first,end,_=d.matrices(start)
            policy,model=fit(ds,name,start)
            export["models"][start]=model
            export["base"][start]=dict(first=first.tolist(),end=end.tolist())
            def add(arm,s,calls):
                key=start+"/"+arm
                assert key not in export["scores"] and np.isfinite(s).all()
                export["scores"][key]=s.tolist()
                export["calls"][key]=np.flatnonzero(calls).tolist()
                data.append(evaluate(d,s,calls,first,key))
            add("stop",first,z)
            add("always",end,~z)
            add("only672",d.c,~z)
            add("only16",d.a,z)
            add("only20",d.b,z)
            # D18-style fixed signal triggers. Fit statistics from trainfit only.
            for fixed,go in [("z1",first>1),("band",abs(first-max(first[d.fit]))<=1)]:
                add(fixed,np.where(go,end,first),go)
            for key,priority in policy.items():
                export["priorities"][start+"/"+key]=priority.tolist()
                for rate in RATES:
                    for timing in ("online","batch"):
                        go=priority>model["cuts"][key][rate] if timing=="online" else batch_calls(d,priority,rate)
                        label=timing+str(int(rate*100))+"."+key
                        add(label,np.where(go,end,first),go)
                        if timing=="batch" and key in ("utility","risk","boundary","high"):
                            # An indicator-only baseline shifts the score by the training-normal
                            # mean *conditional on the action*. No high-stage query scores needed.
                            delta=(end-first)[d.fit][go[d.fit]]
                            c=float(delta.mean()) if len(delta) else 0.
                            add(label+".shift",first+go*c,go)
                if key in ("risk","utility"):
                    add("predict."+key,priority,z)
        save(name+".json",export)
    total=aggregate(data)
    table("product.csv",data)
    table("macro.csv",total)
    report=[]
    for r in total:
        if r["arm"].startswith("b20/") and r["arm"].split("/")[1] in (
            "always","stop","only672","band","z1","batch25.utility","batch25.risk","batch25.high",
            "batch50.utility","batch50.risk","batch50.high","batch50.boundary","online50.utility"):
            print(r["arm"],r["calls"],r["micro"],r["fp"],r["win"],
                  *(round(r[k],3) for k in ("auc_all","macro_tiny","v_minus_h")))
            report.append(metric("H02","six-dev",r["arm"],"roc05_tiny",r["macro_tiny"],"fraction","macro.csv"))
    dump_metrics(report)
    save("summary.json",dict(products=P,n=506,hidden=172,arms=len(total),source=[h01,l02],
                              training="other five development products, balanced by product, no masks",
                              cost="counts only; first-stage X uses both b16,b20 maps; one 672 b23 upgrade",
                              visibility="offline and online separate; hidden controls never train or fit"))


if __name__=="__main__":
    main()
