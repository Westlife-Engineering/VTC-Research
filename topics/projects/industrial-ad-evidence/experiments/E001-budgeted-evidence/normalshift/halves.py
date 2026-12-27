"""DINO6c. Exact folded allocation over all disjoint 16+16 training splits per P1 product."""
from collections import Counter
from itertools import product
from math import comb
import numpy as np
from common import EXPAND,expired,save
from evidence.verify import groups
from normalshift.original import SIZES
from scorecard import read,parents,table,metric,dump_metrics

DEN=comb(32,16)
ARMS=("D336","D672","D896")
METRICS={"D336":(0,None),"D672":(1,None),"D896":(2,None),
         "D672-D336":(1,0),"D896-D336":(2,0),"D896-D672":(2,1)}


def scores(info,p):
    records=read(info["curves"],p+".json")
    assert info["index"][p]["source"]=="train"
    rows,h,g,refs=groups(p)
    assert [r["id"] for r in rows+h]==records["ids"]
    x=np.array([records["scores"][f"{s}.half.b12.global.cell2"] for s in SIZES])
    y=np.array([info["index"][p]["scores"][str(s)] for s in SIZES])
    fit=np.concatenate([x[:,:16],y],axis=1)
    pos=g["pos"][g["tiny"][g["pos"]]]
    return fit,x[:,pos],x[:,g["neg"]]


def mass(fit,tiny,neg):
    # In each arm, the half containing its largest training score is the owner.
    # The other half's maximum is the first item outside that half's initial prefix.
    choices=[]
    for vals,u,v in zip(fit,tiny,neg,strict=True):
        order=np.argsort(-vals,kind="stable")
        prev=0;line=[]
        for j,i in enumerate(order[:17]):
            bit=1<<int(i)
            result=(int((u>vals[i]).sum()),int((v>vals[i]).sum()))
            if j==0:
                top=result
            else:
                line.append((prev,bit,top,result))
                line.append((bit,prev,result,top))
            prev|=bit
        choices.append(line)
    counts=Counter()
    for a,b,c in product(*choices):
        yes=a[0]|b[0]|c[0]
        no=a[1]|b[1]|c[1]
        if yes&no or max(yes.bit_count(),no.bit_count())>16:
            continue
        weight=comb(32-(yes|no).bit_count(),16-yes.bit_count())
        counts[((a[2],b[2],c[2]),(a[3],b[3],c[3]))]+=weight
    assert sum(counts.values())==DEN and all(counts[r,l]==v for (l,r),v in counts.items())
    # Marginal E[alert] computed independently on each positive and negative.
    for j,(v,u,w) in enumerate(zip(fit,tiny,neg,strict=True)):
        for k,q in enumerate((u,w)):
            assert sum(comb(int((v<z).sum()),16) for z in q)==sum(n*l[j][k] for (l,r),n in counts.items())
    return counts


def metric_value(state,key,idx):
    i,j=METRICS[key]
    return state[i][idx]-(state[j][idx] if j is not None else 0)


def left_right(counts,key,field):
    view=Counter()
    a,b=field
    for (l,r),weight in counts.items():
        view[metric_value(l,key,a),metric_value(l if a!=b else r,key,b)]+=weight
    return view


def convolution(parts):
    merged={(0,0):1}
    for block in sorted(parts,key=len):
        out=Counter()
        for (a,b),q in merged.items():
            for (c,d),r in block.items():
                out[a+c,b+d]+=q*r
        merged=out
    assert sum(merged.values())==DEN**len(parts)
    return merged


def summary(q,left,right):
    n=sum(q.values())
    def prob(cond):
        return sum(v for (x,y),v in q.items() if cond(x,y))/n
    marginal=Counter()
    for (x,y),v in q.items():
        marginal[x]+=v
    def quant(pc):
        cumul=0
        for x,v in sorted(marginal.items()):
            cumul+=v
            if cumul*100>=n*pc:
                return x
    return dict(original=left,complement=right,mean=sum(x*v for x,v in marginal.items())/n,
        q05=quant(5),median=quant(50),q95=quant(95),p_pos=prob(lambda x,y:x>0),
        p_zero=prob(lambda x,y:x==0),p_lt=prob(lambda x,y:x<0),
        p_reverse=prob(lambda x,y:x*y<0),p_abs_gap=prob(lambda x,y:abs(x-y)>=abs(left-right)),
        p_at_most_original=prob(lambda x,y:x<=left))


def main():
    src,prior=parents()[:2]
    assert read(prior)["original"]==src
    info=read(src)
    views={};states={};nsize={}
    for p in EXPAND:
        expired()
        fit,tiny,neg=scores(info,p)
        nsize[p]=[tiny.shape[1],neg.shape[1]]
        c=mass(fit,tiny,neg)
        views[p]=c
        states[p]=tuple(tuple(tuple(int((w[i]>x[i].max()).sum()) for w in (tiny,neg))
                          for i in range(3)) for x in (fit[:,:16],fit[:,16:]))
        assert c[states[p]]>0
        print(p,len(c),states[p],flush=True)
    out=[];joint=[];metrics=[]
    for key in METRICS:
        for scope in (*EXPAND,"expand"):
            expired()
            products=EXPAND if scope=="expand" else (scope,)
            for j,name in enumerate(("micro","fp")):
                q=convolution([left_right(views[p],key,(j,j)) for p in products])
                a,b=[sum(metric_value(states[p][h],key,j) for p in products) for h in (0,1)]
                row=dict(scope=scope,metric=name,arm=key,**summary(q,a,b))
                out.append(row)
                if scope=="expand":
                    print(key,name,row,flush=True)
                    metrics.append(metric("DINO6c","P1-four-dev",key,name+"_mean",row["mean"],"items","summary.csv"))
            if METRICS[key][1] is not None:
                q=convolution([left_right(views[p],key,(0,1)) for p in products])
                n=sum(q.values())
                rec=dict(scope=scope,arm=key,more_no_fp=sum(v for (a,b),v in q.items() if a>0 and b<=0)/n,
                         less_no_saving=sum(v for (a,b),v in q.items() if a<0 and b>=0)/n,
                         more_both=sum(v for (a,b),v in q.items() if a>0 and b>0)/n)
                joint.append(rec)
    table("summary.csv",out)
    table("paired.csv",joint)
    dump_metrics(metrics)
    save("summary.json",dict(source=src,prior=prior,scope=nsize,per_product=DEN,all_splits=str(DEN**4),
         notation="First half T, second F in observed assignment. Uniform reassignment within each product, scores fixed. Reversal means strictly opposite signs."))


if __name__=="__main__":
    main()
