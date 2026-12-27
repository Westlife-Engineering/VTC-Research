"""OA01. Separate literal instructions, executed inventories and constrained diagnostics."""
from itertools import permutations
import numpy as np
from balanceqa.design import NUTS,PAIRS,parse,works,job,WORDS

OPTIONS=("both","nut","washer","score","assign")
ASSIGN=tuple(permutations(NUTS))


def category(a,b):
    assert a!=b and a in NUTS and b in NUTS
    if a+b==4:
        return "fits"
    return "unequal" if (a-2)*(b-2)<0 else "same"


def direction(a,b):
    return ("first" if a>b else "second") if a!=b else ""


def compare(a,b,yes,plan,more):
    truth=category(a,b)
    good=truth=="fits"
    valid=bool(yes)
    act=bool(plan) and plan!="no"
    decision=yes==("yes" if good else "no")
    ok=works(a,b,plan)
    assert ok==(plan==job(a,b) and good)
    instruction=ok if good else plan=="no"
    return dict(category=truth,left_more=a>b,yes=yes,plan=plan,valid=valid,action=act,can=decision,
                instruction=instruction,complete=instruction and decision,more=more==direction(a,b),
                direction=act and plan.split()[0]==direction(a,b),
                amount=good and act and int(plan.split()[1])==abs(a-2),
                agrees=valid and bool(plan) and act==(yes=="yes"))


def language(a,b,y):
    z=[parse(x["raw"],k) for x,k in zip(y,("can","plan","more"),strict=True)]
    values={w:y[0]["scores"][i] for i,w in enumerate(WORDS)}
    k=y[2]["scores"]
    return dict(**compare(a,b,*z),gap=values["Yes"]-values["No"],moregap=k[2]-k[3])


def infer(a,b,left,right):
    if left is None or right is None:
        return compare(a,b,"","","")
    result=job(left,right)
    return compare(a,b,"no" if result=="no" else "yes",result,direction(left,right))


def decode_one(out):
    n,w=[parse(u["raw"],"count") for u in out]
    values=[out[0]["scores"][WORDS.index(str(a))]+out[1]["scores"][WORDS.index(str(4-a))]
            for a in NUTS]
    x=int(n) if n and int(n) in NUTS else None
    y=4-int(w) if w and int(w) in NUTS else None
    pick=NUTS[values.index(max(values))] if values.count(max(values))==1 else None
    return dict(nut=x,washer=y,both=x if x==y else None,score=pick,values=values,
                read_nut=n,read_washer=w,valid=bool(n and w and int(n)+int(w)==4))


def assign(scores):
    vals=np.asarray(scores)
    assert vals.shape==(4,4)
    rankings=[sum(vals[i,NUTS.index(n)] for i,n in enumerate(nums)) for nums in ASSIGN]
    if rankings.count(max(rankings))!=1:
        return [None]*4
    return ASSIGN[rankings.index(max(rankings))]


def contrasts(z):
    """Each matching uses each bag once in either order; additive effects cancel."""
    assert set(z)==set(PAIRS)
    bykind={k:np.mean([v["gap"] for v in z.values() if v["category"]==k])
            for k in ("fits","unequal","same")}
    diff=[bykind["fits"]-bykind[k] for k in ("unequal","same")]
    anchor=0
    for i in range(4):
        own=[v for (a,b),v in z.items() if a==i]
        y,=[r["gap"] for r in own if r["category"]=="fits"]
        anchor+=y>max(r["gap"] for r in own if r["category"]!="fits")
    return dict(**bykind,hard=diff[0],easy=diff[1],strict=int(min(diff)>0),
                tie=int(min(diff)==0),anchor=anchor)
