"""Derived measurements. Keep raw directions for all four words until analysis."""
from itertools import product
import numpy as np
from semanticpair.design import WORDS,CODES,SHADES
from semanticpair.cards import TEMP


def read_gap(obs,labels):
    a,b = obs["logits"]
    assert obs["gap"]==a-b and obs["first"]==obs["top"][0]
    assert np.isfinite((a,b,obs["logsum"])).all()
    np.testing.assert_allclose(obs["logprob"],np.array([a,b])-obs["logsum"],atol=2.e-5,rtol=0.)
    f = obs["first"]
    free = (f==labels["Left"])-(f==labels["Right"])
    return a-b,free,np.exp(obs["logprob"]).sum()


def responses(events,labels):
    rows = {r["order"]:r for r in events}
    assert len(events)==len(rows)==2 and set(rows)=={1,-1}
    first = next(r["order"] for r in events if r["primary"])
    assert sum(r["primary"] for r in events)==1
    out = {}
    for word in WORDS:
        y = np.zeros((2,2))
        f = np.zeros_like(y)
        mass = np.zeros_like(y)
        for i,o in enumerate((first,-first)):
            for j,c in enumerate(CODES):
                q = rows[o]["obs"][word+"."+c]
                gap,free,mass[i,j] = read_gap(q,labels)
                sign = o*(1 if j==0 else -1)
                y[i,j],f[i,j] = gap*sign,free*sign
        # Positive scores choose the first source, regardless of its presentation.
        out[word] = dict(single=y[0,0],reverse=y[1,0],recode=y[0,1],both=y[1,1],
            swap=y[:,0].mean(),swap_rev=y[:,1].mean(),balanced=y.mean(),free=f[0,0],
            mass=mass[0,0],copy_order=y[:,0].mean()/2-y[:,1].mean()/2,
            opposite=(y[:,0]*y[:,1]>0).mean(),unanimous=int((y>0).all())-int((y<0).all()))
    return out


def question_effects(out):
    # Repeat single and swapped separately. Multicall estimates must not replace single.
    measures = {}
    for q in ("single","reverse","recode","both","swap","swap_rev","balanced"):
        for name,(w,a) in (("quality",("defective","normal")),("colour",("red","blue"))):
            x,z = out[w][q],out[a][q]
            measures[name+"."+q]=(x-z)/2
            measures[name+"."+q+".common"]=(x+z)/2
            measures[name+"."+q+".joint"]=int(x>0 and z<0)-int(x<0 and z>0)
            for t in TEMP:
                measures[name+"."+q+".t"+str(int(10*t))]=(np.tanh(x/(2*t))-np.tanh(z/(2*t)))/2
    return measures
