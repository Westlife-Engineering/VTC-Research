"""MD01. Exact synthetic factorization of two disjoint attributes on C11 crops."""
import numpy as np
from semanticpair.cards import card,large

WORDS={"line":"dark line","dot":"dark dot","red":"red square","blue":"blue square"}
CODES=("p","m")
POSITIONS=((56,56),(168,168))


def prompt(word,code):
    a,b=("Left","Right")[::(1 if code=="p" else -1)]
    return dict(first=a+" patch:\n",second="\n"+b+" patch:\n",
          question="\nWhich surface patch contains the "+WORDS[word]+"? Respond with Left or Right only.")


def templates(patch,j):
    x=large(patch,224).astype(np.int32)
    x=103+(x*80+127)//255
    (a,b),(c,d)=POSITIONS[::(1 if j%2==0 else -1)]
    yy,xx=np.indices((224,224))
    sy=2*(yy-a)+1
    sx=2*(xx-b)+1
    if j//2%2:
        sy,sx=sx,sy
    line=(np.abs(sy)<8)&(np.abs(sx)<48)
    radius=sy*sy+sx*sx
    dot=np.zeros_like(line)
    dot.flat[np.argsort(radius.ravel(),kind="stable")[:384]]=True
    square=(np.abs(2*(yy-c)+1)<48)&(np.abs(2*(xx-d)+1)<48)
    assert line.sum()==dot.sum()==384 and square.sum()==48**2
    assert not np.any((line|dot)&square)
    assert (radius[dot].max()<radius[~dot].min())
    images={}
    for s,mask in [(1,line),(-1,dot)]:
        for k in (1,-1):
            y=x.copy()
            y[mask]-=96
            y[square]+=k*np.array([72,0,-72])
            assert y.min()>=0 and y.max()<=255
            images[s,k]=y.astype(np.uint8)
    return x.astype(np.uint8),images


def indices(j):
    return [[(y//28+i)*8+x//28+h for i in (-1,0) for h in (-1,0)]
            for y,x in POSITIONS[::(1 if j%2==0 else -1)]]


def answer(s,k,w,h):
    polarity=dict(line=s,dot=-s,red=k,blue=-k)
    return polarity[w]*(1 if h=="p" else -1)
