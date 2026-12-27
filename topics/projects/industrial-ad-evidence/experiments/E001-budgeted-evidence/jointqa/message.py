"""A complete ordered list shares one user turn. Question bodies and choice order are preserved."""
import re
import string

ORDERS=('single','forward','reverse')
SOURCES=('real','gray')
WIDTHS=('full','mean')
CAP={'single':8,'forward':64,'reverse':64}

def permutation(n,order):
    assert n>1 and order in ORDERS
    return list(range(n)) if order!='reverse' else list(range(n-1,-1,-1))

def prompts(bodies,order):
    ix=permutation(len(bodies),order)
    if order=='single':
        return list(bodies)
    text='\n'+''.join(f'{k}. {bodies[i]}\n' for k,i in enumerate(ix,1))
    text+=f'Answer all {len(ix)} questions in the order shown. Return only the {len(ix)} uppercase option letters separated by single spaces. No numbering or explanations.'
    return [text]

def responses(raw,counts,order):
    """Strict space list; allow only an unambiguous list in the secondary read."""
    n=len(counts)
    p=permutation(n,order)
    clean=[s.strip() for s in raw]
    if order=='single':
        assert len(raw)==n
        candidates=[re.findall(r'\b([A-E])\b',s) for s in clean]
        vals=[x[-1] if x else None for x in candidates]
        strict=[bool(re.fullmatch('[A-E]',s)) for s in clean]
        aligned=all(vals)
    else:
        assert len(raw)==1
        s=clean[0]
        exact=bool(re.fullmatch(r'[A-E]( [A-E]){'+str(n-1)+r'}',s))
        strict=[exact]*n
        letters=None
        if re.fullmatch(r'[A-E](?:[\s,;/]+[A-E])*[.]?',s):
            letters=re.findall(r'[A-E]',s)
        elif re.fullmatch('[A-E]+',s):
            letters=list(s)
        elif re.fullmatch(r'(?:\d+[.):]\s*[A-E](?:[\s,;]+|$))+',s):
            tagged=re.findall(r'(\d+)[.):]\s*([A-E])',s)
            if [int(t) for t,_ in tagged]==list(range(1,n+1)):
                letters=[v for _,v in tagged]
        aligned=letters is not None and len(letters)==n
        vals=letters if aligned else [None]*n
    out=[None]*n
    good=[False]*n
    for j,i in enumerate(p):
        if vals[j] in list(string.ascii_uppercase[:counts[i]]):
            out[i]=vals[j]
            good[i]=strict[j]
    return dict(pred=out,strict=good,aligned=bool(aligned),shape=all(strict))

def work(text,k,a):
    assert len(text)==len(a)
    n=len(text)
    length=[x+k for x in text]
    t=[len(z['tokens']) for z in a]
    assert min(t)>0
    cache=[v+d-1 for v,d in zip(length,t)]
    return dict(sequences=n,prefills=1,visual=n*k,text=sum(text),pre=sum(length),padded=n*max(length),
        new=sum(t),decode_calls=max(t)-1,lm_calls=max(t),decode_slots=n*(max(t)-1),
        rows=n*(max(length)+max(t)-1),edges=sum(x*(x+1)//2 for x in cache),
        peak=max(cache),max_out=max(t),caps=sum(u['stop']=='cap' for u in a))
