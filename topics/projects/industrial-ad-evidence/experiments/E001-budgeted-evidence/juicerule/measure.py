"""RJ01. Same-bottle paired measures on strict complete answers."""
from itertools import combinations
from juicerule.design import CASES, RULES, COLOR, FRUIT, required, repair, questions

KEYS = tuple(rule+str(rev) for rule in RULES for rev in (0,1))

def parse(key, a):
    valid = COLOR if key=='liquid' else 'BCOK' if key.startswith('action') else FRUIT
    word=a['raw'].strip()
    return word if a['stop']=='eos' and len(word)==1 and word in valid else '?'

def extract(z):
    assert set(z['answers'])==set(questions())
    return {k:parse(k,a) for k,a in z['answers'].items()}

def lookup(case,k):
    return repair(case[1],required(case[0],k[:3])) if case in CASES else '?'

def pairs(color):
    for i,j in combinations(KEYS,2):
        if i[:-1]==j[:-1]:
            yield 'reverse',i,j
        elif i[-1]==j[-1] and sum(a!=b for a,b in zip(i,j))==2:
            yield ('switch' if required(color,i)!=required(color,j) else 'unrelated'),i,j

def evaluate(z,case,text):
    read=z['liquid']+z['icon']
    c,f=case
    out={}
    for k in KEYS:
        target=required(c,k)
        out[k] = dict(gold=repair(f,target),desired=target,
            direct=z['action'+k],target=z['target'+k],
            lookup=lookup(read,k),compare=repair(z['icon'],z['target'+k]),
            transcript=text[read]['action'+k] if read in CASES else '?',
            correct_color=lookup(c+read[1],k),correct_icon=lookup(read[0]+f,k))
    return dict(case=case,observed=read,orders=out)

def score(rows,arm,method):
    truth='desired' if method=='target' else 'gold'
    items=[(d[method],d[truth]) for r in rows for d in r['orders'].values()]
    exact=[sum(d[method]==d[truth] for d in r['orders'].values()) for r in rows]
    totals=dict(arm=arm,method=method,photos=len(rows),all12=exact.count(12),orders=len(items),
        correct=sum(exact),invalid=sum(a=='?' for a,b in items),predict_keep=sum(a=='K' for a,b in items))
    for key in 'KBCO':
        totals['gold_'+key]=sum(b==key for a,b in items)
        totals['hit_'+key]=items.count((key,key))
    for rev in '01':
        totals['right_'+rev]=sum(d[method]==d[truth] for r in rows for k,d in r['orders'].items() if k[-1]==rev)
    stats=[]
    for kind in ('switch','unrelated','reverse'):
        p=[(r['orders'][i],r['orders'][j]) for r in rows for t,i,j in pairs(r['case'][0]) if t==kind]
        assert all((a[truth]!=b[truth])==(kind=='switch') for a,b in p)
        stats.append(dict(arm=arm,method=method,kind=kind,n=len(p),
              both_right=sum(a[method]==a[truth] and b[method]==b[truth] for a,b in p),
              invalid=sum('?' in (a[method],b[method]) for a,b in p),
              changed=sum(a[method]!=b[method] and '?' not in (a[method],b[method]) for a,b in p)))
    return totals,stats

def flags(rows,method,unit):
    if method in ('liquid','icon','both'):
        assert unit=='photo'
        return [all(a==b for i,(a,b) in enumerate(zip(r['case'],r['observed'])) if method in ('both',('liquid','icon')[i]))
                for r in rows]
    key='desired' if method=='target' else 'gold'
    z=[[r['orders'][k][method]==r['orders'][k][key] for k in KEYS] for r in rows]
    return [all(i) for i in z] if unit=='photo' else sum(z,[])

def change(data,a,b,x,y,unit):
    aa,bb=flags(data[a],x,unit),flags(data[b],y,unit)
    assert [r['ticket'] for r in data[a]]==[r['ticket'] for r in data[b]] and len(aa)==len(bb)
    p=list(zip(aa,bb))
    return dict(before=a+'.'+x,after=b+'.'+y,unit=unit,n=len(p),before_ok=sum(aa),after_ok=sum(bb),
                gained=p.count((False,True)),lost=p.count((True,False)))
