"""MJ00. One disjoint, deterministic pairing, independent of all model responses."""
from collections import Counter,defaultdict
import re
from common import save,sha
from multitask.panel import panel,key
from multitask.release import TASKS,SOURCES,SHORT
from scorecard import parents,read,table

def raw(t):
    return ' '.join(re.findall('[a-z0-9]+',t.lower()))

def cohort(src):
    rows=panel(src)
    buckets=defaultdict(list)
    details={}
    for i,r in enumerate(rows):
        if r['status']!='abnormal': continue
        assert len(r['questions'])==5
        a={SHORT[TASKS.index(q['task'])]:q for q in r['questions']}
        assert set(a)==set(SHORT[:5])
        info=dict(index=i,source=r['source'],category=r['category'],id=r['id'])
        for k,q in a.items():
            info[k]=q['options'][ord(q['answer'])-65]
            info[k+'_stem']=q['prompt'].splitlines()[0][10:].strip()
        info.update(choices=a['describe']['options'],truth=ord(a['describe']['answer'])-65)
        details[i]=info
        buckets[r['source'],r['category']].append(i)
    assert len(details)==96
    matched=[]
    for group,members in sorted(buckets.items()):
        ids=sorted(members,key=lambda i:sha(('MJ00/42/'+rows[i]['id']).encode()))
        for i,j in zip(ids[::2],ids[1::2]):
            assert key(rows[i])!=key(rows[j]) and rows[i]['sha256']!=rows[j]['sha256']
            matched.append((i,j))
    assert len({i for pair in matched for i in pair})==2*len(matched)
    return details,matched

def main():
    data,pairs=cohort(parents()[0])
    summary=[];items=[]
    for src in ['all',*SOURCES]:
        u=[r for r in data.values() if src=='all' or r['source']==src]
        freq=Counter(r['category'] for r in u)
        pa=[(data[i],data[j]) for i,j in pairs if src=='all' or data[i]['source']==src]
        summary.append(dict(source=src,n=len(u),classes=len(set((r['source'],r['category']) for r in u)),pairs=len(pa),
             unique_desc=len(set(raw(v['describe']) for v in u)),unmatched=len(u)-2*len(pa),
             **{'same_'+k:sum(raw(v[k])==raw(w[k]) for v,w in pa) for k in ('describe','class','loc','reason')},
             as_distractor=sum(any(raw(v['describe'])==raw(t) for z,t in enumerate(w['choices']) if z!=w['truth'])
                               for pair in pa for v,w in [pair,pair[::-1]])))
    for i,j in pairs:
        v,w=data[i],data[j]
        items.append(dict(source=v['source'],category=v['category'],a=i,b=j,
            type_a=v['class'],type_b=w['class'],desc_a=v['describe'],desc_b=w['describe']))
    table('summary.csv',summary);table('pairs.csv',items)
    table('stems.csv',[dict(k=k,n=n,text=t) for k in ['describe','loc','reason','class']
                       for t,n in Counter(r[k+'_stem'] for r in data.values()).most_common()])
    table('answers.csv',[dict(**{k:v[k] for k in ('index','source','category','class','loc','reason','describe')}) for v in data.values()])
    save('items.json',list(data.values()))
    save('summary.json',dict(inputs=parents(),pairs=pairs,n=len(data),paired=2*len(pairs),
         options=Counter(len(r['choices']) for r in data.values())))
if __name__=='__main__': main()
