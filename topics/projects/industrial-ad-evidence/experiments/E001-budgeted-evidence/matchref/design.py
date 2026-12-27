"""OL. Freeze the actual tasks; never expose type or location candidate terms."""
from itertools import product
from amend.panel import SETS

FIELDS=('type','position')
ARMS={'full':('full',)*3,'mean':('mean',)*3,'target':('full','mean','mean'),
      'ref0':('mean','full','mean'),'ref1':('mean','mean','full')}
NULL={'blind':('none',)*3,'only_refs':('none','mean','mean')}
SIZE={'mean':49,'full':196,'none':0}

def prompts(category):
    axis,obj=SETS[category][:2]
    orient={'x':'horizontal','y':'vertical'}[axis]
    intro=(f"Each {obj} image has one annotated defect. "
           f"For location, compare image halves along the {orient} axis. ")
    return [intro+f"Which reference has the same {word} as the target? Reply with A or B only."
            for word in ('defect type','defect location')]

def turns(images,body,mapping=False):
    assert not mapping and len(images)==3
    content=[]
    for tag,img in zip(('Target','Reference A','Reference B'),images):
        content.extend([dict(type='text',text=tag+' image: '),dict(type='image',image=img)])
    return [dict(role='user',content=content+[dict(type='text',text='\n'+body)])]

def orientation(group,order):
    a,b=group['refs']
    return (a,b) if not order else (b,a)

def widths(arm,order):
    a,b,c={**ARMS,**NULL}[arm]
    return (a,b,c) if not order else (a,c,b)

def truth(main,refs):
    vals=[]
    for bit in (2,1):
        flag=[i for i,k in enumerate(refs) if not (main^k)&bit]
        assert len(flag)==1
        vals.append(flag[0])
    return vals

def design(records):
    lookup={(r['category'],r['order'],2*r['defect']+r['where']):r['ticket'] for r in records}
    assert len(lookup)==len(records)==len(set(lookup.values()))==72
    jobs=[];keys=[]
    for f,(j,c),low in product((0,1),enumerate(SETS),(0,1)):
        # Preserve a physical pair across all four targets. Index refs by OF order 1,2.
        pair=(low,low^3)
        if (f+j+low)%2:pair=pair[::-1]
        refs=[lookup[c,n+1,k] for n,k in enumerate(pair)]
        g=len(jobs)
        jobs.append(dict(group=g,fold=f,category=c,refs=refs,targets=sorted(lookup[c,0,i] for i in range(4))))
        for i in range(4):
            gold=truth(i,pair)
            keys.append(dict(group=g,ticket=lookup[c,0,i],code=i,refcodes=list(pair),desired=gold,
                             kind='agree' if gold[0]==gold[1] else 'split'))
    return jobs,keys
