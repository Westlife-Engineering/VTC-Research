"""MG02. Factor category value, note, clause order and lexical overlap."""
import csv,re
import numpy as np
from common import parent_file,save,sha
from F01.lock import load
from scorecard import parents,read,table,metric,dump_metrics

def truth(t):
    return np.where(np.asarray(t)[...,None,None]==np.arange(2)[:,None],9454,2753)

def summary(z,t):
    actual=z[...,2]
    valid=np.isin(actual,[9454,2753])
    y=truth(t)
    ok=actual==y
    strict=(z[...,0]-z[...,1])*np.where(y==9454,1,-1)>0
    return dict(n=len(t),valid=int(valid.sum()),hits=int(ok.sum()),all4=int(ok.all((1,2)).sum()),
         strict4=int(strict.all((1,2)).sum()),pit_first=int(ok[:,:,0].all(1).sum()),
         scratch_first=int(ok[:,:,1].all(1).sum()),tokens=int(z[...,3].sum()))

def main():
    par=parents()
    inp=read(par[8],'notes.json')
    with parent_file(par[6],'cases.csv').open() as f:
        labels={t['id']:t for t in csv.DictReader(f)}
    data=load(par[13],'orders.npz')
    prior=read(par[9],'answers.json')
    ids=[r['id'] for r in inp]
    np.testing.assert_array_equal(ids,data['ids'])
    assert ids==[r['id'] for r in prior]
    fact=np.array([r['fact'] for r in prior])
    score=((fact[:,:,0]-fact[:,:,1])*[1,-1]).mean(1)
    assert (score!=0).all()
    assigned=(score<0).astype(int)
    y=np.array([int(labels[k]['code']=='HS') for k in ids])
    assert (y==assigned).sum()==17
    p=np.array([r['product'] for r in inp]); text=[v['note'] for v in inp]
    ix=np.arange(len(p)); donor=ix.copy()
    for product in sorted(set(p)):
        g=sorted(np.where(p==product)[0],key=lambda j:sha(('MG02/42/'+ids[j]).encode()))
        donor[g]=np.roll(g,1)
    assert np.all(donor!=ix) and np.all(p==p[donor]) and np.array_equal(np.sort(donor),ix)
    arm=dict(pred=assigned,invert=1-assigned,shuffle=assigned[donor],oracle=y)
    rows=[]; paired=[]; published=[]
    for d,style in enumerate(('exact','definition')):
        only=data['control'][:,d]
        rows.append(dict(order=style,arm='field_only',placement='none',**summary(only,np.arange(2))))
        base=data['base'][:,d]
        rows.append(dict(order=style,arm='note_only',placement='none',**summary(base,y)))
        for k,placement in enumerate(('before','after')):
            z=data['field'][:,:,k,d]
            follows=(z[...,2]==truth(np.arange(2))[None]).all((2,3))
            pairs=(z[:,0,...,2]!=z[:,1,...,2])&np.isin(z[:,0,...,2],[9454,2753])&np.isin(z[:,1,...,2],[9454,2753])
            paired.append(dict(order=style,placement=placement,n=len(z),pit4=follows[:,0].sum(),scratch4=follows[:,1].sum(),
                    either=follows.any(1).sum(),both8=follows.all(1).sum(),changed=pairs.sum(),flips4=pairs.all((1,2)).sum()))
            for name,t in arm.items():
                take=z[ix,t]
                target=t==y
                final=(take[...,2]==truth(y)).all((1,2))
                follow=(take[...,2]==truth(t)).all((1,2))
                prior4=(base[...,2]==truth(y)).all((1,2))
                r=dict(order=style,arm=name,placement=placement,**summary(take,y),
                       correct_type=target.sum(),matches_prediction=(t==assigned).sum(),
                       follows=follow.sum(),wrong_given=(~target).sum(),follows_wrong=(~target&follow).sum(),
                       overrule_wrong=(~target&final).sum(),gain=(~prior4&final).sum(),loss=(prior4&~final).sum())
                rows.append(r)
                published.append(metric('workorder','dev-paired',style+'.'+placement+'.'+name,'all4',r['all4'],'items','rules.csv'))
    features=dict(color=r'\b(red|pink|black|white)\b',tone=r'\b(dark|light)\b',
               size=r'\b(small|large|short|long|thin|wide)\b',contrast=r'\bon\b',
               position=r'\b(top|bottom|left|right|center|centre|edge|upper|lower|corner)\b',
               shape=r'\b(pits?|round|circular|dots?|holes?|spots?|scratch(?:es)?|linear|elongated|lines?|streaks?)\b',
               texture=r'\b(glossy|smooth|shiny|reflective|texture)\b',
               literal=r'\b(pits?|scratch(?:es)?)\b')
    columns={k:np.array([bool(re.search(pattern,s,re.I)) for s in text]) for k,pattern in features.items()}
    aggregate=[]
    for g in ('all',*sorted(set(p))):
        use=(p==g) if g!='all' else np.ones(len(p),bool)
        aggregate.append(dict(product=g,n=use.sum(),**{k:v[use].sum() for k,v in columns.items()}))
    table('rules.csv',rows); table('fields.csv',paired); table('attributes.csv',aggregate)
    save('summary.json',dict(inputs=par,n=len(ids),shuffled=int((assigned[donor]!=assigned).sum())))
    dump_metrics(published)

if __name__=='__main__':
    main()
