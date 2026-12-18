"""P33. Equal settings on all three libraries, comparison with earlier candidate sets."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
import te_population as a
import te_bridge as old
from te_population import (ix,pp,DS,KEYS,REF,t,ROOT,HERE,OUT,require,hashfile,s)

CODE=('te_results.py','te_population.py','te_bridge.py','test_te_bridge.py',
       '../operations/paired_panels.py','../operations/test_paired_panels.py')


def sets(r,history):
    p=r.pop
    x=r.aux
    used=x['actions']==3
    full=x['full_all']
    four=x['over_W2B']>0
    own=~x['control']
    active=used&own&x['inside']
    enforced=p.strong>0
    yield 'all',p.pos
    yield 'distinct_scores',p.first
    yield 'drop_fp',p.pos[p.fp>0]
    yield 'drop_both',p.pos[enforced]
    for name in ('inside','full_all','over_U','over_W2','over_B','single_factor','control',
                 'drop_all','inside_all','inside_drop_all','drop_four'):
        yield name,p.pos[x[name]]
    for j in (1,2,3):
        yield 'actions_'+str(j),p.pos[x['actions']==j]
    for name,mask in [('own',own),('own_three',used&own),('own_three_inside',active),
               ('inside_own_single_factor',active&x['single_factor']),
               ('own_three_inside_drop_both',active&enforced),('control_three',used&~own),
               ('over_all_four',four),('own_inside_over_all_four',four&active),
               ('full_all_three',full&used),('three_drop_both',enforced&used)]:
        yield name,p.pos[mask]
    for name,seen in history.items():
        yield name,p.pos[seen]
    for name,seen in [('P29c',history['P29c']),('all_prior',history['P29c']|history['P29-first']|history['P29-complete'])]:
        yield 'outside_'+name,p.pos[~seen]
        hit=np.zeros(len(p.first),bool)
        hit[p.shared[seen]]=True
        yield 'new_scores_'+name,p.pos[~hit[p.shared]]
    for k in (1,5,25,100,250,500,1000):
        yield 'radius_'+str(k),p.pos[p.radius>=k]


def factors(r):
    p=r.pop
    ids=np.array([v.split('-')for v in KEYS])
    for j,name in enumerate(('gate','cp')):
        for item in np.unique(ids[:,j]):
            yield dict(factor=name,setting=item),p.pos[(ids[:,j]==item)[p.axis]]
    for i,label in enumerate(t.LABEL):
        yield dict(factor='side',setting=label),p.pos[(p.line//t.COUNT)==i]
    for name in ('low','upper','other','factor','anchor','family'):
        opts=sorted(set(v[name]for v in r.trials))
        group={k:j for j,k in enumerate(opts)}
        values=np.tile([group[v[name]]for v in r.trials],2)[p.line]
        for j,ids in pp.groups(values):
            yield dict(factor=name,setting=opts[j]),ids


def per_axis(r):
    p=r.pop
    for i,key in enumerate(KEYS):
        q=p.pos[r.offset[i]:r.offset[i+1]]
        yield dict(cell=key,**p.summary(q))


def winner_cases(r,idx,per=1):
    p=r.pop
    if not len(idx):
        return np.empty(0,dtype=np.int32)
    choices=[]
    for j,q in pp.groups(p.line[idx]):
        group=idx[q]
        choices.append(p.best(group))
    if per==1:
        return np.sort(choices)
    raise ValueError('winner per direction')


def publish(r,sources,verify):
    p=r.pop
    table_index={}
    def save(k,x,part=3200):
        pp.public(OUT,k,x,verify,table_index,part)
    flags,rows,history=old.match(p.loc,p.slots,r.readouts)
    require(len(rows)==28029+183+14,'complete prior bridge')
    save('historical',rows,1300)
    print('historical positions',len(rows),{k:int(v.sum())for k,v in flags.items()if not '_'in k},flush=True)
    best=p.best(p.pos)
    high=p.pos[p.weak>1000]
    leaders=p.pos[p.weak==p.weak[best]]
    k=len(p.first)
    print('leading positions',len(leaders),len(high),'out of P29c',int((~flags['P29c'][high]).sum()),flush=True)
    def summary():
        for key,ids in sets(r,flags):
            print('group',key,len(ids),flush=True)
            yield dict(sample=key,**p.summary(ids))
    save('panels',summary())
    save('axes',per_axis(r))
    save('factors',(dict(**key,**p.summary(ids))for key,ids in factors(r)))
    save('thresholds',p.thresholds())
    save('facets',(dict(sample=k,**v)for k,ids in [('labels',p.pos),('distinct',p.first),('strict',high),
            ('maxima',leaders)] if len(ids)for v in p.facets(ids)))
    save('observed_maxima',map(r.detail,leaders),1100)
    save('strict',map(r.detail,high),1100)
    save('directions',map(r.detail,winner_cases(r,p.pos)),1100)
    for label,ids in [('complete',p.pos),('majority',high),('safer',high[p.strong[high]>0])]:
        save(label+'_intervals',r.spans(ids))
    def per_criterion():
        for name,values in p.minima.items():
            idx=p.pos[values==values.max()]
            yield dict(criterion=name,peak=values.max(),representative=p.best(idx),**p.summary(idx))
    save('criteria',per_criterion())
    def individual():
        for j,k in enumerate(REF):
            by=np.column_stack([r.readouts[d]['against'][p.slots[:,di],j]for di,d in enumerate(DS)])
            w=by.min(1)
            top=p.pos[w==w.max()]
            yield dict(control=k,peak=int(w.max()),ties=len(top),position=p.best(top),median=float(np.median(w)),
             strict=int((w>1000).sum()),strict_distinct=int((w[p.first]>1000).sum()),
             **{d+'_at_primary':int(by[best,di])for di,d in enumerate(DS)})
    save('controls',individual())
    require(sum(v['rows']for k,v in table_index.items()if k.startswith('complete_intervals'))==ix.SEGS and
            sum(v['rows']for k,v in table_index.items()if k=='strict'or k.startswith('strict-'))==len(high),
            'published row scope')
    rec=dict(phase='P33',source=sources,files={k:hashfile(HERE/k)for k in CODE},history=history,
        p33=hashfile(a.ex.DEST/'accepted.json'),p29c=hashfile(a.tf.DEST/'accepted.json'),
        full=p.n,distinct=k,peak=int(p.weak[best]),ties=len(leaders),chosen=best,strict=len(high),
        strict_distinct=int((p.weak[p.first]>1000).sum()),strict_drop_both=int(p.strong[high].sum()),
        tables=table_index)
    s.rs.fixed(ROOT/'paired_summary.json',rec,verify)
    print('published',verify,len(table_index),{k:v for k,v in rec.items()if k not in
            ('source','files','history','tables','p33','p29c')},flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    t.install()
    rep,parents=a.join()
    if not args.preview:
        publish(rep,parents,args.verify)
