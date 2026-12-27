"""MA03. Score the paired letter / order interventions with one count per piece."""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from F01.lock import load
from F01.dual import auc
from scorecard import parents,read,table,metric,dump_metrics

def collect():
    par=parents()
    with parent_file(par[8],'cases.csv').open() as f:
        labels={r['id']:r for r in csv.DictReader(f)}
    assert len(labels)==275
    out=[]; vocab=[]
    for i,p in enumerate(P):
        pred=load(par[6+i%2],p+'.npz')
        first=load(par[4+i%2],p+'.npz')
        np.testing.assert_array_equal(first['ids'],pred['ids'])
        z=pred['answer'].astype(float)
        n=len(z)
        assert z.shape==(n,4,2,4,3)
        margin=(z[...,0]-z[...,1])*np.array([1,-1,1,-1])
        valid=np.isin(z[...,2],[32,33])
        for j,key in enumerate(pred['ids']):
            k=pred['choice'][j]
            item=labels.pop(key,None)
            prior=first['z'][j,k,[0,1,8,9,10,11,12,13]].reshape(4,2,9)
            dual=prior[:,:,0]-prior[:,:,3]
            if item:
                assert item['product']==p and int(item['b20'])==k
            code=item['code'] if item else 'OK'
            for m,arm in enumerate(('full','hot','spread','other')):
                vocab.append(dict(arm=arm,code=code,product=p,id=key,
                      valid=valid[j,m,0].sum(),valid_normal=valid[j,m,1].sum(),
                      ties=(margin[j,m,0]==0).sum()))
                if code not in ('AK','HS'): continue
                hit=int(item[('first','second')[k]])
                q,d=margin[j,m]
                raw=dual[m,0]
                for name,g in [('Q',q),('N',d),('D',q-d),('nineQ',[raw]),('nineD',[raw-dual[m,1]])]:
                    out.append(dict(id=key,arm=arm,code=code,product=p,y=int(code=='AK'),hit=hit,name=name,
                                    v=np.asarray(g),valid=valid[j,m,0]))
    assert not labels and len(vocab)==506*4
    return out,vocab

def main():
    rows,vocab=collect()
    out=[]; raw=[]; summary=[]; reports=[]
    eligible=[p for p in P if len({r['code'] for r in rows if r['product']==p})==2]
    assert len(eligible)==3
    group_labels=('eligible','all','eligible-hit','eligible-miss',*P)
    for group in group_labels:
        expired()
        for name in ('Q','N','D','nineQ','nineD'):
            for arm in ('full','hot','spread','other'):
                def valid(r):
                    if group=='all': return True
                    if group in P: return r['product']==group
                    return r['product'] in eligible and (group=='eligible' or int(group=='eligible-hit')==r['hit'])
                items=[r for r in rows if valid(r) and r['arm']==arm and r['name']==name]
                if not items: continue
                y=np.array([r['y'] for r in items],bool)
                products=np.array([r['product'] for r in items])
                scores=np.stack([r['v'] for r in items])
                signs=2*y.astype(int)-1
                avg=scores.mean(1)
                if arm=='full':
                    base=avg*signs>0
                    keys=[r['id'] for r in items]
                assert keys==[r['id'] for r in items]
                right=avg*signs>0
                d=dict(group=group,name=name,arm=arm,n=len(y),pit=y.sum(),scratch=(~y).sum(),
                       good=right.sum(),pit_good=(right&y).sum(),scratch_good=(right&~y).sum(),
                       ties=(avg==0).sum(),gain=(right&~base).sum(),loss=(base&~right).sum())
                u=[]
                for p in eligible:
                    a=(products==p)&y; b=(products==p)&~y
                    if a.any() and b.any(): u.append(auc(avg[a],avg[b]))
                if u:
                    d.update(macro=np.mean(u),products=len(u))
                if scores.shape[1]==4:
                    correct=scores*signs[:,None]>0
                    d.update(simultaneous=correct.all(1).sum(),standard=correct[:,[0,3]].all(1).sum(),
                             reversed=correct[:,[1,2]].all(1).sum(),pitfirst=correct[:,:2].all(1).sum(),
                             scratchfirst=correct[:,2:].all(1).sum(),balanced_letters=((scores[:,[0,3]].mean(1)*signs)>0).sum(),
                             **{'correct'+str(k):v for k,v in enumerate(correct.sum(0))})
                    if name=='Q':
                        legal=np.stack([r['valid'] for r in items])
                        d.update(native_all=(correct&legal).all(1).sum(),valid_all=legal.all(1).sum())
                if group=='eligible':
                    assert len(y)==74 and y.sum()==44
                    if name=='nineD' and arm=='full':
                        np.testing.assert_allclose(d['macro'],.7979010237074754,atol=1.e-12)
                    reports.extend([metric('localwords','dev-pit-scratch',name+'.'+arm,k,d[k],unit,'pair.csv')
                                      for k,unit in [('good','items'),('macro','auc')]])
                    for r,z in zip(items,scores):
                        raw.append({**{k:r[k] for k in ('id','arm','name','code','hit','product')},
                                  **{'m'+str(j):v for j,v in enumerate(z)}})
                out.append(d)
    for arm in ('full','hot','spread','other'):
        for scope in ('OK','dual','others','all'):
            group=[r for r in vocab if r['arm']==arm and (scope=='all' or
                  ('OK' if r['code']=='OK' else 'dual' if r['code'] in ('AK','HS') else 'others')==scope)]
            summary.append(dict(arm=arm,scope=scope,n=len(group),valid_all=sum(r['valid']==4 for r in group),
                     normal_all=sum(r['valid_normal']==4 for r in group),ties_any=sum(r['ties']>0 for r in group)))
    table('pair.csv',out)
    table('legal.csv',summary)
    table('individual.csv',raw)
    save('summary.json',dict(inputs=parents(),n=506,eligible=eligible,dual=90,paired=74))
    dump_metrics(reports)

if __name__=='__main__':
    main()
