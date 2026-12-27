"""Score MA01 only after ordered Q,N and mixed predictions have been saved."""
import itertools,re
from pathlib import Path
import numpy as np
from common import OUT,expired,save
from contrast.score import P
from evidence.verify import mask_cells
from F01.lock import load,odds
from F01.dual import auc
from scorecard import parents,read,table,metric,dump_metrics
from shiftphase.design import sources

LABELS=('AK','BX','CH','HS','PS','QS','YW','ZW')
ARMS=('hot','spread','other')

def vectors(z):
    """Decompose in log odds against OK. Product centering cancels this shared offset."""
    q,n=z[:,:,0],z[:,:,1]
    d={'full':q-n,'Q':q,'N':n}
    for j,arm in enumerate(ARMS):
        ins,dele=z[:,:,2*j+2],z[:,:,2*j+3]
        u,v=z[:,:,2*j+8],z[:,:,2*j+9]
        w={'insert':ins-n,'delete':q-dele,'short':u-v,'Q16':u,'N16':v}
        w['margin']=(w['insert']+w['delete'])/2
        w['rest']=d['full']-w['margin']
        w['interact']=w['delete']-w['insert']
        w['retention']=w['short']-d['full']
        d.update({arm+'.'+k:x for k,x in w.items()})
    for arm in ('spread','other'):
        for k in ('margin','short','insert','delete'):
            d['hot-'+arm+'.'+k]=d['hot.'+k]-d[arm+'.'+k]
    if z.shape[2]==20:
        for j,arm in enumerate(('hot_at_other','other_at_hot','reverse_order')):
            u,v=z[:,:,14+2*j],z[:,:,15+2*j]
            d[arm+'.short']=u-v
            d[arm+'.Q16']=u
            d[arm+'.N16']=v
        for key in ['short','Q16','N16']:
            hh,ho,oh,oo,flip=[d[k+'.'+key] for k in ('hot','hot_at_other','other_at_hot','other','reverse_order')]
            for k,t in [('content',((hh-oh)+(ho-oo))/2),('coords',((hh-ho)+(oh-oo))/2),
                     ('pairing',hh-ho-oh+oo),('ordering',hh-flip)]:
                d[k+'.'+key]=t
            np.testing.assert_array_equal(d['content.'+key]+d['coords.'+key],hh-oo)
    return list(d),np.stack(list(d.values()),axis=2)

def collect(code=0,reverse=False):
    par=parents()
    panel=sources(par[2])
    b20=read(par[3])['methods'].index('b20')
    records=[]; axes=[]; answers=[]
    for i,p in enumerate(P):
        expired()
        src=par[4+i%2]
        assert read(src)['code']==code and read(src)['arms']==list(ARMS)
        pred=load(src,p+'.npz')
        old=load(par[3],p+'.npz')
        rows=panel[p][0][16:]
        ix=np.arange(len(rows))+16
        ids=pred['ids']
        np.testing.assert_array_equal(ids,[r['id'] for r in rows])
        np.testing.assert_array_equal(ids,old['ids'][ix])
        np.testing.assert_array_equal(pred['win'],old['win'][ix])
        z=pred['z'].astype(np.float64)
        decode=(np.arange(9)+(-code if reverse else code))%9
        names,d=vectors(odds(z[...,decode]))
        if not reverse:
            np.testing.assert_array_equal(d[:,:,0],old['raw'][ix,:,code])
        axes.append(names)
        for j,r in enumerate(rows):
            side=int(old['choice'][ix[j],b20])
            truth=8 if not r['label'] else LABELS.index(re.search(r'_NG_([A-Z]{2})_C1_',Path(r['path']).name)[1])
            answers.append(dict(id=ids[j],product=p,y=truth,side=side,d=d[j]))
        take=[j for j,r in enumerate(rows) if r['label']==1]
        gt=mask_cells([rows[j] for j in take],56).reshape(-1,56,56)
        for k,j in enumerate(take):
            r=rows[j]
            typ=re.search(r'_NG_([A-Z]{2})_C1_',Path(r['path']).name)[1]
            counts=[]; area=[]
            for t,w in enumerate(pred['win'][j]):
                y,x=divmod(w[0],14)
                pixels=gt[k,4*y:4*y+8,4*x:4*x+8].reshape(64)
                counts.append(pixels[pred['sel'][j,t]].sum(-1))
                area.append(pixels.sum())
            area=np.asarray(area); counts=np.stack(counts)
            side=int(old['choice'][ix[j],b20])
            h=int((area>0).sum())
            a=int(area.argmax()) if h==1 else side
            records.append(dict(id=ids[j],product=p,code=typ,tiny=bool(r['tiny']),hit=h,
                         touched=bool(area[side]),b20=side,gt=a,area=area[a],pixels=gt[k].sum(),
                         count=counts[a],value=d[j]))
    assert all(a==names for a in axes)
    return names,records,answers

def bootstrap(data,y,product,scope,B=4096):
    # Within-product paired item draws. Re-estimate type proportions in every draw.
    n,m,_=data.shape
    rng=np.random.default_rng(4101)
    truth=np.eye(8)[y]
    center=np.zeros_like(truth)
    sim=np.zeros((B,m))
    for p in P:
        j=np.where(product==p)[0]
        if not len(j): continue
        lab=truth[j]
        center[j]=lab-lab.mean(0)
        if scope not in ('hard','b20','dual','rest'): continue
        g=rng.multinomial(len(j),np.ones(len(j))/len(j),B)
        series=data[j]
        sim+=g@np.einsum('ijk,ik->ij',series,lab)
        for k in range(8):
            if lab[:,k].any():
                sim-=(g@series[:,:,k])*(g@lab[:,k:k+1])/len(j)
    obs=np.einsum('ijk,ik->ij',data,center)
    return obs,center,sim/n

def measure(names,rows):
    stat=[]; detail=[]; dual=[]; geom=[]; within=[]
    def get(k): return np.asarray([r[k] for r in rows])
    value=get('value'); product=get('product')
    y=np.array([LABELS.index(k) for k in get('code')])
    tiny=get('tiny'); hit=get('hit')
    j=np.arange(len(rows))
    assert len(j)==275 and (hit==1).sum()==197 and (hit==0).sum()==64
    gt=get('gt'); b=get('b20')
    gap=value[j,gt]-value[j,1-gt]
    picked=value[j,b]
    paired=np.isin(y,[0,3]); hard=hit==1
    allmaps=np.array(list(itertools.permutations(range(8))))
    for scope,take,signal in [('hard',hard,gap),('tiny',hard&tiny,gap),('dual',hard&paired,gap),
            ('rest',hard&~paired,gap),('neither',hit==0,gap),('both',hit==2,gap),
            ('b20',np.ones(len(j),bool),picked),('one_window',hard,value[j,gt]),('miss',hard,value[j,1-gt])]:
        expired()
        x=signal[take]; target=y[take]; p=product[take]
        obs,center,sim=bootstrap(x,target,p,scope)
        if scope=='hard':
            cm=np.einsum('ia,imb->mab',center,x)/len(x)
            exact=sum(cm[:,k,allmaps[:,k]] for k in range(8))
            np.testing.assert_allclose(exact[:,0],obs.mean(0),atol=1e-12)
            for idx,z in zip(j[take],obs):
                r=rows[idx]
                detail.append({**{k:r[k] for k in ('id','product','code','tiny','b20','gt','area','pixels')},
                         **dict(zip(ARMS,r['count'])),**dict(zip(names,z))})
        for group in ['all',*P,*LABELS]:
            if group!='all' and scope!='hard': continue
            ok=(p==group) if group in P else (target==LABELS.index(group) if group in LABELS else np.ones(len(x),bool))
            if not ok.any(): continue
            avg=obs[ok].mean(0)
            for m,name in enumerate(names):
                result=dict(scope=scope,group=group,arm=name,n=ok.sum(),gap=avg[m],
                         wins=(obs[ok,m]>1e-12).sum(),top=(x[ok,m].argmax(1)==target[ok]).sum(),
                         ties=(np.sort(x[ok,m])[:,-2]==x[ok,m].max(-1)).sum())
                if group=='all' and scope in ('hard','b20','dual','rest'):
                    result['lo'],result['hi']=np.quantile(sim[:,m],[.025,.975])
                    result['macro']=np.mean([obs[p==u,m].mean() for u in P if (p==u).any()])
                if group=='all' and scope=='hard':
                    result['maps_ge']=int((exact[m]>=avg[m]-1.e-12).sum())
                stat.append(result)
    for k,arm in enumerate(ARMS):
        count=get('count')[:,k]
        for scope,take in [('hard',hard),('tiny',hard&tiny),('dual',hard&paired),('rest',hard&~paired)]:
            geom.append(dict(scope=scope,arm=arm,n=take.sum(),touch=(count[take]>0).sum(),
                   relative=(count[take]/get('area')[take]).mean(),coverage=(count[take]/get('pixels')[take]).mean()))
        for state in (0,1):
            use=(get('count')[hard,k]>0)==state
            if use.any():
                for m in ['full',arm+'.short',arm+'.margin',arm+'.insert',arm+'.delete']:
                    u=np.array([v[m] for v in detail])[use]
                    within.append(dict(selection=arm,touch=state,n=use.sum(),arm=m,gap=u.mean()))
    for m,name in enumerate(names):
        for p in P:
            pos=(product==p)&(y==0); neg=(product==p)&(y==3)
            if pos.any() and neg.any():
                margin=picked[:,m,0]-picked[:,m,3]
                dual.append(dict(product=p,arm=name,pit=pos.sum(),scratch=neg.sum(),
                          auc=auc(margin[pos],margin[neg])))
    summary=[]
    for name in names:
        items=[i for i in dual if i['arm']==name]
        summary.append(dict(arm=name,products=len(items),pit=sum(v['pit'] for v in items),
                      scratch=sum(v['scratch'] for v in items),auc=np.mean([v['auc'] for v in items])))
    return dict(stats=stat,detail=detail,auc=dual,macro=summary,geometry=geom,touch=within)

def forced(names,answers):
    # Fixed language question. Compare top option within the list only.
    y=np.array([r['y'] for r in answers])
    p=np.array([r['product'] for r in answers])
    x=np.stack([r['d'][r['side']] for r in answers])
    ans=[]
    for suffix,base in [('short','full'),('Q16','Q')]:
        old=x[:,names.index(base)]
        for name in [base]+[a+'.'+suffix for a in (*ARMS,'hot_at_other','other_at_hot','reverse_order') if a+'.'+suffix in names]:
            z=x[:,names.index(name)]
            for k in (8,9):
                b=old if k==8 else np.column_stack((old,np.zeros(len(y))))
                u=z if k==8 else np.column_stack((z,np.zeros(len(y))))
                prev=b.argmax(1); now=u.argmax(1)
                for group in ('all',*P):
                    g=(p==group) if group!='all' else np.ones(len(y),bool)
                    for ok in (True,False):
                        if k==8 and ok: continue
                        take=g&((y==8)==ok)
                        if not take.any(): continue
                        ans.append(dict(arm=name,product=group,n=take.sum(),k=k,ok=int(ok),
                                   right=((now==y)&take).sum(),changed=((now!=prev)&take).sum(),
                                   tie=((np.sort(u)[:,-2]==u.max(1))&take).sum(),
                                   reject=((now==8)&take).sum(),
                                   gain=((now==y)&(prev!=y)&take).sum(),lost=((now!=y)&(prev==y)&take).sum()))
    return ans

def main():
    par=parents()
    info=read(par[4])
    code=info['code']
    outputs={}; metrics=[]
    for reverse in ([False,True] if code else [False]):
        prefix='wrong-' if reverse else ''
        assert read(par[5])['code']==code and info['n']+read(par[5])['n']==506
        names,rows,answers=collect(code,reverse)
        reports=measure(names,rows)
        if code:
            primary=[r for r in rows if r['hit']==1]
            assert len(primary)==197
            # Partition the hard-set statistic without changing the original type frequencies.
            contribution=[]
            for name in names:
                for scope in ('dual','rest'):
                    v=[r[name] for r in reports['detail'] if (r['code'] in ('AK','HS'))==(scope=='dual')]
                    contribution.append(dict(arm=name,scope=scope,n=len(v),mean=np.mean(v),part=sum(v)/197))
            reports['shares']=contribution
        reports["forced"]=forced(names,answers)
        mainrows=[r for r in reports['stats'] if r['scope']=='hard' and r['group']=='all']
        if not code:
            np.testing.assert_allclose(mainrows[0]['gap'],.11667292970738856,atol=1.e-12)
            np.testing.assert_allclose(reports['macro'][0]['auc'],.7979010237074754,atol=1.e-12)
        outputs[prefix+'hard']={r['arm']:r['gap'] for r in mainrows}
        for k,v in reports.items(): table(prefix+k+'.csv',v)
        for r in mainrows:
            metrics.append(metric('localwords','dev-hard',prefix+r['arm'],'semantic_gap',r['gap'],'logit',prefix+'stats.csv'))
    save('summary.json',dict(inputs=par,code=code,n=506,positive=275,hard_n=197,**outputs))
    dump_metrics(metrics)

if __name__=='__main__':
    main()
