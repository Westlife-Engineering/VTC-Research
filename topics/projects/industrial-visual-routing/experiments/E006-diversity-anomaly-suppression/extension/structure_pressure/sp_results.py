"""P35. Aggregate matched decisions without weighting repeated grid locations as new routes."""
from argparse import ArgumentParser
from collections import OrderedDict
import time, os
import numpy as np
import sp_points as original
from sp_points import (pos,paired,ix,pp,DS,K,NR,REF,LABELS,ROOT,HERE,require,digest,hashfile,
                       run_dir,s,draw,load)
from sp_positions import OUT,STUDIES
from sp_bootstrap import boot

GATES=OrderedDict(
    controls=(),revert=(1,2),merge=(3,4),all_four=(1,2,3,4),all_four_rev=(1,2,3,4,5),
    four_and_center=(1,2,3,4,12),four_and_windows=(1,2,3,4,6,7,8),
    center=(12,),shifted_windows=(13,14),neighbors=(7,8),windows=(6,7,8),
    constant=(9,10,11),gates_windows_center=(1,2,3,4,5,6,7,8,12,13,14))
COUNTS=('vs24','over','under','both','against_both','rescued','lost')
PRESENT=('original','resampled')
VERSIONS=('test','cal','both','interaction','center_shift','beyond_shift')
MARGINS=('micro','fp','ranking')
CODES=(('ST',6,13,15,16),('A5',8,14,17,18))
ROWS=ROOT/'summary'
FILES=('sp_results.py','sp_outcomes.py','sp_points.py','sp_positions.py','sp_index.py',
       '../operations/paired_panels.py','../../analysis6.py')


def spec():
    return dict(code={f:hashfile(HERE/f)for f in FILES},
       index={d:hashfile(run_dir(ix.tag(d))/'accepted.json')for d in DS},
       results={d:hashfile(run_dir(paired.tag(d))/'accepted.json')for d in DS},
       points={d:hashfile(original.DEST/d/'accepted.json')for d in DS},
       positions=hashfile(run_dir(pos.TAG)/'accepted.json'),roles=list(LABELS),
       joint={k:[LABELS[i] for i in x]for k,x in GATES.items()},fields=list(COUNTS),datasets=list(DS))


def populations(route):
    study,ident,risk,cp,line,fp,both=route['loc'].T
    slot=route['slot']
    t,u=route['cuts'].T
    mark=OrderedDict()
    def add(name,where,expected=None,unique=False):
        lab=slot[where]
        require(len(lab) and (expected is None or len(lab)==expected),'subset '+name+' '+str(len(lab)))
        mark[name]=np.unique(lab) if unique else lab
    add('labels',np.ones(len(slot),bool))
    mark['routes']=np.arange(len(route['owner']))
    add('strong',both>0,unique=True)
    add('RGD341',line==2,unique=True)
    add('RGD093',line==6,unique=True)
    for i,k in enumerate(STUDIES):
        add(k,study==i)
    for j in np.unique(risk):
        add(pos.signals.RISK[j],risk==j,unique=True)
    primary=(line==2)&(cp==1)
    for j,(lo,hi,n) in enumerate(((1.2824913239745541,1.2940054165962966,3068),
                (1.1991620322639358,1.2615626882642552,14868),(1.1645577491848236,1.2011090913067572,9558))):
        where=((study==2)&primary&(u>.4347716355072338)&(u<=.4357126261276555)&
               (risk==pos.signals.RISK.index('MS029'+str(6+j)))&(t>lo)&(t<=hi))
        add('box'+str(296+j),where,n,True)
        require(both[where].all(),'omission margin in box')
    double=primary&np.isin(u,(.435,.435696935861624))
    add('prior297',(study==0)&double&(risk==296)&(t>1.1991620322639358)&(t<=1.2615626882642552),252)
    add('prior298',(study==0)&double&(risk==297)&(u!=.435)&(t>1.1539175701269417)&(t<=1.228689),150)
    gains=[pos.signals.RISK.index(v) for v in ('TG0393','TG0394','MS0298','TG0395','TG0396')]
    band=(study==3)&double&np.isin(risk,gains)
    # A closed threshold interval includes the entire last cell intersecting it.
    file=pos.MARKS[3]
    bounds=draw.reopen(file.parent,dict(t_bounds=load(file)['files']['t_bounds']))['t_bounds']
    lower=np.full(len(study),np.inf)
    lower[band],hi=bounds[ident[band]].T
    require(np.array_equal(t[band],hi),'P37 intervals')
    add('gain_wide',band&(t>=1.16)&(lower<1.17),238)
    add('gain_narrow',band&(t>=1.164)&(lower<1.166),56)
    add('gain_long',(study==3)&double&(risk==gains[0]),306)
    return mark


def bits(x):
    return pp.POPCOUNT[x].sum(-1,dtype=np.int16)


def k5(x):
    return int(x.min()),float(np.median(x)),float(x.mean()),int(x.max()),int(np.count_nonzero(x>1000))


def record(x,prefix=''):
    return {prefix+k:v for k,v in zip(('low','median','mean','peak','strict'),k5(x),strict=True)}


def closest(role,results):
    a=results[:,role]
    return np.lexsort((np.arange(len(a)),-a.sum(1),-a.min(1)))[0]


def decompose(x,c):
    _,base,center,cal,test=c
    candidate=x[:,0]
    v=x[:,base]
    return (x[:,test]-v,x[:,cal]-v,candidate-v,(candidate-x[:,test])-(x[:,cal]-v),
            x[:,center]-v,candidate-x[:,center])


def share(v):
    return dict(low=v.min(),mean=v.mean(),high=v.max(),increase=np.count_nonzero(v>1e-14),
                unchanged=np.count_nonzero(np.abs(v)<=1e-14),decrease=np.count_nonzero(v< -1e-14))


def score_codes(data,n):
    # Role-by-role equivalence, preserving joint product codes for all roles.
    x=np.column_stack([a['index'][:,len(REF):].T for a in data.values()]).reshape(n,NR,-1)
    scores=[]
    for j in range(NR):
        _,idx=np.unique(np.ascontiguousarray(x[:,j]).view('V'+str(x.itemsize*x.shape[2])).ravel(),return_inverse=True)
        scores.append(idx.ravel())
    return np.column_stack(scores).astype(np.int32)


def groups(a):
    _,first=np.unique(a,return_index=True)
    return np.sort(first)


def summaries(data,route,mark):
    n=len(route['owner'])
    counts=np.empty((n,NR,len(DS),len(COUNTS)),np.int16)
    joints=np.empty((n,len(GATES),len(DS)),np.int16)
    point_joint=np.empty((n,len(GATES),len(DS)),bool)
    records=[]
    out={}
    for i,d in enumerate(DS):
        _,v=paired.read(d)
        require(v['vs24'].shape==(n,NR,250),'draw layout')
        w=v['vs24'][:,0]
        require(np.array_equal(bits(w),route['rates'][route['owner'],i]),'parent count identity')
        for j in range(NR):
            other=v['vs24'][:,j]
            win=v['over'][:,j]
            lose=v['under'][:,j]
            target=counts[:,j,i]
            for column,b in enumerate((other,win,lose,w&win,other&lose,w&~other,other&~w)):
                target[:,column]=bits(b)
            require(np.array_equal(target[:,5]-target[:,6],bits(w)-target[:,0]),'same-draw rescue accounting')
        for j,ids in enumerate(GATES.values()):
            y=w.copy()
            observed=np.ones(n,bool)
            for role in ids:
                y&=v['over'][:,role]
                observed&=data[d]['against'][:,role]>0
            joints[:,j,i]=bits(y)
            point_joint[:,j,i]=observed
        for key,idx in mark.items():
            if not key.startswith(('prior','box','gain_')):
                continue
            subset=v['vs24'][np.unique(idx)]
            common=bits(np.bitwise_and.reduce(subset,axis=0))
            for j,name in enumerate(LABELS):
                r=counts[idx,j,i,0]
                require(common[j]<=r.min(),'intersection bound')
                records.append(dict(sample=key,dataset=d,role=name,n=len(idx),distinct=len(subset),
                    point_min=r.min(),point_max=r.max(),common=common[j],any=bits(np.bitwise_or.reduce(subset[:,j],axis=0))))
        out[d]={k:v[k]for k in ('average','facets','observ')}
        print('loaded',d,n,'best',counts[:,:,i,0].max(0).tolist(),flush=True)
        del v
    require(np.array_equal(counts[:,0,:,0],joints[:,0]) and (counts[:,0,:,0]>1000).all(),'W recovery')
    return counts,joints,point_joint,out,records


def role_tables(data,draws,mark,counts,projected,passage,codes):
    n=len(codes)
    raw=np.stack([v['against24'] for v in data.values()],axis=2)
    pair=np.stack([v['against'] for v in data.values()],axis=2)
    deleted=np.stack([data[d]['all_delete'] for d in DS[:-1]],axis=2)
    strong=np.stack([data[d]['strong'] for d in DS[:-1]],axis=2)
    drop=np.stack([(data[d]['against_delete']>0).all(2)for d in DS[:-1]],axis=2)
    require(raw[:,0].all()and deleted[:,0].all(),'W control')
    records=[]; sets=[]; cols=[]; trims=[]
    for sample,idx in mark.items():
        for j,name in enumerate(LABELS):
            z=counts[idx,j]
            base=dict(sample=sample,role=name,n=len(idx))
            keys=codes[idx,j]
            leaders=groups(keys)
            records.append(dict(**base,scores=len(leaders),raw=raw[idx,j].all(1).sum(),
                plus_omit=(raw[idx,j,2]&deleted[idx,j].all(1)&raw[idx,j].all(1)).sum(),
                plus_strong=(strong[idx,j].all(1)&raw[idx,j].all(1)).sum(),
                W_over=(pair[idx,j]>0).all(1).sum(),W_under=(pair[idx,j]<0).all(1).sum(),
                W_over_omit=((pair[idx,j]>0).all(1)&drop[idx,j].all(1)).sum(),
                **record(z[:,:,0].min(1)),**record(z[leaders,:,0].min(1),'scores_'),
                **record(z[:,:,1].min(1),'over_'),**record(z[:,:,2].min(1),'under_'),
                **record(z[:,:,3].min(1),'both_'),**record(z[:,:,4].min(1),'reverse_both_')))
            for i,d in enumerate(DS):
                a=draws[d]
                vals=dict()
                for col,k in enumerate(COUNTS):
                    w=z[:,i,col]
                    vals[k+'_mean']=w.mean()
                    vals[k+'_median']=np.median(w)
                for col,k in enumerate(('micro','fp','auc','only_fp')):
                    vals['pass_'+k]='' if d==K else a['facets'][idx,j,col].mean()
                cols.append(dict(**base,dataset=d,raw=raw[idx,j,i].sum(),
                    W_over=(pair[idx,j,i]>0).sum(),W_under=(pair[idx,j,i]<0).sum(),
                    **record(z[:,i,0]),**vals))
                if d!=K and sample in ('routes','strong','RGD341','RGD093','box297','box298','prior297','prior298'):
                    omit=data[d]['against_delete'][idx,j,:]
                    smaller=data[d]['anchor_delete'][idx,j,:]
                    trims.append(dict(**base,dataset=d,W_over_every=(omit>0).all(1).sum(),
                               W_under_every=(omit<0).all(1).sum(),any_reverse=(omit<0).any(1).sum(),
                               **{k+'_avg_min':smaller[:,h].mean()for h,k in enumerate(MARGINS)},
                               **{k+'_worst':smaller[:,h].min()for h,k in enumerate(MARGINS)}))
        for j,key in enumerate(GATES):
            z=projected[idx,j]
            sets.append(dict(sample=sample,rule=key,n=len(idx),original=passage[idx,j].all(1).sum(),
                **record(z.min(1)),**{d+'_peak':z[:,i].max()for i,d in enumerate(DS)},
                **{d+'_mean':z[:,i].mean()for i,d in enumerate(DS)}))
    return records,cols,sets,trims


def contribution(data,draws,mark):
    for sample,idx in mark.items():
        for d,v in draws.items():
            for label,a in zip(PRESENT,('observ','average'),strict=True):
                x=v[a][idx]
                for c in CODES:
                    stages=decompose(x,c)
                    require(np.allclose(stages[2],stages[0]+stages[1]+stages[3],atol=2e-13,rtol=0)and
                          np.allclose(stages[2],stages[4]+stages[5],atol=2e-13,rtol=0),'decomposition')
                    for j,key in enumerate(VERSIONS):
                        y=stages[j]
                        for k,measure in enumerate(MARGINS):
                            if d==K and k<2: continue
                            yield dict(sample=sample,dataset=d,scale=label,baseline=c[0],change=key,n=len(idx),
                                metric=measure,**share(y[:,k]))


def breakdown(data,mark):
    for d,x in data.items():
        categories=x['categories']
        keys=x['index'][:,len(REF):].reshape(len(categories),-1,NR)
        for i,cat in enumerate(categories):
            metrics=['micro','fp','auc','ap','cut']
            block=x['product%02d'%i][:,[0,1,7,8,13]][keys[i]]
            for c in CODES:
                _,base,shift,cal,test=c
                require(np.array_equal(block[:,0,4],block[:,cal,4])and
                        np.array_equal(block[:,base,4],block[:,test,4])and
                        np.array_equal(block[:,test,2:4],block[:,0,2:4])and
                        np.array_equal(block[:,cal,2:4],block[:,base,2:4]),'product assignment')
                for op,xm in zip(VERSIONS,decompose(block,c),strict=True):
                    for sample in ('routes','strong','RGD341','RGD093','box297','box298','prior297','prior298'):
                        take=mark[sample]
                        y=xm[take]
                        yield dict(sample=sample,dataset=d,category=cat,baseline=c[0],change=op,n=len(take),
                                   **{m+'_'+k:v for j,m in enumerate(metrics)for k,v in share(y[:,j]).items()})


def examples(route,counts,joints,draws,data):
    place=route['owner']
    sel=OrderedDict()
    for i,key in enumerate(LABELS):
        sel['best_'+key]=closest(i,counts[:,:,:,0])
    for i,key in enumerate(GATES):
        sel['set_'+key]=closest(i,joints)
    for p in (16788756,12316734,12748272,16702319,4447594):
        q=np.flatnonzero((route['loc'][:,0]==2)&(route['loc'][:,1]==p))
        require(len(q)==1,'P34 representative')
        sel['P34_'+str(p)]=int(route['slot'][q[0]])
    for k,id_ in sel.items():
        at=place[id_]
        study,source,risk,cp,line,fp,safety=route['loc'][at]
        for j,role in enumerate(LABELS):
            rec=dict(sample=k,route=id_,first_study=STUDIES[study],position=source,
                     risk=pos.signals.RISK[risk],concentration=pos.CP[cp],line=line,t=route['cuts'][at,0],
                     u=route['cuts'][at,1],drop_both=safety,role=role,weak=counts[id_,j,:,0].min())
            for i,d in enumerate(DS):
                for name,v in zip(COUNTS,counts[id_,j,i],strict=True):
                    rec[d+'_'+name]=v
                for name,v in zip(original.METRICS,data[d]['observed'][id_,j],strict=True):
                    rec[d+'_'+name]=v
                for a,num in enumerate(MARGINS):
                    rec[d+'_average_'+num]=draws[d]['average'][id_,j,a]
            yield rec


def run(verify):
    start=time.monotonic()
    design=spec()
    meta,route=pos.read(('owner','slot','loc','cuts','rates'))
    mark=populations(route)
    n=meta['paths']
    print('samples',[(k,len(v))for k,v in mark.items()],flush=True)
    data={}
    for d in DS:
        rec,idx=ix.read_index(d,('index',))
        _,a=original.read(d,original.NUMBERS+tuple('product%02d'%i for i in range(len(rec['categories']))))
        data[d]=dict(**a,**idx,categories=rec['categories'])
    require(np.array_equal(np.all([data[d]['strong'][:,0]for d in DS[:-1]],axis=0),
                route['loc'][route['owner'],6]),'drop_both recovery')
    codes=score_codes(data,n)
    mark['score']=groups(codes[:,0])
    counts,joints,point_joint,draws,cores=summaries(data,route,mark)
    print('scores',len(mark['score']),round(time.monotonic()-start,2),flush=True)
    roles,cols,sets,trims=role_tables(data,draws,mark,counts,joints,point_joint,codes)
    tables=(roles,sets,cols,trims,contribution(data,draws,mark),breakdown(data,mark),
            cores,examples(route,counts,joints,draws,data))
    registry={}
    for k,t in zip(('roles','joint','balanced','delete','components','products','cores','representatives'),tables,strict=True):
        pp.public(OUT,k,t,verify,registry,part=2800)
        print(k,round(time.monotonic()-start,2),flush=True)
    ROWS.mkdir(parents=True,exist_ok=True)
    arrays={'counts':counts,'sets':joints,'point_sets':point_joint,'scores':codes}
    files={k:s.rs.stable_array(ROWS/(k+'.npy'),v,verify)for k,v in arrays.items()}
    require(design==spec(),'P35 sources unchanged')
    mark=dict(spec=design,files=files,tables=registry,paths=n,positions=len(route['loc']))
    s.rs.fixed(ROWS/'accepted.json',mark,verify)
    print('accepted',verify,digest(design),len(registry),round(time.monotonic()-start,2),flush=True)


def read(fields=None):
    mark=load(ROWS/'accepted.json')
    require(mark['spec']==spec(),'signed P35 summary')
    return mark,draw.reopen(ROWS,{k:mark['files'][k]for k in fields or mark['files']})


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pos.install()
    run(args.verify)
