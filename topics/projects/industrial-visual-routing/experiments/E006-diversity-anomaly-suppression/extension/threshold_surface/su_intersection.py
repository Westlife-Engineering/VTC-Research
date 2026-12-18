"""P34. A whole rectangle must work throughout the same draws within each library."""
from argparse import ArgumentParser
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import su_ranges as ranges
import su_uniform as common
from su_ranges import (a,rect,h,pp,DS,OUT,require,hashfile,scan,position,simple,finite)

RECEIPT=h.ROOT/'intersection.json'
FLOORS=tuple(range(1000,1061,10))
FILES=('INTERSECTION.md','su_intersection.py','su_uniform.cpp','su_uniform.py','test_su_uniform.py')
WINDOWS=(('P31-MS0297',1,(.435,.435696935861624),1.1991620322639358,1.2615626882642552),
         ('P31-MS0298',2,(.435696935861624,),1.1539175701269417,1.2286884338801478))


def load():
    record,v=ranges.read(['loc','slots','weak','route','score'])
    x=SimpleNamespace(**v)
    x.grid=scan.open_grid()
    x.axis,x.line,x.state,x.fp,x.strong=x.loc.T
    x.uaxis=x.grid[2][h.CP]
    x.u=x.axis%len(x.uaxis)
    x.z=x.axis//len(x.uaxis)
    x.record=record
    x.prior=[]
    for key,description in record['tables'].items():
        f=OUT/(key+'.csv')
        require(hashfile(f)==description['sha256'],'P34 box proof')
        if key=='rectangles':
            x.prior=h.csv_rows(f)
    require(x.prior,'P34 box table')
    x.bits=[]
    for j,d in enumerate(DS):
        _,r=a.joint.read(d,('mask','counts'))
        require(r['mask'].shape[1]==250 and r['mask'].dtype==np.uint8 and
                np.array_equal(pp.POPCOUNT[r['mask']].sum(1),r['counts'][:,0]),'P34 masks '+d)
        x.bits.append(r['mask'])
    return x


def band(r,z,line,a,b,c,d):
    p,q=np.searchsorted(r.axis,[len(r.uaxis)*z+a,len(r.uaxis)*z+b+1])
    ids=p+np.flatnonzero((r.line[p:q]==line)&(r.state[p:q]>=c)&(r.state[p:q]<=d))
    require(len(ids)==(b-a+1)*(d-c+1),'missing rectangle cells')
    return ids


def intersection(r,ids):
    result=[]
    for j,raw in enumerate(r.bits):
        slots=np.unique(r.slots[ids,j])
        v=raw[slots]
        common=np.bitwise_and.reduce(v,axis=0)
        n=int(np.unpackbits(common).sum())
        lowest=int(pp.POPCOUNT[v].sum(1).min())
        any_n=int(np.unpackbits(np.bitwise_or.reduce(v,axis=0)).sum())
        require(0<=n<=lowest<=any_n<=2000,'nested common draws')
        result.append((n,lowest,any_n))
    floor=min(k[0]for k in result)
    require(min(k[1]for k in result)==int(r.weak[ids].min()),'pointwise span')
    return dict(same_min=floor,point_min=int(r.weak[ids].min()),point_max=int(r.weak[ids].max()),
                all_strong=int(r.strong[ids].all()),cells=len(ids),routes=len(np.unique(r.route[ids])),
                scores=len(np.unique(r.score[ids])),
                **{d+'_'+k:v for d,values in zip(DS,result,strict=True)
                   for k,v in zip(('same','lowest','any'),values,strict=True)})


def old_rows(r):
    for key,z,cuts,t0,t1 in WINDOWS:
        t=r.grid[2][h.RISK[z]]
        i,j=np.searchsorted(t,[t0,t1])
        require(t[i]==t0 and t[j]==t1,'P31 endpoints')
        rows=[]
        for u in cuts:
            k=np.searchsorted(r.uaxis,u)
            rows.append(band(r,z,2,k,k,i+1,j))
        yield dict(source=key,risk=h.RISK[z],line=2,scope='P31',method='t',over=1000,
                   u_open='',u_closed='',t_open=t0,t_closed=t1,**intersection(r,np.concatenate(rows)))
    for rec in r.prior:
        z=h.RISK.index(rec['risk'])
        line=int(rec['line'])
        b=tuple(int(rec[k])for k in ('u_first','u_last','t_first','t_last'))
        ids=band(r,z,line,*b)
        fields=intersection(r,ids)
        require([fields[k]for k in ('cells','routes','scores','point_min','point_max')]==
                [int(rec[k])for k in ('cells','routes','scores','minimum','maximum')],'box replay')
        yield dict(source='P34',**{k:rec[k]for k in ('risk','line','scope','method','over','u_open',
                   'u_closed','t_open','t_closed','u_first','u_last','t_first','t_last')},**fields)


def new_rows(r):
    strict=np.flatnonzero(r.weak>1000)
    for z,risk in enumerate(h.RISK):
        t=r.grid[2][risk]
        for line in range(len(h.LINES)):
            ii=strict[(r.z[strict]==z)&(r.line[strict]==line)]
            if not len(ii):
                continue
            for scope,strong in (('full',False),('drop_both',True)):
                for floor in FLOORS:
                    ok=ii[r.weak[ii]>floor]
                    if strong:
                        ok=ok[r.strong[ok]>0]
                    if not len(ok):
                        break
                    masks=np.stack([v[r.slots[ok,j]]for j,v in enumerate(r.bits)],axis=1)
                    boxes=common.boxes(r.uaxis,t,r.u[ok],r.state[ok],masks,floor)
                    require('cells'in boxes,'lost eligible singles')
                    for key,b in boxes.items():
                        a1,a2,b1,b2=b
                        ids=band(r,z,line,*b)
                        row=intersection(r,ids)
                        require(row['same_min']>floor and (not strong or row['all_strong']),
                                'joint box floor or single-deletion margins')
                        ua,ub,ta,tb=rect.split(r.uaxis,t,b)
                        u,cut=simple(ua,ub),simple(ta,tb)
                        q=position(r,z,line,u,cut)
                        require(q>=0 and q in ids and ua<u<=ub and ta<cut<=tb,'rectangle representative')
                        yield dict(risk=risk,line=line,arm=h.labels()[line]['arm'],scope=scope,over=floor,
                            method=key,eligible=len(ok),u_bins=a2-a1+1,t_bins=b2-b1+1,u_first=a1,u_last=a2,
                            t_first=b1,t_last=b2,u_open=finite(ua),u_closed=finite(ub),t_open=finite(ta),
                            t_closed=finite(tb),du=finite(ub-ua),dt=finite(tb-ta),area=finite((ub-ua)*(tb-ta)),
                            simple=q,u=u,t=cut,simple_min=int(r.weak[q]),**row)
                        if floor==1000 and key=='area':
                            print('uniform',risk,line,scope,len(ids),ua,ub,ta,tb,q,
                                  [row[d+'_same'] for d in DS],flush=True)
            print('done',risk,line,len(ii),flush=True)


def spec():
    return dict(files={k:hashfile(h.HERE/k)for k in FILES},kernel=common.kernel()[1],
                ranges=hashfile(ranges.ROOT/'accepted.json'),floors=list(FLOORS))


def run(verify):
    settings=spec()
    r=load()
    prior=list(old_rows(r))
    print('P31',prior[:2],flush=True)
    current=list(new_rows(r))
    tables={}
    pp.public(OUT,'same_draw_tests',prior,verify,tables)
    pp.public(OUT,'same_draw_rectangles',current,verify,tables)
    require(settings==spec(),'changed intersection inputs')
    h.s.rs.fixed(RECEIPT,dict(spec=settings,tables=tables),verify)
    print('accepted',verify,len(current),len(prior),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    h.install()
    run(args.verify)
