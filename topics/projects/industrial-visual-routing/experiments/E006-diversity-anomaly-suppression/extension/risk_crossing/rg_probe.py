"""Use two registered P29c assignments and a reference-only gate to check P31 independently."""
from argparse import ArgumentParser
import numpy as np

import rg_data as t
from rg_data import DS,V,M,K,require,hashfile,load

CASES=(('TF08071',1.25),('TF06849',1.4))
BASE=t.ROOT.parent/'tri_frontier/replay'
PROFILE='86a8a20898955af5d544eaa3428fd5da0537bca15279b82b898b78e8e20579d0'


def expected():
    rec=load(BASE/'accepted.json')
    design=rec['design']
    require(t.digest(design)==rec['stamp']==PROFILE and hashfile(BASE/'paths.npz')==design['paths'],
           'P29c frozen assignment')
    r={}
    with np.load(BASE/'paths.npz',allow_pickle=False)as f:
        q=f['mapping']
        route=f['instructions']
        for i,(case,cut)in enumerate(CASES):
            at=int(case[2:])-1
            k='selections/part-%03d.csv'%(at//4000+1)
            path=t.HERE.parent/'tri_frontier/results'/k
            require(hashfile(path)==design['tables'][k]['sha256'],'case table')
            row=t.csv_rows(path)[at%4000]
            token=tuple(row[key]for key in ('low','upper','other','side'))
            line=t.ACTIONS.index(token)
            require(row['case']==case and float(row['t'])==t.WITNESSES[i]and
                    row['cell']==('H04-CP31'if i==0 else 'H03-CP31'),'reference selection')
            r[i]=(line,cut,{k:f[k][at]for k in (*DS,V+'_min',M+'_min')},
                  route[q[at]],design['inputs']['endpoints'],design['inputs']['order'],f['stops'])
    return r


def confirm(witness,axis,index,out,first):
    line,t0,readings,assignment,names,order,stops=witness
    l,u,b,side=t.ACTIONS[line]
    before=0
    for (ph,d),stop in zip(order,stops,strict=True):
        h=axis[ph+'-'+d]>=t0
        active=axis[ph+'-'+d+'-concentrated']
        use=active if side==t.SIDES[0] else ~active
        now=np.where(h,np.where(use,names.index(u),names.index(b)),names.index(l))
        require(np.array_equal(assignment[before:stop],now),'P29c assignment '+ph+d)
        before=stop
    local=line-first
    pos=np.searchsorted(axis['joint'],t0)
    ix=np.flatnonzero((out['line']==local)&(out['state']==pos))
    require(len(ix)==1 and out['diagnoses'][ix[0],-1],'P29c full gate')
    for d in DS:
        native=np.searchsorted(axis[d],t0)
        v=np.r_[out[d+'_counts'][local,native],out[d+'_rank'][local,native]]
        require(np.array_equal(v[:7],readings[d][:7]) and np.allclose(v[7:],readings[d][7:],rtol=0,atol=t.TOL),
               'P29c native '+d)
        if d!=K:
            require(np.allclose(out[d+'_held'][ix[0]].min(0),readings[d+'_min'],rtol=0,atol=t.TOL),
                    'P29c omitted products')
    print('matched',CASES[index],line,pos,flush=True)


def smoke(data):
    known=expected()
    for i in (0,1,len(t.STEPS)-1):
        view,axis,rec=t.project(data,i)
        a=known[i][0] if i in known else 412
        b=a+3
        out,stats=t.block(view,a,b,True)
        if i in known:
            confirm(known[i],axis,i,out,a)
        print('tested',rec['name'],a,b,stats['raw'],stats['spare_iso_omit'],flush=True)


if __name__=='__main__':
    t.install()
    smoke(t.support()[0])

