"""P32. Independent per-image and quality replay from P29c."""
import numpy as np
import arc_data as t
from arc_data import prior,require

BASE=prior.BASE
PROFILE=prior.PROFILE



def expected():
    rec=t.load(BASE/'accepted.json')
    design=rec['design']
    require(t.digest(design)==rec['stamp']==PROFILE and t.hashfile(BASE/'paths.npz')==design['paths'],
           'P29c frozen assignment')
    r={}
    with np.load(BASE/'paths.npz',allow_pickle=False)as f:
        q=f['mapping']
        route=f['instructions']
        for k,((case,z,c,u,line),(tag,gate,cut))in enumerate(zip(t.anchors(),t.WITNESS,strict=True)):
            at=int(case[2:])-1
            j=t.SETTINGS.index((z,c,'prior',u))
            require(tag==case and t.GRID[j//4]['source']==case and t.HG[gate]==z,'case lookup')
            r[j]=(line,cut,{h:f[h][at]for h in (*t.DS,t.V+'_min',t.M+'_min')},
                  route[q[at]],design['inputs']['endpoints'],design['inputs']['order'],f['stops'])
    require(len(r)==6,'all anchors')
    return r


def confirm(witness,axis,index,out,first):
    cases={i:t.GRID[i//len(t.RISK)]['source']for i in range(24)}
    return t.bound(prior.confirm,t=t,CASES=cases)(witness,axis,index,out,first)


def smoke(data):
    known=expected()
    for j in (*known,len(t.SETTINGS)-1):
        view,axis,rec=t.project(data,j)
        a=known[j][0]if j in known else 481
        f,stats=t.block(view,a,min(a+3,len(t.ACTIONS)),True)
        if j in known:
            confirm(known[j],axis,j,f,a)
        print('tested',rec['name'],a,stats['raw'],stats['spare_iso_omit'],flush=True)
