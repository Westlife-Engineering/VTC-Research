"""Recover P27 primary settings before changing the concentration cutoff."""
from time import time
import numpy as np
import cp_data as cd
import cp_core as cc
from cp_data import (DS,V,M,K,R,p,s,hf,pr,prev,co,study,require,load,run_dir,hashfile,install,
           keyset,scan,rd,cm,OUT,CHUNKS,COLUMNS,FIRST,DIRECTIONS,csv_rows,REF,TOL)


def readback():
    rows=[r for r in csv_rows(FIRST)if int(r['joint'])]
    require(len(rows)==7 and all(int(r['full'])for r in rows),'primary witnesses')
    columns={}
    values={}
    for d in DS:
        root=run_dir('panorama-first-raw-'+d)
        rec=load(root/'accepted.json')
        require(rec['archive']==hashfile(root/'values.npz') and rec['columns'][:24]==list(REF)
                and rec['stamp']==load(rd.ROOT/'draw-first-v2.json')['stamp'],'first phase')
        columns[d]=rec['columns']
        with np.load(root/'values.npz',allow_pickle=False)as f:
            values[d]={k:f[k]for k in ('quality','cal_gate','test_gate','test','cal')}
    return rows,columns,values


def validate(data,x):
    rows,columns,values=readback()
    for i,r in enumerate(rows):
        sig,t=cd.GATES[i]
        require(r['signal']==sig and float(r['t'])==t,'threshold')
        a,b=(int(v)for v in hf.IDS[int(r['index'])])
        for d in DS:
            j=columns[d].index(r['case'])
            for ph in ('cal','test'):
                gate=x[ph,d]['trigger'][i]
                n=i*6
                require(int(r['case'][2:])==n+1 and np.array_equal(gate,values[d][ph+'_gate'][n]),'trigger')
                for _,_,y,c,m,_,ix,order in data[d].values():
                    mat,which=(c,ix)if ph=='cal'else (m,order)
                    observed=np.where(gate[which],mat[:,b],mat[:,a])
                    require(np.array_equal(observed,values[d][ph][which,j]),'answer lookup')
    return rows,columns,values


def data():
    rd.validate()
    bags,info,norm=cd.features()
    original,_,meta,fixed,ref,_,_,exact=hf.evidence()
    for d in DS:
        require(meta[d]['columns'][:len(hf.ARMS)]==list(hf.ARMS),'endpoints')
    ready=validate(original,bags)
    return original,fixed,ref,exact,bags,info,norm,ready


def spot(x,full=True):
    original,fixed,ref,exact,bags,_,_,(rows,columns,values)=x
    selection=[(i,14)for i in range(7)]+[(12,0),(9,47)]if full else [(3,14),(12,0)]
    for i,j in selection:
        start=time()
        r=rows[i]if i<len(rows)else rows[0]
        row=DIRECTIONS.index(int(r['index']))
        a,b=next((a,b)for a,b in CHUNKS if a<=row<b)
        grid=cd.grid(bags,i,j)
        view=cc.design(original,bags,i)
        f,stats=cc.block(view,grid,ref,fixed,exact,a,b,True)
        k=row-a
        if i<len(rows):
            for d in DS:
                want=values[d]['quality'][columns[d].index(r['case'])]
                got=np.r_[f[d+'_counts'][k,0],f[d+'_rank'][k,0]]
                require(np.allclose(got,want,rtol=0,atol=TOL),'P27 gate')
            take=(f['line']==k)&(f['state']==0)
            require(take.sum()==1 and f['diagnoses'][take,-1].all(),'P27 full reading')
        if i==12:
            for d in DS:
                target=fixed[d][COLUMNS[a:b,1]]
                got=np.concatenate((f[d+'_counts'][:b-a,0],f[d+'_rank'][:b-a,0]),1)
                require(np.allclose(got,target,atol=TOL,rtol=0),'unconstrained fixed high')
        print('spot',cd.NAMES[i],cm.NAMES[j],a,b,len(grid[0]),stats['raw'],
               stats['spare_iso_omit'],stats['new_full'],stats['full_improve_H'],time()-start,flush=True)


if __name__=='__main__':
    install()
    spot(data(),False)
