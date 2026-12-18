"""P28 inputs. Only visual fields and normal references are used to compute the two switches."""
from pathlib import Path
import sys
import numpy as np
import cp_maps as cm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'risk_panorama'))
import rp_data as rd
import rp_compute as parent
from rp_data import (DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
    load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,END)
from common6 import cohort

ROOT=R/'extension/concentration'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
TAG='concentration-response'
PROBE=('X_RO_2_FO','X_RO_8_FO')
GATES=(('MS0060',1.95),('MS0281',1.51),('MS0296',1.4),('MS0296',1.25),
       ('MS0297',1.32),('MS0298',1.25),('MS0307',1.3),('MS0553',1.22),
       ('MS1339',2.),('mean4',1.25),('MS0740',2.),('MS0165',2.6216141633010053),('all',0.))
ANCHOR=('MS0060','MS0296','MS0553')
NAMES=tuple(f'H{j+1:02d}'for j in range(len(GATES)))
CHANGES=tuple(hf.NUM[v['low'],v['high']] for v in hf.g.PROBES.values() if v['n_changed']==1)
DIRECTIONS=tuple(sorted(set(CHANGES)|set(rd.DIRECTIONS)))
PAIRS=tuple(hf.PAIRS[j]for j in DIRECTIONS)
COLUMNS=np.array(hf.IDS[list(DIRECTIONS)],np.int32)
BATCH=64
CHUNKS=tuple((a,min(a+BATCH,len(PAIRS)))for a in range(0,len(PAIRS),BATCH))
FIRST=rd.OUT/'recheck/first/overview.csv'
require(len(PAIRS)==1274 and len(CHANGES)==738 and tuple(cm.DESIGN[14])==('merger',3,12)
        and PROBE in PAIRS and all((b,a)in PAIRS for a,b in PAIRS),'factorial scope')


def roster():
    members=hf.catalog()
    return [dict(row=i,reverse_row=PAIRS.index((b,a)),single=int(n in CHANGES),
            P26=int(n in rd.ORIGIN),P26_reverse=int(n in rd.DIRECTIONS[len(rd.ORIGIN):]),
            witness=int((a,b) in (PROBE,PROBE[::-1])),**members[n])
            for i,((a,b),n)in enumerate(zip(PAIRS,DIRECTIONS,strict=True))]


def drivers():
    return [dict(gate=name,risk=g,threshold=t if g!='all'else '',first_case=j+1 if j<7 else '')
                for j,(name,(g,t))in enumerate(zip(NAMES,GATES,strict=True))]


def concentration():
    return [dict(code=k,field=field,top=a,denominator=b)
              for k,(field,a,b) in zip(cm.NAMES,cm.DESIGN,strict=True)]


def evidence(ph,d,stamp):
    refs,q=cohort(d,ph)
    maps=study.open_column(d,ph,'input')[:,:4]
    risk=rd.fields(ph,d,stamp)
    folder=run_dir(study.tag(ph,d))
    original=np.load(folder/'scores.npy',mmap_mode='r')
    require(original.shape==(len(q),1413) and keyset(q)==load(folder/'accepted.json')['order'],
            'P9 order')
    rows=[]
    x=np.zeros((len(q),len(cm.NAMES)),np.float64)
    ref=np.zeros_like(x)
    norm={}
    for key in sorted(refs):
        ix=np.flatnonzero([r['category']==key for r in q])
        normal=study.reference(d,key)
        n=len(normal)
        require(n==len(refs[key]) and {r['group_id']for r in refs[key]}.isdisjoint(
                    q[j]['group_id']for j in ix),'normal groups')
        a=cm.features(maps[ix],normal)
        require(np.isfinite(a).all() and a.shape==(n+len(ix),len(cm.NAMES)) and
                0<=a.min()<=a.max()<=1 and a.dtype==np.float64,'concentration')
        v=cm.tail_check(maps[ix],normal)
        expected=original[ix][:,[rd.RISKS.index(k)for k in ANCHOR]]
        require(np.array_equal(v[n:],expected)and np.array_equal(rd.m.robust(v,n)[n:],
                  risk[[rd.RISKS.index(k)for k in ANCHOR]][:,ix].T),'P9 reference '+key)
        x[ix]=a[n:]
        ref[ix]=np.median(a[:n],axis=0)
        norm[key]=a[:n]
        rows.append(dict(dataset=d,phase=ph,category=key,images=len(ix),normal=n,
            normal_order=keyset(refs[key]),query_order=keyset([q[j]for j in ix]),
            reference=rd.sha(a[:n].tobytes()),check=rd.sha(v[n:].tobytes())))
    gates=np.stack([np.ones(len(q),bool)if key=='all'else risk[rd.RISKS.index(key)]>=cut
                   for key,cut in GATES])
    require(gates.shape==(len(GATES),len(q))and sum(r['images']for r in rows)==len(q),'coverage')
    return dict(values=x,median=ref,trigger=gates),rows,norm


def features():
    stamp=study.check()
    bags={}
    info=[]
    refs={}
    for ph,d in study.SPLITS:
        val,rows,norm=evidence(ph,d,stamp)
        bags[ph,d]=val
        info.extend(rows)
        for cat,x in norm.items():
            require(np.array_equal(refs.setdefault((d,cat),x),x),'normal support')
        print(ph,d,val['values'].shape,int(val['trigger'].sum()),flush=True)
    require(sum(len(x)for x in refs.values())==876 and len(bags)==7,'seven panels')
    return bags,info,refs


def grid(bags,i,j):
    # Outside H, the two answers coincide for every setting. Coalesce these rows
    # at the first observed in-H value in the same library.
    coords={}
    native={}
    for d in DS:
        fields=[]
        for ph in ('cal','test'):
            src=bags[ph,d]
            u=src['values'][:,j]
            h=src['trigger'][i]
            fields.append(u[h])
        axis=np.r_[np.unique(np.concatenate(fields)),np.inf]
        require(len(axis)>1 and axis[0]>=0 and axis[-2]<=1,'coordinate range')
        for ph in ('cal','test'):
            src=bags[ph,d]
            z=np.where(src['trigger'][i],src['values'][:,j],axis[0])
            coords[ph,d]=np.column_stack((np.zeros_like(z),z))
        native[d]=axis
    shared=np.unique(np.concatenate(list(native.values())))
    pos={d:np.searchsorted(native[d],shared)for d in DS}
    return shared,native,pos,coords


def directions(bags,a,b,i):
    # Restrictions to H. Shape (images, directions), filled from actual endpoints only.
    lo,hi=COLUMNS[a:b].T
    outside={}
    for ph in ('cal','test'):
        for d in DS:
            outside[ph,d]=bags[ph,d]['trigger'][i]
    return lo,hi,outside


if __name__=='__main__':
    install()
    x,meta,normal=features()
    print(len(meta),len(normal),len(PAIRS))
    for i,name in enumerate(NAMES):
        lengths=[len(grid(x,i,j)[0])for j in range(len(cm.NAMES))]
        print(name,min(lengths),max(lengths),sum(lengths),sum(lengths)*2*len(PAIRS),flush=True)
