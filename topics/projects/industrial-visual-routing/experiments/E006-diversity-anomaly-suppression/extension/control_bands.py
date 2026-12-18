"""Simultaneous control comparisons on an agreed paired bootstrap; count sign checks separately."""
import numpy as np
from common6 import require
from statistics6 import read_calibration

CONTROLS=('V','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK',
          'MMR_A_FIRST','MMR_A_NORM','KEEP_GRID','DINO192','PC_MAP_1','PC_MAP_5')


def indices(arms,paths):
    ix={a:j for j,a in enumerate(arms)}
    require(len(ix)==len(arms) and len(set(paths))==len(paths)>0,'arm coverage')
    return np.array([ix[a] for a in CONTROLS]),np.asarray([ix[a] for a in paths])


def radii(ds,arms,paths,est):
    ref,ids=indices(arms,paths)
    rows=[]
    for metric,matrix in est.items():
        require(matrix.shape[1]==len(arms) and np.isfinite(matrix[0]).all(),'invalid draws')
        e=matrix[1:,ids]-matrix[0,ids]
        r=matrix[1:,ref]-matrix[0,ref]
        valid=np.isfinite(e).all(1)&np.isfinite(r).all(1)
        require(valid.any(),'empty joint support')
        e,r=e[valid],r[valid]
        radius=np.quantile(np.maximum(e.max(1)-r.min(1),r.max(1)-e.min(1)),.95)
        rows.append(dict(dataset=ds,metric=metric,family='all_controls',comparisons=len(ids)*len(ref),
                         radius=radius,reps=int(valid.sum())))
    return rows


def screen(ds,arms,paths,est,calibration,q,x):
    ref,ids=indices(arms,paths)
    sel=np.r_[ref,ids]
    cal=read_calibration(calibration)
    require(cal.arm_ids==arms and x.shape==(len(q),len(arms)),'control order')
    m=np.zeros((3,len(sel)),int)
    fp=np.zeros_like(m)
    micro=np.array([bool(v.get('micro')) for v in q])
    normal=np.array([not v['gold'] for v in q])
    names=np.array([v['category'] for v in q])
    require(set(names)==set(cal.cuts),'missing product')
    for name in sorted(cal.cuts):
        k=np.flatnonzero(names==name)
        raw=x[np.ix_(k,sel)]
        tau=np.asarray([cal.cuts[name][arms[j]] for j in sel])
        for i,v in enumerate((-1.e-6,0.,1.e-6)):
            flag=raw>(tau+v)
            m[i]+=flag[micro[k]].sum(0)
            fp[i]+=flag[normal[k]].sum(0)
    require(np.array_equal(m[1],est['micro_tp'][0,sel]) and np.array_equal(fp[1],est['fp'][0,sel]),
            'nominal counts')
    n=len(ref)
    auc,ap=est['auroc'][0,sel],est['ap'][0,sel]
    ok=auc[n:]>=auc[:n].max()-1.e-14
    stress=(m[:,None,n:]>m[None,:,:n].max(2)[:,:,None])&(fp[:,None,n:]<=fp[None,:,:n].min(2)[:,:,None])&ok
    margin=ap[n:]-ap[:n].max()
    passed=margin>0 if ds=='KSDD2' else stress[1,1]
    return [dict(dataset=ds,arm=a,screen=int(passed[j]),strict=int(stress[1,1,j]),
            eps_all_count=int(stress[:,:,j].sum()),micro_margin=int(m[1,n+j]-m[1,:n].max()),
            false_margin=int(fp[1,:n].min()-fp[1,n+j]),auroc_margin=auc[n+j]-auc[:n].max(),ap_margin=margin[j])
            for j,a in enumerate(paths)]
