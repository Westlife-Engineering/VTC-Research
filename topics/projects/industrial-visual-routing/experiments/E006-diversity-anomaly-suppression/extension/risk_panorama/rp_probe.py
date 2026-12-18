"""Direct E006 scoring of a reported gate, using only signed P9 and endpoint responses."""
from argparse import ArgumentParser
import numpy as np
import rp_compute as rc
import rp_overlap as old
from rp_data import (hf,prev,ev,p,REF,DS,V,M,K,study,require,RISKS,DIRECTIONS,CHUNKS,
            TOL,hc,install,load,ARMS,run_dir)
from rebuild import score,read


def recover(d,phase,gates,stamp):
    q,risk,scores=read(d,phase)
    z=study.fields(phase,d,stamp)
    out=[scores[k]for k in REF]
    for name,low,high,bound in gates:
        trigger=risk['mean4']if name=='mean4'else z[:,RISKS.index(name)]
        out.append(np.where(trigger>=bound,scores[high],scores[low]))
    return q,np.column_stack(out)


def measure(d,ref,c,a,u,x,settings):
    cuts,raw,detail=score(d,ref,(c,a),(u,x))
    merged,rounded,_=score(d,ref,(c,p.merge(a)),(u,p.merge(x)))
    target=np.array([[cuts.cuts[row['category']][k]for k in ref]for row in u])
    labels=np.array([0 if not row['gold']else 1 if row.get('micro')else 2 for row in u])
    inclusive=p.merge(x)>=p.merge(target)
    alarm=np.array([inclusive[labels==t].sum(0)for t in (1,0)])
    require(np.array_equal(x>(target-1.e-6),inclusive) and
            np.array_equal(x>(target+1.e-6),p.merge(x)>p.merge(target)),'calibration precision')
    gains=np.min(np.array([np.stack([q[0,24:]-q[0,:24].max(),q[1,:24].min()-q[1,24:]])
                           for q in (raw,rounded,alarm)]),0)
    if d!=K:
        retained=[]
        for i in range(len(detail)):
            keep=np.delete(detail,i,axis=0)
            a=keep[:,[0,1,5]].sum(0)
            a[2]/=len(keep)
            retained.append((a[0,24:]>a[0,:24].max())&(a[1,24:]<=a[1,:24].min())&
                            (a[2,24:]>=a[2,:24].max()-TOL))
        held=np.array(retained).sum(0)
        auc=np.minimum(raw[3,24:]-raw[3,:24].max(),rounded[3,24:]-rounded[3,:24].max())
        iso=raw[5,24:]-raw[5,:24].max()
        print(d,'worst micro & FP over all three',gains.T,'worst AUC gap',auc,'raw 5% gap',iso,
                  'omissions',held,flush=True)
        passed=(gains>0).all(0)&(auc>=-TOL)&(iso>0)&(held==len(detail))
    else:
        ap=np.stack([q[4,24:]-q[4,:24].max()for q in (raw,rounded)])
        print(d,'AP gaps',ap.T,flush=True)
        passed=(ap>0).all(0)
    for j,(sig,key,t)in enumerate(settings):
        print(d,sig,key,t,'raw',raw[:,24+j],'merged',rounded[:,24+j],'full',passed[j],flush=True)
    return raw[:,24:],rounded[:,24:],passed


def main(name,arm,threshold):
    install()
    stamp=rc.check()
    prior=study.check()
    num=int(arm[2:])-1
    require(arm==f'HF{num+1:05d}'and num in DIRECTIONS and np.isfinite(threshold),'case')
    ix=DIRECTIONS.index(num)
    root,h,z,axes=old.header(name,stamp)
    k=np.searchsorted(z,threshold)
    a,b=next((j,t)for j,t in CHUNKS if j<=ix<t)
    _,f=old.piece(root,h,a,b)
    all_ok=True
    with f:
        for d in DS:
            gate=[(name,*hf.PAIRS[num],threshold)]
            parts=[recover(d,phase,gate,prior)for phase in ('cal','test')]
            raw,rounded,passed=measure(d,(*REF,'probe'),*parts[0],*parts[1],[(name,arm,threshold)])
            loc=(ix-a,np.searchsorted(axes[d],threshold))
            require(np.array_equal(raw[:3,0],f[d+'_counts'][loc][:3]) and
               np.array_equal(rounded[:2,0],f[d+'_counts'][loc][5:7]) and
               np.allclose(np.r_[raw[3:,0],rounded[3:,0]],f[d+'_rank'][loc],rtol=0,atol=TOL),
                'reconstructed qualities')
            all_ok&=bool(passed[0])
        hit=(f['line']==ix-a)&(f['state']==k)
        expect=np.any(f['diagnoses'][hit,-1])
        require(all_ok==expect,'gate conditions')
    print('verified',name,arm,hf.PAIRS[num],threshold,all_ok,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('signal')
    ap.add_argument('arm')
    ap.add_argument('threshold',type=float)
    a=ap.parse_args()
    main(a.signal,a.arm,a.threshold)
