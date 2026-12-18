"""P20c crossed response offsets, with the lower side unchanged."""
from pathlib import Path
import sys
import numpy as np
from common6 import ALL,DS,R,require

DIR=Path(__file__).resolve().parent
RUN=R/'extension/width_swap'
OUT=DIR/'results'
LOCK=RUN/'protocol.json'
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'split_width')]
from authority import install as authorize
authorize()
import width_replay as old
from width_analysis import ap_parts
p=old.design
HARD={a:p.SEEN[v['context'],v['low'],0.] for a,v in p.DESIGN.items() if v['high']!=0}
WIDE=tuple(HARD)
RI=tuple('R_'+a for a in WIDE)
BI=tuple('B_'+a for a in WIDE)
ARMS=ALL+p.PATHS+RI+BI
AT={a:i for i,a in enumerate(ARMS)}
LO=np.array([p.PATHS.index(HARD[a]) for a in WIDE])
HI=np.array([p.PATHS.index(a) for a in WIDE])
N0=len(ALL)
N1=N0+len(p.PATHS)
require(len(WIDE)==2184 and len(AT)==len(ARMS)==6784 and HARD['SW2022']=='SW2016','inventory')


def tag(d):
    return 'swap-assess-'+d


def names(a):
    return dict(H=HARD[a],R='R_'+a,B='B_'+a,W=a)


def pairs():
    return {a+'_'+b:[(names(k)[a],names(k)[b]) for k in WIDE]
            for a,b in ('WH','RH','BH','WB','WR')}


TERMS=dict(interaction=(1,-1,-1,1),residual=(-.5,.5,-.5,.5),offset=(-.5,-.5,.5,.5))


def contrasts(k):
    return [(a,[(name,w) for name,w in zip(names(a).values(),TERMS[k],strict=True)]) for a in WIDE]


def crossed(h,w,bh,bw):
    require(h.shape==w.shape==bh.shape==bw.shape and all(v.dtype==np.float64 and
             np.isfinite(v).all() for v in (h,w,bh,bw)),'score inputs')
    diff=bw-bh
    r=w-diff
    b=h+diff
    require(np.isfinite(r).all() and np.isfinite(b).all() and
            np.max(abs(((w-h)-(r-h))-(b-h)))<1.e-12,'uncrossed values')
    return r,b


def high_flags(phase,ds):
    maps=old.prior.maps
    signals=p.fields(maps.fields(phase,ds,maps.check()))
    return np.column_stack([signals[s]>=t for s,t,_,_ in p.SETTINGS])


def data(phase,ds,stamp):
    q,x,meta=old.data(phase,ds,stamp)
    z=high_flags(phase,ds)
    first=x[:,:N1]
    y=first[:,N0:]
    shift=meta['shift']
    pc=meta['choices']
    require(z.shape==(len(q),12) and np.array_equal(y,np.take_along_axis(x[:,:N0],pc,axis=1))
            and np.array_equal(x[:,N1:N1+len(p.PATHS)],x[:,[ALL.index('AP192')]]+shift)
            and np.array_equal(x[:,N1+len(p.PATHS):],y-shift),'source values')
    panel=np.empty((len(q),len(ARMS)),np.float64)
    panel[:,:N1]=first
    for i in range(12):
        block=slice(i*182,(i+1)*182)
        low,wide=LO[block],HI[block]
        hard,soft=y[:,low],y[:,wide]
        b0,b1=shift[:,low],shift[:,wide]
        mask=~z[:,i]
        r,b=crossed(hard,soft,b0,b1)
        require(np.array_equal(pc[mask][:,low],pc[mask][:,wide]) and np.array_equal(b0[mask],b1[mask])
                and np.array_equal(r[mask],hard[mask]) and np.array_equal(b[mask],soft[mask]),'low side')
        for j,v in enumerate((r,b)):
            start=N1+j*len(HI)+i*182
            panel[:,start:start+182]=v
    return q,panel,z


def parts(y,scores,high):
    y=np.asarray(y,bool)
    hi=np.asarray(high,bool)
    low,actual=ap_parts(y,scores,hi)
    _,within=ap_parts(y,scores,hi,True)
    return dict(low=low,within=within,across=actual-within,ap=actual+low)


def attribution(ds,q,x,z,est,product,cats):
    # At fixed context, high-side observations see a single choice for each high width.
    keys=('low','within','across','ap')
    totals=np.zeros((4,len(ARMS)))
    categories=np.array([s['category'] for s in q])
    gold=np.array([bool(s['gold']) for s in q])
    local=[]
    for j,ct in enumerate(cats):
        sub=categories==ct
        for i in range(12):
            a=[k for k in p.PATHS if p.DESIGN[k]['context']==i]
            arms=a+['R_'+k for k in a if k in HARD]+['B_'+k for k in a if k in HARD]
            at=[AT[k] for k in arms]
            values=parts(gold[sub],x[sub][:,at],z[sub,i])
            np.testing.assert_allclose(values['ap'],product['ap'][j,at],rtol=0,atol=1.e-12)
            for k in range(4):
                totals[k,at]+=values[keys[k]]/len(cats)
            local.extend(dict(dataset=ds,category=ct,arm=arm,
                              **{k:float(v[b]) for k,v in values.items()}) for b,arm in enumerate(arms))
    np.testing.assert_allclose(totals[3,N0:],est['ap'][0,N0:],rtol=0,atol=1.e-12)
    out=[]
    for a in WIDE:
        idx=[AT[k] for k in names(a).values()]
        values=totals[:,idx]
        row=dict(dataset=ds,arm=a)
        for k,v in zip(keys,values,strict=True):
            for key,w in zip(names(a),v,strict=True):
                row[k+'_'+key]=float(w)
            row[k+'_effect']=float(v[3]-v[0])
            for effect,term in TERMS.items():
                row[k+'_'+effect]=float(v@term)
            require(abs(row[k+'_effect']-row[k+'_residual']-row[k+'_offset'])<1.e-12,'additivity')
        for field in ('H','R','B','W','effect',*TERMS):
            require(abs(sum(row[k+'_'+field] for k in keys[:3])-row['ap_'+field])<1.e-12,'AP sum')
        out.append(row)
    for context in range(12):
        sub=out[context*182:(context+1)*182]
        for field in ('H','R','B','W'):
            require(np.ptp(np.array([r['within_'+field] for r in sub]).reshape(14,13),axis=0).max()
                    <1.e-12,'high branch changed across lower widths')
    return dict(credit=out,credit_product=local)
