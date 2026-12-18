"""P21. Decompose every signed P4/P8 branch swap at the fixed gate."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
EXT=HERE.parent
sys.path[:0]=[str(EXT/k) for k in ('','expanded_normal','conditional','scales')]
from authority import install as install_current
install_current()
import en_audit as en
import scale_run as p8
import route_statistics as rs
from common6 import DS,ALL,R,cohort,hashfile,digest,keyset,run_dir,load,require,csv_rows
from verification.archived import install
from statistics6 import read_calibration
from control_bands import CONTROLS
from analysis6 import checked_csv

p4=p8.p4
g=p4.g
a=p8.a
b=en.plan
c=b.p5_confirmation
LOCK=R/'extension/centering/seal.json'
OUT=HERE/'results'
REF=CONTROLS+b.p5.ARMS
NORMAL=b.tag('full')
ALIAS=(g.LOW,g.HIGH)
STATIC=g.COMBINED+b.p5.ARMS+ALIAS
POLICY={}
OVERLAP={}
for k,r in g.PROBES.items():
    POLICY[k]=dict(arm=k,family=r['group'],axis=r['changes'] or r['group'],
             changes=r['n_changed'],gate='risk',low=r['low'],high=r['high'])
for k,r in a.SWITCHES.items():
    pair=r['low_arm'],r['high_arm']
    if r['gate']=='risk' and pair in g.NAMES:
        OVERLAP[k]=g.NAMES[pair]
    else:
        POLICY[k]=dict(arm=k,family='scale',axis=r['axis'],changes=1,
           gate=r['gate'],low=pair[0],high=pair[1])
FIELDS=tuple(POLICY)
NAMES={key:np.array([STATIC.index(r[key]) for r in POLICY.values()]) for key in ('low','high')}
GATE=np.array([a.GATES.index(r['gate']) for r in POLICY.values()])
REVERSE={(r['gate'],r['low'],r['high']):k for k,r in POLICY.items()}
ABSENT=tuple(k for k,r in POLICY.items() if 'I_12' in (r['low'],r['high']))
require(len(POLICY)==len(REVERSE)==11186 and len(OVERLAP)==34 and len(ABSENT)==12
        and len(STATIC)==233 and len(REF)==24,'inventory')


def reverse(k):
    r=POLICY[k]
    return REVERSE.get((r['gate'],r['high'],r['low']))


def available(d):
    return tuple(k for k in FIELDS if d!='MVTec' or k not in ABSENT)


def columns(d):
    return (*STATIC,*FIELDS,*(prefix+k for prefix in ('B_','R_','A_') for k in available(d)))


def parents(phase,d):
    return (p4.tag(phase,d),p8.tag(phase,d),b.p5.tag(phase,d))


def hosts(phase,d,prev):
    q,u=p4.get(phase,d,prev['P4'])
    h=p4.state(phase,d,prev['P4'])
    q2,v=p8.data(phase,d,prev['P8'])
    gate=p8.state(phase,d,prev['P8'])
    q3,w=c.scores(phase,d,prev['P5'])
    require(q==q2==q3 and np.array_equal(u[:,:219],v[:,:219]) and
            np.array_equal(w[:,:64],u[:,:64]) and np.array_equal(gate[:,0],h[:,0]),'source equality')
    for key,prior in OVERLAP.items():
        require(np.array_equal(u[:,g.ARMS.index(prior)],v[:,a.ARMS.index(key)]),'alias mismatch')
    fixed=np.column_stack((u[:,:219],w[:,64:],u[:,221:223]))
    paths=np.empty((len(q),len(FIELDS)),np.float64)
    paths[:,:len(g.PATHS)]=u[:,len(g.CONTROLS):]
    paths[:,len(g.PATHS):]=v[:,[a.ARMS.index(k) for k in FIELDS[len(g.PATHS):]]]
    for t in range(0,len(q),72):
        sl=slice(t,t+72)
        f=gate[sl][:,GATE].astype(bool)
        require(np.array_equal(paths[sl],np.where(f,fixed[sl][:,NAMES['high']],fixed[sl][:,NAMES['low']])),
                'not the frozen single readout')
    return q,fixed,paths,gate,h[:,1:3]


def library():
    _,_,x=en.read_join('full')
    groups={}
    items=b.identities('full')
    seen=set()
    for k,refs in b.groups().items():
        rows=[j for j,(s,t) in enumerate(items) if (s['source'],s['category'])==k]
        require([items[j][0] for j in rows]==list(refs) and not seen.intersection(rows),'normal order')
        seen.update(rows)
        z=x[rows]
        base=np.empty((len(z),len(STATIC)))
        base.fill(np.nan)
        for j,name in enumerate(b.ARMS):
            base[:,STATIC.index(name)]=z[:,j]
        formula=base[:,g.risk.COLUMNS].copy()
        h=formula.mean(0)+.5*formula.std(0)
        extremes=g.risk.COLUMNS[[h.argmin(),h.argmax()]]
        base[:,-2:]=base[:,extremes]
        require(np.array_equal(np.flatnonzero(np.isnan(base).any(0)),
            sorted([*(STATIC.index(a) for a in ALL if a not in b.ARMS),
                    *([STATIC.index('I_12')] if k==('MVTec','toothbrush') else [])])),'normal availability')
        groups[k]=base,extremes
    require(len(seen)==876 and len(groups)==28,'normal enrollment')
    return groups


def transform(y,u,active,shift):
    moved=np.where(active,shift,0.)
    centered=y-moved
    proxy=u+moved
    require(np.isfinite(shift).all() and np.allclose(y-centered-proxy+u,0,rtol=0,atol=1.e-13),
            'raw identity')
    return proxy,centered,moved


def data(phase,d,prev,bank):
    q,scores,raw,gate,aliases=hosts(phase,d,prev)
    paths=available(d)
    arms=columns(d)
    ok=np.flatnonzero(
        [d!='MVTec' or k not in ABSENT for k in FIELDS])
    lo=NAMES['low'][ok]
    hi=NAMES['high'][ok]
    require(tuple(FIELDS[i] for i in ok)==paths and set(arms)==set(columns(d)),'allocation')
    ans=np.empty((len(q),len(arms)),np.float64)
    n=len(STATIC)
    m=n+len(FIELDS)
    width=len(paths)
    ans[:,:n]=scores
    ans[:,n:m]=raw
    names=np.array([r['category'] for r in q])
    for cat in sorted(set(names)):
        rows=np.flatnonzero(names==cat)
        z,members=bank[d,cat]
        require((aliases[rows]==members).all(),'normal low/high mismatch '+cat)
        shift=z.mean(0)
        difference=shift[hi]-shift[lo]
        for start in range(0,len(rows),64):
            ix=rows[start:start+64]
            r=raw[np.ix_(ix,ok)]
            u=scores[np.ix_(ix,lo)]
            active=gate[np.ix_(ix,GATE[ok])].astype(bool)
            proxy,centered,moved=transform(r,u,active,difference)
            ans[ix,m:m+width]=proxy
            ans[ix,m+width:m+2*width]=centered
            ans[ix,m+2*width:]=scores[ix,[STATIC.index('AP192')]][:,None]+moved
    require(np.isfinite(ans).all() and len(set(arms))==len(arms),'complete responses')
    return q,ans


def match(d,cal):
    for tag in parents('cal',d):
        folder=run_dir(tag)
        rec=load(folder/'accepted.json')
        path=folder/'cuts.json'
        require(hashfile(path)==rec.get('cuts',rec.get('cuts_sha256')),'parent calibration')
        cuts=read_calibration(path)
        for cat,old in cuts.cuts.items():
            for name,level in old.items():
                arm=OVERLAP.get(name,name)
                if arm in g.SUPPORT:
                    continue
                require(cal.cuts[cat][arm]==level,'changed calibration '+str((tag,cat,arm)))


def stats(bank):
    names=tuple(dict.fromkeys([r[k] for r in POLICY.values() for k in ('low','high')]))
    for (d,cat),(z,idx) in bank.items():
        for a in names:
            loc=STATIC.index(a)
            values=z[:,loc]
            e=a if a not in ALIAS else STATIC[idx[ALIAS.index(a)]]
            row=dict(dataset=d,category=cat,arm=a,original=e,n=int(np.isfinite(values).sum()))
            if row['n']==0:
                require(a=='I_12' and (d,cat)==('MVTec','toothbrush'),'unexpected missing')
                yield dict(**row,mean=None,std=None,p95=None)
            else:
                require(np.isfinite(values).all(),'partial sample')
                yield dict(**row,mean=values.mean(),std=values.std(),p95=np.quantile(values,.95))
