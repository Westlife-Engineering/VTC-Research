"""P22. Exact point screens at the defined threshold and all neighbouring thresholds."""
from collections import defaultdict
from fractions import Fraction
import argparse
import numpy as np
import study as job
from roster import DS,REF,OTHER,TWELVE,OUT,R,run_dir,sha256,install,digest,load,hashfile,require,checked_csv
from study import lib,EPS,TOL
COLUMNS=('micro_tp','fp','tp','auroc','ap')
META={'AP192':('AP192',),'previous':TWELVE,'expanded':REF}
VM=('VisA','MVTec')


def write(base,name,rows,verify):
    info=checked_csv(base/(name+'.csv'),rows,verify)
    require(info['bytes']<5_000_000,'file size '+name)
    return info


def chunks(base,name,rows,verify,n=12000):
    return [write(base,name+f'_{i//n:02}',rows[i:i+n],verify) for i in range(0,len(rows),n)]


def exact(y,x):
    """Tie-block AP, using integer counts and rational arithmetic for exact ties."""
    p=np.sort(x[y])
    n=np.sort(x[~y])
    above=len(p)-np.searchsorted(p,p,side='left')
    other=len(n)-np.searchsorted(n,p,side='left')
    return sum((Fraction(int(u),int(u+v)) for u,v in zip(above,other,strict=True)),Fraction())/len(p)


def audit_k(lab,keys,ap,reference,signatures):
    q,x,_=lib.assemble('KSDD2','test',lab)
    y=np.array([bool(r['gold']) for r in q])
    require(np.array_equal(np.asarray(job.signature(x),dtype='S64'),signatures),'KSDD2 replay')
    within=abs(ap[:,None]-ap[reference])<1.e-12
    cache={}
    for i in np.flatnonzero(within.any(1)):
        s=signatures[i]
        if s not in cache:
            cache[s]=exact(y,x[:,i])
        require(abs(float(cache[s])-ap[i])<1.e-12,'rational AP')
    raw=ap[:,None]>ap[reference]
    ok=raw.copy()
    rows=[]
    for i,j in zip(*np.nonzero(within)):
        k=reference[j]
        u,v=cache[signatures[i]],cache[signatures[k]]
        ok[i,j]=u>v
        if raw[i,j]!=ok[i,j] or (ap[i]!=ap[k] and u==v):
            rows.append(dict(arm=keys[i],control=keys[k],fp64=ap[i]-ap[k],
                            exact_delta=str(u-v),strict=int(ok[i,j]),floating=int(raw[i,j])))
    print('KSDD2 near ties',int(within.sum()),len(cache),'different',len(rows),int((raw!=ok).sum()),flush=True)
    return ok,rows,[dict(control=keys[j],within=int(within[:,t].sum()),
                        different=int((raw[:,t]!=ok[:,t]).sum())) for t,j in enumerate(reference)]


def point(d,lab,keys,stamp):
    folder=run_dir(job.raw_name(d))
    rec=load(folder/'accepted.json')
    require(rec['stamp']==stamp and rec['arms']==digest(list(keys)) and rec['config']==hashfile(folder/'config.json')
            and rec['calibration']==hashfile(folder/'calibration.json'),'registration mismatch')
    arr={}
    for k,h in rec['files'].items():
        path=folder/(k+'.npy')
        require(hashfile(path)==h,'aux input changed')
        arr[k]=np.load(path,allow_pickle=False)
    orig=job.origin(d,lab)
    z={k:np.array([orig[a][k] for a in keys]) for k in COLUMNS}
    cnt=arr['alarms'].sum(0)
    require(np.array_equal(cnt[1],np.stack([z[k] for k in COLUMNS[:3]])),'raw alarm counts')
    return z,cnt,arr['signature']


def inventory(lab,keys,sign):
    names=[lib.rowname(g,a) for g,arms in lab.items() for a in arms]
    idx={}
    items=[]
    select=np.empty(len(keys),int)
    for j,(name,key) in enumerate(zip(names,keys,strict=True)):
        signature=sha256(b''.join(sign[d][:,j].tobytes() for d in DS)).hexdigest()
        pos=idx.setdefault(signature,j)
        select[j]=pos
        items.append(dict(index=j,arm=key,family=name,first=pos,distinct=int(pos==j),scores=signature))
    eligible=np.array([a not in lib.BENCH for a in keys])
    require(eligible.sum()==37395 and eligible[select[eligible]].all(),'unintended comparator')
    return np.asarray(names),eligible,select,items


def strict_vm(orig,cnt,ref):
    u=orig['auroc']
    return (cnt[1,0,:,None]>cnt[1,0,ref])&(cnt[1,1,:,None]<=cnt[1,1,ref])&(u[:,None]>=u[ref]-TOL)


def epsmask(orig,cnt,ref):
    higher=orig['auroc']>=orig['auroc'][ref].max()-TOL
    cases=np.asarray([((left[0]>right[0,ref].max())&(left[1]<=right[1,ref].min())&higher)
                      for left in cnt for right in cnt])
    return cases


def counts(eligible,keep,family,select,controls,ok,robust):
    labels=['all']+list(dict.fromkeys(family[eligible].tolist()))
    rows=[]
    for f in labels:
        hit=eligible if f=='all' else eligible&(family==f)
        ix=np.flatnonzero(hit)
        union=ok['VisA']&ok['MVTec']&ok['KSDD2']
        both=ok['VisA']&ok['MVTec']
        passed=hit&union
        rows.append(dict(family=f,control=controls,labels=len(ix),distinct=len(set(select[ix])),
               **{d:int(ok[d][hit].sum()) for d in DS},both=int((hit&both).sum()),joint=int(passed.sum()),
               distinct_joint=len(set(select[passed])),same_eps=int((passed&robust['sync']).sum()),
               all_eps=int((passed&robust['all']).sum()),different_from_control=int((passed&keep).sum())))
    return rows


def screen(verify=False):
    stamp=job.check()
    lab=lib.labels()
    keys=lib.ids(lab)
    ref=np.array([keys.index(a) for a in REF])
    z,cnt,sig={},{},{}
    for d in DS:
        z[d],cnt[d],sig[d]=point(d,lab,keys,stamp)
    family,elig,sel,items=inventory(lab,keys,sig)
    chunks(OUT,'inventory',items,verify,n=18000)
    win={d:strict_vm(z[d],cnt[d],ref) for d in VM}
    win['KSDD2'],critical,tiny=audit_k(lab,keys,z['KSDD2']['ap'],ref,sig['KSDD2'][1])
    if critical:
        chunks(OUT,'critical',critical,verify)
    write(OUT,'ties',tiny,verify)
    joint=np.logical_and.reduce(list(win.values()))
    eq=np.array([a==j for a,j in enumerate(sel)])
    for d in DS:
        require(np.array_equal(win[d],win[d][sel]),'same-answer disagreement')
        for k in COLUMNS:
            require(np.max(abs(z[d][k]-z[d][k][sel]))<1.e-12,'alias point differences')
    margins={d:defaultdict(dict) for d in VM}
    summaries=[]
    controls=[]
    fronts=[]
    passes={}
    robustness={}
    for g,target in list(META.items())+[(a,(a,)) for a in REF if a!='AP192']:
        loc=[REF.index(a) for a in target]
        r=ref[loc]
        flags={d:win[d][:,loc].all(1) for d in DS}
        cases={d:epsmask(z[d],cnt[d],r) for d in VM}
        require(all(np.array_equal(cases[d][4],flags[d]) for d in VM),'envelope inequality')
        common=cases['VisA']&cases['MVTec']
        robust={'sync':common[[0,4,8]].all(0),'all':common.all(0)}
        keep=~np.isin(sel,sel[r])
        summaries.extend(counts(elig,keep,family,sel,g,flags,robust))
        passes[g]=flags['VisA']&flags['MVTec']&flags['KSDD2']
        robustness[g]=robust
        if g not in META:
            continue
        allowed=flags['KSDD2']&elig
        cost=[]
        for d in VM:
            q=z[d]
            a,b,u=(q[k] for k in ('micro_tp','fp','auroc'))
            bands=dict(micro=int(a[r].max()),fp=int(b[r].min()),auroc=u[r].max())
            controls.append(dict(group=g,dataset=d,**bands,ap=q['ap'][r].max()))
            margins[d][g]=dict(micro=a-bands['micro'],fp=bands['fp']-b,auroc=u-bands['auroc'],
                cases=cases[d].sum(0),sync=cases[d][[0,4,8]].sum(0))
            allowed&=(a>bands['micro'])&(u>=bands['auroc']-TOL)
            cost.append(np.maximum(0,b-bands['fp']).astype(int))
        controls.append(dict(group=g,dataset='KSDD2',ap=z['KSDD2']['ap'][r].max()))
        pts=sorted(set(zip(cost[0][allowed],cost[1][allowed])))
        best=np.inf
        for left,right in pts:
            if right>=best:
                continue
            best=right
            use=allowed&(cost[0]==left)&(cost[1]==right)
            for i in np.flatnonzero(use):
                fronts.append(dict(group=g,extra_VisA=left,extra_MVTec=right,index=i,arm=keys[i],
                    first=sel[i],V_m=int(z['VisA']['micro_tp'][i]),V_f=int(z['VisA']['fp'][i]),
                    M_m=int(z['MVTec']['micro_tp'][i]),M_f=int(z['MVTec']['fp'][i]),K_AP=z['KSDD2']['ap'][i]))
    write(OUT,'envelope',controls,verify)
    write(OUT,'screens',summaries,verify)
    chunks(OUT,'frontier',fronts,verify,n=16500)
    rows=[]
    detail={d:[] for d in DS}
    for i,a in enumerate(keys):
        row=dict(index=i,family=family[i],arm=a,first=sel[i],
                 wins=int(joint[i].sum()),wins12=int(joint[i,:12].sum()),wins_new=int(joint[i,12:].sum()),
                 mask=''.join('1' if b else '0' for b in joint[i]))
        for g in META:
            row[g]=int(passes[g][i])
            row[g+'_sync']=int(passes[g][i] and robustness[g]['sync'][i])
            row[g+'_all']=int(passes[g][i] and robustness[g]['all'][i])
        rows.append(row)
        for d in DS:
            q=z[d]
            r=dict(index=i,arm=a,**{k:(int(q[k][i]) if k in COLUMNS[:3] else q[k][i]) for k in COLUMNS},
                   mask=''.join('1' if b else '0' for b in win[d][i]))
            if d in VM:
                r.update(micro_lower=int(cnt[d][0,0,i]),fp_lower=int(cnt[d][0,1,i]),
                         micro_upper=int(cnt[d][2,0,i]),fp_upper=int(cnt[d][2,1,i]))
                for g in META:
                    r.update({g+'_'+k:v[i] for k,v in margins[d][g].items()})
            detail[d].append(r)
    chunks(OUT,'comparison',rows,verify,n=16000)
    for d,rows in detail.items():
        chunks(OUT/d,'quality',rows,verify,n=12000)
    by_control=[]
    for i in ref:
        for d in DS:
            by_control.append(dict(dataset=d,arm=keys[i],**{k:z[d][k][i] for k in COLUMNS}))
    write(OUT,'controls',by_control,verify)
    for r in summaries:
        if r['family']=='all' and r['control'] in META:
            print(r,flush=True)
    print('maximum control count',joint[elig].sum(1).max(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    screen(args.verify)
