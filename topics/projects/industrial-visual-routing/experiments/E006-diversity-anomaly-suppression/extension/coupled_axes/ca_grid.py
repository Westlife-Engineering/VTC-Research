"""Take every ordered pair in the D by scale by suppression subgrid from P23b's signed archive."""
from itertools import product,combinations
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'switch_effects'))
import se_cases as se
from se_cases import (p,pr,s,scan,w,DS,SIGNALS,REF,install,hashfile,load,run_dir,digest,
       require,csv_rows,checked_csv,V,M,K,g,KEYS,ev,R,AUTH,allocate)

STATES=('ZO','FO','LO','FR','LR')
SETTINGS=tuple(product(('base','res'),(2,4,8),STATES))
LOOKUP=dict(ZO=('off','base'),FO=('fixed','base'),LO=('linear','base'),
            FR=('fixed','rank'),LR=('linear','rank'))
BETA=tuple(LOOKUP)
ENDPOINTS=tuple(g.CELLS[(d,'base',l,*LOOKUP[b])] for d,l,b in SETTINGS)
N=len(ENDPOINTS)
ALL=tuple(product(ENDPOINTS,repeat=2))
INDEX={k:j for j,k in enumerate(ALL)}
ORDINARY={g.NAMES[a,b]:INDEX[a,b] for a,b in ALL if a!=b}
ANCHORS=(('mean4',1.2,'X_RO_2_FO'),('mean4',1.3185722755431564,'X_RO_2_FO'),
             ('MS0165',2.6691400856807252,'X_RO_2_ZO'))
TARGETS=('AP192','previous','expanded','all12','spare')
COLS=('V_micro','V_fp','V_auroc','M_micro','M_fp','M_auroc','K_ap')
OUT=HERE/'results'
ROOT=R/'extension/coupled_axes'
LOCK=ROOT/'seal.json'
TAG='coupled-grid'


def index_rows():
    for j,(a,b) in enumerate(ALL):
        k=g.NAMES.get((a,b),'')
        changes=g.PROBES[k]['changes'] if k else 'fixed'
        row=dict(index=j,arm=k,low=a,high=b,changes=changes)
        for who,z in zip(('low','high'),(a,b),strict=True):
            d,l,c=SETTINGS[ENDPOINTS.index(z)]
            row.update({who+'_D':d,who+'_lambda':l,who+'_state':c})
        yield row


def rectangles():
    """For each baseline-low cell, take every two-step high. Add matched high-scale surfaces."""
    specs=[]
    def append(family,low,a,b,c,d,x,y):
        if any(r['low']==low and [r[k]for k in ('base','left','right','both')]==[a,b,c,d] for r in specs):
            return
        require(len({a,b,c,d})==4 and set([low,a,b,c,d])<=set(ENDPOINTS),'rectangular corners')
        specs.append(dict(rect=f'CA{len(specs)+1:04d}',family=family,low=low,axis1=x,axis2=y,
                      base=a,left=b,right=c,both=d,i0=INDEX[low,a],i1=INDEX[low,b],i2=INDEX[low,c],i3=INDEX[low,d]))
    for a,b in ALL:
        moves=g.neighboring(a,b)
        if len(moves)==2:
            (x,c),(y,d)=moves
            append('two_change',a,a,c,d,b,x,y)
    def endpoint(d,l,k):
        return ENDPOINTS[SETTINGS.index((d,l,k))]
    for a,b in combinations(STATES,2):
        x='beta' if a[0]!=b[0]and a[1]==b[1]and 'ZO' not in (a,b) else (
           'C' if a[0]==b[0] else 'activation'if 'ZO' in (a,b) else 'beta+C')
        for l in (2,4,8):
            append('D_state','X_RO_2_ZO',endpoint('res',l,a),endpoint('base',l,a),
                   endpoint('res',l,b),endpoint('base',l,b),'D',x)
    for l0,l1 in combinations((2,4,8),2):
        for d in ('base','res'):
            for v in ('F','L'):
                append('scale_C','X_RO_2_FO',endpoint(d,l0,v+'O'),endpoint(d,l1,v+'O'),
                    endpoint(d,l0,v+'R'),endpoint(d,l1,v+'R'),'lambda','C')
    return specs


def pull(signal,version):
    root,rec,joint,axes,ix=pr.signed(signal,version)
    full=len(joint)
    require(full==16400,'shared states')
    parts=dict(joint=joint,**axes)
    filled=np.zeros(N*N,bool)
    details={}
    for d in DS:
        if d!=K:
            details[d+'_alarms']=np.empty((N*N,len(axes[d]),6),np.int16)
        details[d+'_rank']=np.empty((N*N,len(axes[d]),2))
        details[d+'_mask']=np.empty((N*N,len(axes[d]),5 if d!=K else 2),np.uint32)
    flag=np.empty((N*N,full,3),np.uint16)
    for a,b in scan.chunks():
        chosen=[(i,ORDINARY[k]) for i,k in enumerate(KEYS[a:b])if k in ORDINARY]
        if not chosen:
            continue
        u,v=np.asarray(chosen).T
        require(not filled[v].any(),'row collision')
        with pr.block(root,rec,a,b)as data:
            for d in DS:
                for k in ('rank','alarms') if d!=K else ('rank',):
                    field=d+'_'+k
                    details[field][v]=data[field][u]
                masks=p.expand_runs(data[d+'_first'],data[d+'_values'],(b-a,len(axes[d])))
                details[d+'_mask'][v]=masks[u]
            flag[v]=p.expand_runs(data['joint_first'],data['joint_values'],(b-a,full))[u]
        filled[v]=True
    require(filled.sum()==870 and not np.diag(filled.reshape(N,N)).any(),'P23b coverage')
    for i in range(N):
        diag=i*N+i
        others=np.flatnonzero(np.arange(N)!=i)
        first,last=i*N+others,others*N+i
        for name,data in [*details.items(),('panel',flag)]:
            ref=data[first[0],-1]
            eps=ev.EPS if name.endswith('_rank') else 0.
            require(np.allclose(data[first,-1],ref,atol=eps,rtol=0) and
                    np.allclose(data[last,0],ref,atol=eps,rtol=0),'static endpoints '+name)
            data[diag]=ref
    native={d:p.pack(details[d+'_mask'],d) for d in DS}
    for i in range(0,N*N,30):
        take={d:arr[:,i:i+30]for d,arr in native.items()}
        require(np.array_equal(p.joined(take,ix).transpose(1,2,0),flag[i:i+30]),'joint reconstruction')
    require(not (flag[::N+1,:,2]&p.RAW).any(),'unexpected diagonal pass')
    parts['joint_first'],parts['joint_values']=p.compressed_runs(flag)
    for name,v in details.items():
        if name.endswith('_mask'):
            parts[name+'_first'],parts[name+'_values']=p.compressed_runs(v)
        else:
            parts[name]=v
    return parts


def lines(parts):
    z=parts['joint']
    ix={d:np.searchsorted(parts[d],z)for d in DS}
    limits=pr.criteria(csv_rows(p.OUT/'controls.csv'))
    flag=p.expand_runs(parts['joint_first'],parts['joint_values'],(N*N,len(z)))
    spare=flag[:,:,-1]==p.ALL
    for d in (V,M):
        for j,rule in enumerate(p.ALERT):
            a=parts[d+'_alarms']
            ok=(a[:,:,2*j]>=limits[d][rule+'_micro']+2)&(a[:,:,2*j+1]<limits[d][rule+'_fp'])
            spare&=ok[:,ix[d]]
    return z,ix,flag,spare


def samples(parts,ix,k):
    out=[]
    for d in (V,M):
        v=parts[d+'_alarms'][k,ix[d],:2]
        out.extend([v[:,0],v[:,1],parts[d+'_rank'][k,ix[d],0]])
    out.append(parts[K+'_rank'][k,ix[K],0])
    return np.stack(out,axis=-1)


def tests():
    require(N==len(set(ENDPOINTS))==30 and len(ORDINARY)==870,'subgrid')
    h=list(index_rows())
    require(len(h)==900 and len({(x['low'],x['high'])for x in h})==900,'directions')
    require(g.NAMES['X_RO_2_FO','X_RO_8_FR']=='CT4152' and
            g.NAMES['X_RO_2_ZO','X_OO_8_FO']=='CT4017' and
            g.NAMES['X_RO_2_ZO','X_RO_8_LO']=='CT4062','anchors')
    r=rectangles()
    require(len(r)==len(set((u['low'],u['base'],u['left'],u['right'],u['both'])for u in r)),'duplicates')
    require(any((u['low'],u['base'],u['left'],u['right'],u['both'])==
      ('X_RO_2_ZO','X_RO_8_FO','X_OO_8_FO','X_RO_8_LO','X_OO_8_LO')for u in r),'D by suppression')
    require(any(u['both']=='X_RO_8_FR' and u['low']=='X_RO_2_FO' and u['left']=='X_RO_8_FO'and
             u['right']=='X_RO_2_FR'for u in r),'scale by C')
    return len(r)


if __name__=='__main__':
    print(tests(),flush=True)
