"""P14. Conditional permutation controls. Decisions and labels are kept separate."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np
from common6 import ALL, DS, R, cohort, digest, hashfile, keyset, load, require, run_dir

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
ROOT=R/'extension/reassignment'
sys.path.insert(0,str(DIR.parent/'transmission'))
import replay_channel as parent
import thresholds as metric
from channel import m,HOST,ANCHOR,FORMULA
from profiles import normal_response
from response_plan import TAG
from policy_run import fixed
from normal_support import stable_array

REPEATS=511
SUBSET=8
MODES=('product','gate','rank','profile','joint','own')
KINDS=('actual','removed','only','restore')
RECORDS=(
    ('adaptive','SW_AP192_to_D1_neighbors_10__8x6_q950','8x6'),
    ('context','G_align_6_ring_5','support6'),
    ('context','H_support6_28_extremes','support6'),
    ('context','S_support6_28_nearest','support6'),
    ('context','B_support6_28_smooth_5_ring','support6'),
    ('context','M_support6_28_5_ring','support6'),
    ('channel','TR0000','MS1339'),
    ('localref','LR0124','MS1339'),
    ('localref','LR0259','MS1341'),
    ('model','RM1025','MS0025'),
    ('elastic','EL0580','MS0580'),
    ('elastic','EL0965','MS0965'),
    ('elastic','EL2170','MS0025'),
    ('match','MT0322','MS0047'),
    ('match','MT0325','MS0047'),
    ('moment','MP1711','MS0047'),
    ('moment','MP1716','MS0047'),
    ('moment','MP2301','MS0047'),
    ('moment','MP2306','MS0047'),
    ('moment','MP2371','MS1339'),
    ('channel','TR0717','MS0924'),
    ('channel','TR0906','MS0924'),
    ('channel','TR0447','MS0025'),
    ('channel','TR1596','MS0630'),
    ('channel','TR0284','MS0025'),
    ('channel','TR0317','MS0025'),
)
SOURCES=tuple(dict.fromkeys(r[0] for r in RECORDS))
N=len(RECORDS)
LABELS=tuple(r[1] for r in RECORDS)
PATHS=tuple(f'Q{i:02}' for i in range(1,N+1))
SUB=tuple(product(range(N),range(len(MODES))))
OFFSET=tuple(product(range(len(KINDS)),range(1,SUBSET+1)))
INVERSE=np.full(len(ALL),-1,dtype=np.int32)
INVERSE[HOST]=np.arange(len(HOST))
CONTEXT=('8x6','16x6','24x6','joint6','mean6','early6','weak6',
         *(f'{k}{j}' for k in ('align','two','position','support') for j in (1,6,24)))
VARIANTS=tuple(product(range(N),range(3)))
CONTROL=tuple(f'{PATHS[i]}_{KINDS[j]}' for i,j in VARIANTS)
ARMS=(*ALL,*CONTROL,*(f'{PATHS[i]}_{MODES[j]}_{KINDS[k]}_{b}' for i,j in SUB for k,b in OFFSET))
require(len(ARMS)==5134 and len(set(ARMS))==len(ARMS) and len(set(LABELS))==N,'arm schema')


def source(key,phase,ds):
    return '-'.join((key,'dev')) if phase=='dev' else '-'.join((key,phase,ds))


def tag(phase,ds):
    return source('reassign',phase,ds)


def dependencies(phase,ds):
    return tuple(source(k,phase,ds) for k in SOURCES)+(TAG,parent.prior.maps.tag(phase,ds))


def read(phase,ds,q):
    """All assignments are sealed by the original studies. Do not read any LM score here."""
    choice=np.full((len(q),N),-1,dtype=np.int16)
    shape=parent.prior.maps.fields(phase,ds,parent.prior.maps.check())
    common=shape[:,m.PATHS.index('MS1339')]
    for t in SOURCES:
        folder=run_dir(source(t,phase,ds))
        rec=load(folder/'accepted.json')
        meta=load(folder/'routing.json')
        loc=folder/'choices.npy'
        columns=meta['indices' if t=='adaptive' else 'keys' if t=='context' else 'columns']
        paths=meta['arm_order' if t=='adaptive' else 'paths']
        expected=(meta['choice_sha256'] if t=='adaptive' else meta['choices'] if t=='context'
                  else meta['arrays']['choices'])
        require(meta['stamp']==rec['stamp'] and rec['run']==folder.name==meta['run']
                and rec['order']==meta['order']==keyset(q) and tuple(columns)==ALL
                and rec['routing']==hashfile(folder/'routing.json') and expected==hashfile(loc)
                and rec['sealed']>=meta['sealed'] and rec['phase']==phase and rec['dataset']==ds,
                'invalid input '+str(loc))
        a=np.load(loc,mmap_mode='r',allow_pickle=False)
        for j,(label,key,signal) in enumerate(RECORDS):
            if label==t:
                choice[:,j]=a[:,paths.index(key)]
        if t=='context':
            loc=folder/'signal.npy'
            require(meta['signals']==hashfile(loc) and tuple(meta['detectors'])==CONTEXT,
                    'context signal path')
            context=np.load(loc,mmap_mode='r',allow_pickle=False)
    baseline=np.column_stack([shape[:,m.PATHS.index(s)] if s.startswith('MS')
                              else context[:,CONTEXT.index(s)] for _,_,s in RECORDS])
    require(np.isin(choice,HOST).all() and np.isfinite(baseline).all() and np.isfinite(common).all(),
            'unexpected endpoint')
    return INVERSE[choice],common,baseline


def old_scores(phase,ds,q,choice):
    archive=None
    witnesses=[]
    for t in SOURCES:
        folder=run_dir(source(t,phase,ds))
        rec=load(folder/'accepted.json')
        path=folder/'scores.npy'
        require(rec.get('scores',rec.get('scores_sha256'))==hashfile(path)
                and tuple(rec['arms'][:len(ALL)])==ALL and keyset(q)==rec['order'],'answers '+t)
        x=np.load(path,mmap_mode='r',allow_pickle=False)
        if archive is None:
            archive=x[:,:len(ALL)].copy()
        else:
            require(np.array_equal(x[:,:len(ALL)],archive),'archive mismatch')
        for j,(label,key,signal) in enumerate(RECORDS):
            if t==label:
                require(np.array_equal(x[:,rec['arms'].index(key)],archive[np.arange(len(q)),HOST[choice[:,j]]]),
                        'answer does not match route '+key)
                witnesses.append(j)
    require(sorted(witnesses)==list(range(N)) and np.isfinite(archive).all(),'incomplete witnesses')
    return archive


def rank(x,bins):
    """Left ranks keep ties intact, including the all-tied case."""
    return np.searchsorted(np.sort(x),x,side='left')*bins//len(x)


def blocks(mode,z,own,choice,mean):
    gate=(z>=2.).astype(int)
    group=rank(z,16)
    profile=rank(mean,4)[choice]
    return {'product':np.zeros(len(z),int),'gate':gate,'rank':group,'profile':profile,
            'joint':(gate*16+group)*4+profile,'own':rank(own,16)}[mode]


def shuffle(choice,codes,eligible,seed,repeats=REPEATS):
    """Preserve every block histogram, including fixed repeated-image groups."""
    n=len(choice)
    rng=np.random.default_rng(seed)
    require(choice.shape==codes.shape==eligible.shape==(n,) and np.isin(choice,np.arange(len(HOST))).all(),
            'wrong permutation layout')
    out=np.broadcast_to(choice,(repeats+1,n)).astype(np.uint8)
    for k in np.unique(codes[eligible]):
        pos=np.flatnonzero((codes==k)&eligible)
        if len(pos)<2:
            continue
        values=out[1:,pos]
        dest=rng.permuted(values,axis=1)
        require(np.array_equal(np.sort(values,axis=1),np.sort(dest,axis=1)),'frequency drift')
        out[1:,pos]=dest
    require(np.all(out[:,~eligible]==choice[~eligible]) and np.array_equal(out[0],choice),'fixed groups')
    return out


def region(q,cat):
    groups=Counter(r['group_id'] for r in q)
    ix=np.flatnonzero([t['category']==cat for t in q])
    eligible=np.array([groups[q[i]['group_id']]==1 for i in ix])
    return ix,eligible


def layouts(phase,ds,cat,q,choice,z,own):
    ix,eligible=region(q,cat)
    mean=normal_response(ds,cat).mean(0)
    for i,j in SUB:
        x=choice[ix,i]
        codes=blocks(MODES[j],z[ix],own[ix,i],x,mean)
        # Same assignment mask and stratum partition use the same image permutation.
        seed=int(digest([42,'P14',phase,ds,cat,MODES[j],codes.tolist()])[:16],16)
        yield ix,i,j,mean,shuffle(x,codes,eligible,seed),codes,eligible,seed


def responses(x,assign,mean):
    s=x[np.arange(len(x))[None,:],HOST[assign]]
    delta=mean[assign]-mean[ANCHOR]
    return (s,s-delta,x[:,HOST[ANCHOR]][None,:]+delta,s+(delta[:1]-delta))


def result_names():
    return [dict(arm=key,source=t,selection=a,risk=s) for key,(t,a,s) in zip(PATHS,RECORDS,strict=True)]
