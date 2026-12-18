"""No-label choice of one actual E006 formula endpoint from evidence and normal references."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
from common6 import ALL, HERE, R, require
from evidence import above, features, normal_properties, utility, winner

DIR=Path(__file__).resolve().parent
RUN=R/'extension/context'
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent/'adaptive'))
from policy import FORMULA
from cache_maps import ORDERS

W=(2,3,5,8,10,20)
CENTERS=(1,6,24)
LEVELS=(24,26,28,29,30,31,32)
MAPS=('align','position','support','mid')
GATES=('16x6','joint6','align6','position6','support6','align1')
BRIDGES=('extremes','AP_D1','SETS_D1','AP_high')
CORE=('16x6','joint6','align6','support6')
SIGNALS=('8x6','16x6','24x6','joint6','mean6','early6','weak6',
         *(f'{k}{j}' for k in ('align','two','position','support') for j in CENTERS))
ANCHOR=FORMULA.index('AP192')
D1=FORMULA.index('D1_neighbors_10')
SETS=FORMULA.index('SETS_VLM')
COLS=np.array([ALL.index(a) for a in FORMULA],dtype=np.int16)
ORDER_COLUMNS=np.array([ORDERS.index(a) for a in FORMULA],dtype=np.int16)
PROBES={}


def add(key,group,*,where='',size=0,objective='',keep=0,gate='',q=0,mode=''):
    require(key not in PROBES,'duplicate policy')
    PROBES[key]=dict(arm=key,group=group,map=where,seeds=size,objective=objective,
                     pool=keep,trigger=gate,level32=q,profile=mode)


for source,k,criterion,m in product(MAPS,CENTERS,('core','ring','outside','shift'),W):
    add(f'G_{source}_{k}_{criterion}_{m}','location',where=source,size=k,objective=criterion,keep=m)
for m in W:
    add(f'G_grid_{m}','context',objective='grid',keep=m)
for gate,t,mode in product(GATES,LEVELS,BRIDGES):
    add(f'H_{gate}_{t}_{mode}','hard',gate=gate,q=t,mode=mode)
for gate,t,mode in product(GATES,LEVELS[:-1],('nearest','rank')):
    add(f'S_{gate}_{t}_{mode}','soft',gate=gate,q=t,mode=mode)
for gate,t,mode,m,criterion in product(CORE,(24,28,31),('step','smooth'),(3,5,10),('ring','shift')):
    add(f'B_{gate}_{t}_{mode}_{m}_{criterion}','band',where='align',size=6,objective=criterion,
        keep=m,gate=gate,q=t,mode=mode)
for gate,t,m,criterion in product(CORE,(24,28,31),(5,10),('ring','shift')):
    add(f'M_{gate}_{t}_{m}_{criterion}','matched',where='align',size=6,objective=criterion,
        keep=m,gate=gate,q=t,mode='AP_to_matched')

PRIMARY=('G_align_6_ring_5','H_support6_28_extremes','S_support6_28_nearest',
         'B_support6_28_smooth_5_ring','M_support6_28_5_ring')
NEGATIVES=(('G_align_6_ring_5','G_align_6_shift_5'),
           ('G_align_6_ring_5','G_align_6_core_5'),('G_align_6_ring_5','G_grid_5'),
           ('G_align_6_ring_5','G_align_6_ring_20'),
           ('M_support6_28_5_ring','M_support6_28_5_shift'),
           ('B_support6_28_smooth_5_ring','B_support6_28_smooth_5_shift'),
           ('B_support6_28_smooth_5_ring','S_support6_28_nearest'),
           ('S_support6_28_nearest','H_support6_28_extremes'),
           ('H_support6_28_extremes','H_align6_28_extremes'),
           ('H_align6_28_extremes','H_joint6_28_extremes'))
ACTIVE=tuple(PROBES)
DET=tuple('VIS_'+a for a in SIGNALS)
POLICIES=ACTIVE+DET
ONLY=tuple('ONLY_'+a for a in ACTIVE)
REMOVED=tuple('REM_'+a for a in ACTIVE)
ADDED=POLICIES+ONLY+REMOVED
ARM_IDS=ALL+ADDED
require(len(ACTIVE)==726 and len(DET)==19 and len(ARM_IDS)==len(set(ARM_IDS)),'study dimensions')
require(set(PRIMARY)<=set(PROBES) and all(v in PROBES for pair in NEGATIVES for v in pair),'priority')


def ramp(p,level):
    t=level/32.
    require(t<1 and t>0,'slope')
    return np.clip(.5+(p-t)/(2*(1.-t)),0.,1.)


def payoffs(orders,fields):
    """Only proposals are used here. There is no LM call and no reranking of responses."""
    interest={}
    grid=None
    for key,k in product(MAPS,CENTERS):
        geo=utility(orders,fields[key],k=k)
        if grid is None:
            grid=geo['grid']
        for m in ('core','ring','outside'):
            interest[key,k,m]=geo[m]
        interest[key,k,'shift']=utility(orders,fields[key],k=k,shift=True)['ring']
    interest['',0,'grid']=grid
    return interest


def group_orders(orders):
    require(orders.ndim==3 and orders.shape[1:]==(len(FORMULA),192)
            and orders.dtype.kind in 'iu' and orders.min()>=0 and orders.max()<576
            and np.all(np.diff(np.sort(orders,axis=-1),axis=-1)>0),'proposal order')


def indexed_winner(q,which):
    """First candidate within a query-specific priority list wins exact ties."""
    z=np.take_along_axis(q,which,axis=1)
    return which[np.arange(len(which)),z.argmax(1)]


def choose(signals,bank_size,scores,normal):
    require(normal.ndim==2 and normal.shape[1]==len(FORMULA) and np.isfinite(normal).all(),
            'reference scores')
    avg,distance=normal_properties(normal,ANCHOR)
    # Closeness is distributional on equal-sized normal measurements.
    # W1 ties retain the fixed formula inventory order.
    near=np.argsort(distance,kind='stable')
    low,high=int(avg.argmin()),int(avg.argmax())
    rank=np.argsort(avg,kind='stable')
    values={k:above(signals[k],bank_size)/bank_size for k in GATES}
    n=len(values[GATES[0]])
    choice=np.empty((n,len(ACTIVE)),dtype=np.int16)
    switches=dict(extremes=(low,high),AP_D1=(ANCHOR,D1),SETS_D1=(SETS,D1),AP_high=(ANCHOR,high))
    lists={}
    cache={}
    for j,config in enumerate(PROBES.values()):
        g=config['group']
        t,signal,mode=config['level32'],config['trigger'],config['profile']
        k=config['pool']
        if signal:
            v=values[signal]
            activated=v>=t/32.
        if g in ('location','context','matched','band'):
            criterion=(config['map'],config['seeds'],config['objective'])
            utility_matrix=scores[criterion]
        if g=='hard':
            left,right=switches[mode]
            selected=np.where(activated,right,left)
        elif g in ('location','context','matched'):
            if (criterion,k) not in cache:
                cache[criterion,k]=winner(utility_matrix,near[:k])
            candidate=cache[criterion,k]
            selected=np.where(activated,candidate,ANCHOR) if g=='matched' else candidate
        elif mode=='rank':
            selected=rank[np.floor(ramp(v,t)*(len(rank)-1)+.5).astype(int)]
        else:
            key=signal,t,mode=='step'
            if key not in lists:
                f=activated.astype(float) if mode=='step' else ramp(v,t)
                target=avg[low]+(avg[high]-avg[low])*f
                lists[key]=np.argsort(abs(avg[None,:]-target[:,None]),axis=1,kind='stable')
            sequence=lists[key]
            selected=sequence[:,0] if mode=='nearest' else indexed_winner(utility_matrix,sequence[:,:k])
        choice[:,j]=selected
    require(choice.min()>=0 and choice.max()<len(FORMULA),'unknown selector')
    return choice


def route(query,refs,orders,normal):
    """Inputs explicitly exclude query scores, masks, class labels, filenames and calibration cuts."""
    require(len(query)==len(orders) and len(refs)==len(normal),'reference and query axes')
    group_orders(orders)
    signals,fields=features(query,refs)
    require(tuple(signals)==SIGNALS,'wrong gate fields')
    payoff=payoffs(orders,fields)
    n=len(refs)
    chosen=choose(signals,n,payoff,normal)
    values=np.column_stack([signals[k][n:] for k in SIGNALS])
    return COLS[chosen],values


def control_scores(selection,normal):
    """AP192 plus the chosen endpoint's expected normal difference. Diagnostic only."""
    lookup=np.full(len(ALL),np.nan)
    means=normal.mean(axis=0)
    lookup[COLS]=means-means[ANCHOR]
    offsets=lookup[selection]
    require(np.isfinite(offsets).all(),'non-reference selector')
    return offsets


def materialize(old,choices,signals,offset):
    require(old.shape==(len(choices),len(ALL)) and choices.shape==offset.shape
            and choices.shape[1]==len(ACTIVE) and np.isin(choices,COLS).all()
            and signals.shape==(len(old),len(SIGNALS)),'replay shape')
    observed=np.take_along_axis(old,choices,axis=1)
    diag=old[:,[ALL.index('AP192')]]+offset
    result=np.column_stack((old,observed,signals,diag,observed-offset))
    require(result.shape==(len(old),len(ARM_IDS)) and result.dtype==np.float64 and
            np.isfinite(result).all(),'matrix')
    return result


def inventory():
    return dict(formula=list(FORMULA),paths=list(PROBES.values()),priority=list(PRIMARY),
                contrasts=[list(a) for a in NEGATIVES],all=list(ARM_IDS))
