"""Training-free, per-image choice of one original 192-row selector. No LM signal at routing."""
from itertools import permutations
import hashlib

import numpy as np

from common6 import ALL, require
from normal_support import MAP_ORDER
from response_plan import ARMS

GATE='16x6'
LEVEL=950
LO='ref_low'
HI='ref_high'
OUTSIDE=('KEEP_GRID','D3_high_count_96')
FORMULA=tuple(a for a in ARMS if a not in OUTSIDE)
COMPONENTS={
    'V':('base','base',0,'off','base'),
    'AN':('zero','base',4,'off','base'),
    'ST':('base','base',4,'off','base'),
    'DY':('base','base',4,'fixed1','base'),
    'AN16':('zero','mid',4,'off','base'),
    'AP192':('zero','ap',4,'off','base'),
    'SETS_VLM':('zero','sets',4,'off','base'),
    'ADORE_SINGLE':('zero','trim',4,'off','base'),
    'ADORE_RANK':('zero','trim_rank',4,'off','base'),
    'D1_neighbors_5':('res5','base',4,'off','base'),
    'D1_neighbors_10':('res10','base',4,'off','base'),
    'D2_slope_1p5':('weighted','base',4,'off','base'),
    'A2_block_8':('base','early',4,'off','base'),
    'A2_block_16':('base','mid',4,'off','base'),
    'A2_block_24':('base','late',4,'off','base'),
    'A3_mid_weight_0p75':('base','mix75',4,'off','base'),
    'B1':('base','base',4,'fixed0.1','base'),
    'B_progress_linear_max_0p2':('base','base',4,'linear0.2','base'),
    'B_progress_linear_max_1':('base','base',4,'linear1','base'),
    'B_local_count_scale_2':('base','base',4,'local2','base'),
}
require(tuple(COMPONENTS)==FORMULA and len(FORMULA)==20,'formula membership')


def changed(a,b):
    if a not in COMPONENTS or b not in COMPONENTS:
        return 'product_specific'
    return '+'.join(k for k,x,y in zip(('D','A','lambda','beta','C'),
                        COMPONENTS[a],COMPONENTS[b],strict=True) if x!=y) or 'constant'
PAIRS=(
    ('AP192','D1_neighbors_10'),('D1_neighbors_10','AP192'),
    ('AN16','AP192'),('AP192','AN16'),
    ('V','AP192'),('V','ADORE_SINGLE'),
    ('A2_block_8','D1_neighbors_10'),('A2_block_8','A3_mid_weight_0p75'),
    ('ST','AP192'),('ST','D1_neighbors_10'),
    ('SETS_VLM','AP192'),('SETS_VLM','D1_neighbors_10'),
    ('SETS_VLM','ADORE_SINGLE'),('AP192','ADORE_SINGLE'),
    (LO,HI),(HI,LO),(LO,'AP192'),('AP192',HI),
)
SIGNALS=tuple(f'{layer}x{k}' for layer in (0,8,16,24) for k in (1,6,24))+('joint6',)
# Diagnostics are evaluated with the identical calibration rule, outside the
# single-LM contest. The LM part is always a score from one actual entry.
ALTS=('8x6','16x1','16x24','24x6','joint6')
DIAG_PAIRS=(('SETS_VLM','ADORE_SINGLE'),('V','AP192'),('AP192','D1_neighbors_10'),
            ('A2_block_8','D1_neighbors_10'),(LO,HI),(LO,'AP192'),('AP192',HI))
ROUTES={}
DIAGNOSTICS={}


def add(lo,hi,signal=GATE,q=LEVEL):
    parts=(lo,hi,signal,q)
    name=f'SW_{lo}_to_{hi}' + ('' if (signal,q)==(GATE,LEVEL) else f'__{signal}_q{q}')
    if name in ROUTES:
        require(ROUTES[name]==parts,'alias')
    ROUTES[name]=parts
    return name


for low,high in permutations(FORMULA,2):
    add(low,high)
for low,high in PAIRS:
    add(low,high)
    for q in (750,875,1000):
        add(low,high,q=q)
    for gate in ALTS:
        add(low,high,signal=gate)
for low in (LO,HI):
    add(low,low)
for low,high in DIAG_PAIRS:
    add(low,high,signal='hash50',q=500)
    for kind in ('shift_only','shift_removed'):
        DIAGNOSTICS[f'DIAG_{kind}_{low}_to_{high}']=(low,high,kind)
for signal in SIGNALS:
    DIAGNOSTICS['DIRECT_'+signal]=(None,None,signal)
IDS=tuple(ROUTES)+tuple(DIAGNOSTICS)
ALL_IDS=ALL+IDS
require(len(set(ALL_IDS))==len(ALL_IDS),'repeated IDs')
PRIMARY=('SW_SETS_VLM_to_ADORE_SINGLE','SW_AP192_to_D1_neighbors_10',
         'SW_A2_block_8_to_D1_neighbors_10','SW_ref_low_to_ref_high','SW_ref_low_to_AP192')
require(set(PRIMARY)<=set(ROUTES),'missing prespecified policies')


def inventory():
    rows=[]
    for k,(lo,hi,sig,q) in ROUTES.items():
        fixed=lo in ARMS and hi in ARMS and q==LEVEL and sig==GATE
        role=('grid' if fixed else 'constant' if lo==hi else 'hash_control' if sig=='hash50'
              else 'by_product' if (q,sig)==(LEVEL,GATE) else 'gate_sweep')
        rows.append(dict(arm=k,role=role,focus=int(k in PRIMARY),lower=lo,higher=hi,signal=sig,
                         q_milli=q,scope='one_selector',changed=changed(lo,hi)))
    for k,(lo,hi,kind) in DIAGNOSTICS.items():
        rows.append(dict(arm=k,role=kind if lo else 'visual_only',focus=0,lower=lo,higher=hi,
                         signal=GATE if lo else kind,q_milli=LEVEL if lo else None,scope='diagnostic',changed=None))
    return rows


def risks(maps,reference):
    """Each entry is rankable across queries. Reference rows use other images only."""
    require(maps.shape[1:]==reference.shape[1:]==(4,576) and
            np.isfinite(reference).all() and np.isfinite(maps).all(),'reference tensor')
    n=len(reference)
    sorted_values=np.sort(np.concatenate([reference,maps]).astype(np.float64),axis=-1)
    summary={}
    for j,l in enumerate((0,8,16,24)):
        for k in (1,6,24):
            summary[f'{l}x{k}']=sorted_values[:,j,-k:].mean(axis=1)
    scales=[]
    for key in ('8x6','16x6','24x6'):
        values=summary[key]
        median=np.median(values[:n])
        mad=max(np.median(np.abs(values[:n]-median)),1.e-8)
        scales.append((values-median)/mad)
    summary['joint6']=np.median(np.stack(scales),axis=0)
    require(tuple(summary)==SIGNALS,'signal drift')
    count={sig:np.searchsorted(np.sort(z[:n]),z[n:],side='left') for sig,z in summary.items()}
    return {key:v[n:] for key,v in summary.items()},count


def dispatch(maps,reference,normal_means,image_hashes):
    """Inputs deliberately exclude the current image's LM scores and all annotations."""
    n=len(reference)
    means=np.asarray(normal_means,dtype=np.float64)
    require(means.shape==(len(ARMS),) and np.isfinite(means).all(),'normal shift profile')
    actual={a:ALL.index(a) for a in FORMULA}
    eligible=means[[ARMS.index(a) for a in FORMULA]]
    actual[LO]=actual[FORMULA[eligible.argmin()]]
    actual[HI]=actual[FORMULA[eligible.argmax()]]
    risk,counts=risks(maps,reference)
    hashed=np.asarray([hashlib.sha256(('42:'+h).encode()).digest()[0]<128 for h in image_hashes],
                      dtype=bool)
    flags={}
    choices=np.empty((len(maps),len(ROUTES)),dtype=np.int16)
    for j,(lo,hi,sig,q) in enumerate(ROUTES.values()):
        if (sig,q) not in flags:
            flags[sig,q]=hashed if sig=='hash50' else 1000*counts[sig]>=n*q
        choices[:,j]=np.where(flags[sig,q],actual[hi],actual[lo])
    require(np.isin(choices,[ALL.index(a) for a in FORMULA]).all(),'non-formula entry')
    return choices,risk,flags,actual


def materialize(scores,choices,means,risk,flags,actual):
    """Gather one observation per route; append separately identified diagnostic controls."""
    require(len(scores)==len(choices) and scores.shape[1]==len(ALL),'original predictions')
    routed=np.take_along_axis(scores,choices,axis=1)
    bias={ALL.index(a):value for a,value in zip(ARMS,means,strict=True)}
    controls=[]
    for lo,hi,kind in DIAGNOSTICS.values():
        if lo is None:
            controls.append(risk[kind])
            continue
        a,b=actual[lo],actual[hi]
        base=scores[:,a]
        switch=flags[GATE,LEVEL]
        offset=switch*(bias[b]-bias[a])
        observed=np.where(switch,scores[:,b],base)
        controls.append(base+offset if kind=='shift_only' else observed-offset)
    table=np.column_stack([scores,routed,*controls])
    require(table.shape==(len(scores),len(ALL_IDS)) and table.dtype==np.float64 and
            np.isfinite(table).all(),'policy outputs')
    return table
