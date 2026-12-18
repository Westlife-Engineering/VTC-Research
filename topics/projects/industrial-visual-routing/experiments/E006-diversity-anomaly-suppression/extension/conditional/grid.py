"""All ordered pairs of the five-factor grid, plus endpoint and perimeter controls."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np

from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
RUN=R/'extension/conditional'
OUT=DIR/'results'
for directory in (DIR.parent,DIR.parent/'severity'):
    sys.path.insert(0,str(directory))
from design import ADDED, CELLS, COMBINED
import risk

FACTORS=('D','A','lambda','beta','C')
GRID=tuple(CELLS.values())
COORD={v:k for k,v in CELLS.items()}
HOST=ALL[1:59]+ADDED
HOST_SET=set(HOST)
LOW='NORMAL_LOW'
HIGH='NORMAL_HIGH'
AP='AP192'
SUPPORT=('Q29_align1_avg','Z4_post_three_1_0_above')
P2,P3=SUPPORT
PROBES={}
NAMES={}
TARGETS=(AP,'AnomalyDINO672',P3)
BOUNDARIES=(*HOST,LOW,HIGH)


def relabel(key):
    return {k:(None if i==4 and key[3]=='off' else v) for i,(k,v) in
            enumerate(zip(FACTORS,key,strict=True))}


def neighboring(a,b):
    """List independent high-side interventions starting from the low setting.

    An off state has no identifiable C. On/off therefore constitutes one joint
    intervention. In active comparisons beta and C are independent coordinates.
    """
    x,y=COORD[a],COORD[b]
    activation=(x[3]=='off')!=(y[3]=='off')
    moves=[]
    for j,f in enumerate(FACTORS):
        if x[j]==y[j] or (j>=3 and activation):
            continue
        dest=list(x)
        dest[j]=y[j]
        moves.append((f,CELLS[tuple(dest)]))
    if activation:
        moves.append(('activation',CELLS[x[:3]+y[3:]]))
    return moves


def add(a,b,group):
    require(a!=b and a in BOUNDARIES and b in BOUNDARIES and (a,b) not in NAMES,'ordered pair')
    key=f'CT{len(NAMES)+1:04d}'
    NAMES[a,b]=key
    moves=neighboring(a,b) if group=='grid' else []
    PROBES[key]=dict(arm=key,group=group,low=a,high=b,
          changes='+'.join(f for f,_ in moves),n_changed=len(moves) if moves else None,
          active_pair=int(a in COORD and b in COORD and COORD[a][3]!='off' and COORD[b][3]!='off'))


for x,y in permutations(GRID,2):
    add(x,y,'grid')
for a in HOST:
    if a!=AP:
        add(AP,a,'AP_to_host')
        add(a,AP,'host_to_AP')
    add(LOW,a,'low_to_host')
    add(a,HIGH,'host_to_high')
for x,y in permutations((AP,LOW,HIGH),2):
    if (x,y) not in NAMES:
        add(x,y,'anchor')
PATHS=tuple(PROBES)
CROSS=tuple(k for k,v in PROBES.items() if v['group']=='grid')
MARGIN=tuple(k for k,v in PROBES.items() if v['group']!='grid')
CONTROLS=COMBINED+SUPPORT+(LOW,HIGH)
ARMS=CONTROLS+PATHS
ALIAS=(*COMBINED,LOW,HIGH)
LEFT=np.array([ALIAS.index(p['low']) for p in PROBES.values()])
RIGHT=np.array([ALIAS.index(p['high']) for p in PROBES.values()])
TABLE=np.array([[ARMS.index(a if a==b else NAMES[a,b]) for b in GRID] for a in GRID])
require(len(HOST)==213 and len(GRID)==90 and len(CROSS)==8010 and len(MARGIN)==854
        and len(ARMS)==len(set(ARMS))==9087,'conditional grid size')
require(Counter(p['changes'] for p in PROBES.values() if p['n_changed']==1)==
        dict(D=90,A=180,**{'lambda':180},beta=72,C=72,activation=144),'conditional edge counts')


def inventory():
    return dict(paths=list(PROBES.values()),coordinates={a:relabel(COORD[a]) for a in GRID},
          all=list(ARMS),gate='post_three_1_0',z=2.,profile_scale=.5,
          targets=list(TARGETS),conditional_anchors=list(SUPPORT))


def gate(query,normal,measurements):
    """Do not inspect images, names, calibration scores or labels outside the current input."""
    require(measurements.shape==(len(normal),20) and np.isfinite(measurements).all(),'reference')
    signal=risk.signals(query,normal)
    peak=signal['post_three_1_0']
    z=risk.normalized(peak,len(normal))[len(normal):]/1.4826
    stats=measurements.mean(0)+.5*measurements.std(0)
    lo,hi=risk.COLUMNS[stats.argmin()],risk.COLUMNS[stats.argmax()]
    h,_=risk.choose(signal,measurements)
    repeat=h[:,[risk.PATHS.index(a) for a in SUPPORT]]
    return np.column_stack((z>=2.,np.full(len(z),lo),np.full(len(z),hi),repeat)).astype('<i2'),z


def decisions(state):
    """Map each query and each ordered pair into an absolute column of COMBINED."""
    require(state.ndim==2 and state.shape[1]==5 and state.dtype.kind in 'iu'
            and np.isin(state[:,0],[0,1]).all() and np.isin(state[:,1:],risk.COLUMNS).all(),
            'gate state')
    lookup=np.column_stack((np.broadcast_to(np.arange(len(COMBINED),dtype=np.int16),
                                  (len(state),len(COMBINED))),state[:,1:3]))
    selected=np.where(state[:,0,None]>0,RIGHT,LEFT)
    return np.take_along_axis(lookup,selected,axis=1)


def gather(old,state):
    require(old.shape==(len(state),len(COMBINED)) and old.dtype==np.float64 and np.isfinite(old).all(),
            'unmatched predictions')
    output=np.empty((len(old),len(ARMS)),dtype=np.float64)
    output[:,:len(COMBINED)]=old
    for begin in range(0,len(old),128):
        ix=slice(begin,begin+128)
        selected=decisions(state[ix])
        require(np.isin(selected,[COMBINED.index(a) for a in HOST]).all(),'non-host')
        output[ix,len(COMBINED):len(COMBINED)+2]=np.take_along_axis(old[ix],state[ix,3:],axis=1)
        output[ix,len(COMBINED)+2:len(CONTROLS)]=np.take_along_axis(old[ix],state[ix,1:3],axis=1)
        output[ix,len(CONTROLS):]=np.take_along_axis(old[ix],selected,axis=1)
    require(np.isfinite(output).all(),'nonfinite matrix')
    return output
