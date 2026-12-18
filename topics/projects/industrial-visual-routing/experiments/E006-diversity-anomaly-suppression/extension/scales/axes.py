"""The measured parameter levels; no interpolation of unobserved Qwen answers."""
from collections import defaultdict
from itertools import permutations,product
from pathlib import Path
import sys
import numpy as np

from common6 import ALL, HERE, R, csv_rows, require
DIR=Path(__file__).resolve().parent
RUN=R/'extension/scales'
OUT=DIR/'results'
for sub in (DIR.parent,DIR.parent/'conditional'):
    sys.path.insert(0,str(sub))
import design as ext

# The endpoints 0 of D2/A3 and 1 of A1 are mathematical controls, not extra measurements.
# q=192 has the same selected set as AN, but only its last-step readout may be borrowed.
AXES={}
KINDS={}
PART={}
PROVENANCE={}
WITNESS={}


def define(name,component,kind,levels,*,reference=None):
    require(name not in AXES and len(levels)>=2 and len(levels)==len(set(levels.values())) and
            set(levels.values())<=set(ext.COMBINED),'unknown or repeated level')
    AXES[name]=dict(sorted(levels.items())) if kind!='category' else levels
    PART[name]=component
    KINDS[name]=kind
    if reference is not None:
        WITNESS[name]=reference


def selected(source,parameter=None):
    return {float(r['value']):r['id'] for r in csv_rows(HERE/'matrix.csv')
            if r['family']==source and (parameter is None or r['parameter']==parameter)}


def added(axis):
    return {float(value):arm for arm,(kind,value) in ext.AXES.items() if kind==axis}


def merge(*groups):
    q={}
    for levels in groups:
        require(not (set(q)&set(levels)),'duplicate level')
        q.update(levels)
    return q


K=merge(selected('D1'),added('K'))
D1='D1_neighbors_10'
D2='D2_slope_1p5'
MID='A2_block_16'
CELL=ext.CELLS
define('D1_k','D','integer',K)
define('D1_distinct','D','integer',added('I'))
define('D1_scale','D','continuous',merge({0:'ST',1:D1},added('T')))
define('D2_slope','D','continuous',merge({0:'ST'},selected('D2'),added('W')))
define('D3_quota','D','integer',merge(selected('D3'),{192:'AN'}))
define('A1_k','A','integer',merge({1:'ST'},selected('A1')))
define('A2_layer','A','layer',selected('A2'))
define('A3_weight','A','continuous',merge({0:'ST',1:MID},selected('A3'),added('M')))
define('A4_rank','A','integer',selected('A4'))
define('A5_window','A','odd',selected('A5'))
define('AP_mix','A','continuous',merge({0:'AN16',.5:'AP192'},added('P')))
define('lambda','lambda','continuous',{s['lam']:s['arm'] for s in ext.ALL_ROWS if
        s['d']==s['a']=='base' and s['b']=='off' and s['c']=='base'})
define('beta_fixed','beta','continuous',merge({0:'ST',1:'DY'},selected('B_fixed')))
define('beta_linear','beta','continuous',merge({0:'ST'},selected('B_progress','linear_max'),added('L')))
define('beta_power','beta','continuous',merge({1:'B4'},selected('B_progress','power_mean025')))
define('beta_count','beta','integer',selected('B_local'))
for b in ('fixed','linear'):
    define('C_'+b,'C','category',{s['c']:s['arm'] for s in ext.ALL_ROWS if
            s['d']==s['a']=='base' and s['b']==b and s['lam']==4 and s['strength']==ext.S[b]})

PRIMARY=tuple(AXES)
# Curves with other terms fixed provide a direct measure of sensitivity to context.
for d,a,(b,c) in product(('base','res'),('base','mid','ap'),ext.STATES):
    key=f'lambda_{d}_{a}_{b}_{c}'
    define(key,'lambda','continuous',{v:CELL[d,a,v,b,c] for v in (2,4,8)},
           reference='lambda')
for d,lam,(b,c) in product(('base','res'),(2,4,8),ext.STATES):
    define(f'A_{d}_{lam}_{b}_{c}','A','category',
           {a:CELL[d,a,lam,b,c] for a in ('base','mid','ap')},reference='A')
for a,lam,(b,c) in product(('base','mid','ap'),(2,4,8),ext.STATES):
    define(f'D_{a}_{lam}_{b}_{c}','D','category',
           {d:CELL[d,a,lam,b,c] for d in ('base','res')},reference='D')
for d,a,lam,c in product(('base','res'),('base','mid','ap'),(2,4,8),('base','rank')):
    define(f'beta_{d}_{a}_{lam}_{c}','beta','category',
           {'off':CELL[d,a,lam,'off','base'],**{b:CELL[d,a,lam,b,c] for b in ('fixed','linear')}},
           reference='beta')
for d,a,lam,b in product(('base','res'),('base','mid','ap'),(2,4,8),('fixed','linear')):
    define(f'C_{d}_{a}_{lam}_{b}','C','category',
           {c:CELL[d,a,lam,b,c] for c in ('base','rank')},reference='C')
for k,(name,opts) in enumerate(AXES.items()):
    for v,a in opts.items():
        if name=='D3_quota' and v==192:
            PROVENANCE[name,v]='set_alias'
        elif name in PRIMARY and a in ('ST','DY','V','AN16','AP192',D1,MID,'B4'):
            PROVENANCE[name,v]='shared'
        else:
            PROVENANCE[name,v]='measured'


def levels():
    return [dict(axis=name,component=PART[name],domain=KINDS[name],background=WITNESS.get(name,''),
            primary=int(name in PRIMARY),index=i,value=v,arm=a,
            source=PROVENANCE[name,v]) for name,opts in AXES.items() for i,(v,a) in enumerate(opts.items())]


GATES=('risk','spread')
SWITCHES={}
ALIASES=[]
IDENTITY={}
for name in PRIMARY:
    for low,high in permutations(AXES[name],2):
        a,b=AXES[name][low],AXES[name][high]
        for gate in GATES:
            token=(gate,a,b)
            if token not in IDENTITY:
                label=f'SC{len(IDENTITY)+1:04}'
                IDENTITY[token]=label
                SWITCHES[label]=dict(arm=label,gate=gate,low_arm=a,high_arm=b,axis=name,
                          component=PART[name],low_value=low,high_value=high)
            ALIASES.append(dict(arm=IDENTITY[token],axis=name,component=PART[name],gate=gate,
                              low_value=low,high_value=high,low_arm=a,high_arm=b))
PATHS=tuple(SWITCHES)
ARMS=ext.COMBINED+PATHS
require(AXES['C_fixed']['base']=='B1' and AXES['C_linear']['base']=='B_progress_linear_max_0p2'
        and len(AXES)==195 and len(PATHS)==2356 and len(ARMS)==2575,'incomplete scale inventory')
LO=np.asarray([ext.COMBINED.index(v['low_arm']) for v in SWITCHES.values()],dtype=np.int16)
HI=np.asarray([ext.COMBINED.index(v['high_arm']) for v in SWITCHES.values()],dtype=np.int16)
TRIGGER=np.asarray([GATES.index(v['gate']) for v in SWITCHES.values()],dtype=np.int16)


def inventory():
    return dict(arms=list(ARMS),parameters=levels(),rules=list(SWITCHES.values()),aliases=ALIASES,
                gates=list(GATES),primary=list(PRIMARY))


def decisions(gates):
    require(gates.ndim==2 and gates.shape[1]==len(GATES) and np.isin(gates,[0,1]).all(),
            'unexpected gate shape')
    return np.where(gates[:,TRIGGER],HI,LO)


def gather(values,ids):
    require(values.ndim==2 and values.shape[1]==len(ext.COMBINED)
            and ids.shape==(len(values),len(PATHS)) and ids.dtype.kind in 'iu'
            and ((ids==HI)|(ids==LO)).all() and np.isfinite(values).all(),'invalid score inputs')
    return np.column_stack((values,np.take_along_axis(values,ids,axis=1)))
