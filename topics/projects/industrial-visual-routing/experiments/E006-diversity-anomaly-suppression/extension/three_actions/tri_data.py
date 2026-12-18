"""P29. Freeze all three-arm candidates before looking at their reassignments."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'concentration'))
import cp_reduce as cp
import cp_probe
from cp_run import (cc,cd,cm,DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,install,keyset,hashfile,
     load,digest,checked_csv,csv_rows,TOL,REF,scan,run_dir,allocate,AUTH,END,rd,parent,GATES,NAMES)
from design import ALL_ROWS
from common6 import cohort
from rp_summary import PANEL as ORIGINAL

ROOT=R/'extension/three_actions'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
TAG='three-actions'
CODES=('CP30','CP31','CP42','CP15','CP34','CP35','CP36','CP47','CP48')
KEYS=tuple((i,cm.NAMES.index(k)) for k in CODES for i in range(len(NAMES)))
CHOICES=tuple(hf.ARMS)
STRUCT={v['arm']:v for v in ALL_ROWS if v.get('d')}
FULL=cd.OUT/'panorama/directions.csv'
PRESET=hf.NUM[cd.PROBE]
LABEL=('concentrated','diffuse')
BATCH=72


def catalog():
    rows=csv_rows(FULL)
    anchors=sorted({int(r['index'])for r in rows if int(r['spare_iso_omit_counts'])})
    require(len(anchors)==44 and PRESET not in anchors,'P28 directions')
    return anchors+[PRESET]


def simple():
    grid=hf.g.COORD
    result=[]
    for family,skip in (('lambda',(2,)),('A',(1,)),('beta_C',(3,4))):
        sets=defaultdict(list)
        for name,point in grid.items():
            sets[tuple(x for j,x in enumerate(point)if j not in skip)].append(name)
        for points in sets.values():
            require(len(points)==(5 if family=='beta_C' else 3),'factor support')
            for cand in combinations(points,3):
                result.append((family,cand))
    for a in ('base','mid','ap','fusion','late'):
        choices=[r['arm']for r in ALL_ROWS if r.get('a')==a and r.get('lam')==4 and r.get('b')=='off'
                   and r.get('d')in ('base','res','weighted')and r['arm']in CHOICES]
        require(len(set(choices))==3 and len(set(STRUCT[r]['d']for r in choices))==3,'matched D')
        result.append(('D',tuple(choices)))
    require(Counter(k for k,_ in result)==dict(A=30,D=5,beta_C=180,**{'lambda':30}),'families')
    return result


def inventory():
    triples={}
    for a in catalog():
        low,up=hf.PAIRS[a]
        for mid in CHOICES:
            triples[low,up,mid]=['main']
    # Report a pure triple even if a main permutation also instantiates it.
    seen=defaultdict(set)
    for fam,members in simple():
        for low in members:
            u,b=sorted((k for k in members if k!=low),key=CHOICES.index)
            triples.setdefault((low,u,b),[]).append(fam)
            seen[low,u].add(fam)
    for (low,u),fams in seen.items():
        for b in (low,u):
            triples.setdefault((low,u,b),[]).extend('control_'+fam for fam in sorted(fams))
    return tuple(triples),triples


TRIPLES,LABELS=inventory()
COUNT=len(TRIPLES)
JOBS=list(KEYS)
CHUNKS=tuple((a,min(COUNT,a+BATCH))for a in range(0,COUNT,BATCH))
IDS=np.array([[CHOICES.index(a)for a in t]for t in TRIPLES],np.int32)
NUM={t:i for i,t in enumerate(TRIPLES)}
FIRST=np.array([NUM[l,u,l]for l,u,b in TRIPLES])
SAME=np.array([NUM[l,u,u]for l,u,b in TRIPLES])
INDEX=tuple(cd.PAIRS.index((l,u)) if (l,u)in cd.PAIRS else -1 for l,u,b in TRIPLES)
require(len(NUM)==len(TRIPLES)==len(FIRST)==len(SAME),'column identity')


def keyname(i,j):
    return NAMES[i]+'-'+cm.NAMES[j]


def roster():
    rows=[]
    simple_pairs={tuple(sorted(v)):k for k,v in simple()}
    for i,(l,u,b) in enumerate(TRIPLES):
        active=[k for k in (l,u,b) if k in REF]
        old=hf.NUM[l,u]
        labels=LABELS[l,u,b]
        swap=NUM.get((l,b,u),'')
        state='L'if b==l else 'U'if b==u else 'other'
        coord=lambda name: tuple(STRUCT[name][k] for k in ('d','a','lam','b','c'))
        known=all(name in STRUCT for name in (l,u,b))
        varying='+'.join(k for k,vals in zip(('D','A','lambda','beta','C'),zip(
                *map(coord,(l,u,b))),strict=True)if len(set(vals))>1)if known else ''
        rows.append(dict(row=i,trial=f'TR{i+1:05d}',low=l,upper=u,other=b,
              anchor=f'HF{old+1:05d}',family='+'.join(labels),main=int('main'in labels),
              shared=INDEX[i],B=state,W2=int(FIRST[i]),G=int(SAME[i]),swap=swap,
              control=' '.join(dict.fromkeys(active)),low_group=hf.family(l),upper_group=hf.family(u),
              other_group=hf.family(b),factor=simple_pairs.get(tuple(sorted((l,u,b))),''),
              grid=int(known),varying=varying))
    return rows


def axes_table():
    m={r['key']:r for r in csv_rows(cd.OUT/'inventory.csv')}
    entries=[]
    for i,j in KEYS:
        row=m[keyname(i,j)]
        entries.append(dict(**{k:v for k,v in row.items() if k!='states'},states=int(row['axis'])*COUNT*2))
    require(len(entries)==117 and sum(int(v['axis'])for v in entries)==568843,'axes')
    return entries


def inputs(stamp):
    previous=cp.check(cp.cr.check())
    folder=run_dir(cd.TAG)
    meta=load(folder/'inputs.json')
    require(previous['inputs']==hashfile(folder/'inputs.json')and
            meta['indicators']==hashfile(folder/'inputs.npz')and
            all(hashfile(cd.OUT/(k+'.csv'))==v['sha256']for k,v in meta['tables'].items()),'P28 inputs')
    bags={}
    with np.load(folder/'inputs.npz',allow_pickle=False)as evidence:
        for ph,d in cp.masks.ORDER:
            require(meta['order'][ph+'-'+d]==keyset(cohort(d,ph)[1]),'sample order')
            bags[ph,d]={k:evidence[ph+'-'+d+'-'+k]for k in ('trigger','values')}
    x,_,m,static,reference,_,_,exact=hf.evidence()
    for d in DS:
        require(m[d]['columns'][:len(CHOICES)]==list(CHOICES),'score order')
    cp_probe.validate(x,bags)
    return stamp,previous,bags,x,static,reference,exact


def layout(a,b):
    # Include one W2 line per distinct L/U in the block for exact dominance checks.
    base=list(range(a,b))
    extra=list(dict.fromkeys(int(j)for j in FIRST[a:b]if not a<=j<b))
    slots=base+extra
    loc={v:i for i,v in enumerate(slots)}
    other=np.array([loc[x] for x in FIRST[a:b]],np.int32)
    labels={}
    left,right=[],[]
    for ix in slots:
        l,u,v=IDS[ix]
        left.append(labels.setdefault((l,v),len(labels)))
        right.append(labels.setdefault((l,u),len(labels)))
    require(len(labels)<=len(scan.STATIC),'sweep block capacity')
    lo=np.asarray(left+right,np.int32)
    hi=np.asarray(right+left,np.int32)
    q=len(slots)
    own=np.r_[np.arange(b-a),np.arange(q,q+b-a)]
    w2=np.r_[other,q+other]
    require(np.array_equal(hi[:q],lo[q:])and np.array_equal(hi[q:],lo[:q]),'directions')
    return np.array(list(labels),np.int32),lo,hi,own,w2


def transform(view,coords,pairs):
    lo,up=pairs.T
    out={}
    for d in DS:
        data={}
        for cat,(h,k,y,c,t,_,a,b)in view[d].items():
            def use(x,gate):
                return np.where(gate[:,None],x[:,up],x[:,lo])
            data[cat]=(coords['cal',d][a],coords['test',d][b],y,use(c,h),use(t,k),None,a,b)
        out[d]=data
    return out
