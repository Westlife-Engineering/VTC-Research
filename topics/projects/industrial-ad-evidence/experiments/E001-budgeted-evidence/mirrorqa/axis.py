"""MH00. Literal answer reflection and geometry agreement. No image or model scores."""
from collections import Counter
import re
import numpy as np
from common import save
from scorecard import parents,read,table
from multitask.release import SOURCES
from mirrorqa.inventory import rows

X={'left':'right','right':'left'}
Y={'top':'bottom','bottom':'top','upper':'lower','lower':'upper'}
SWAP={'X':X,'Y':Y,'XY':{**X,**Y}}
# Panel-specific audit of the original wording, before any geometric or model result.
FRAME={0,3,4,7,8,9,13,14,17,22,36,40,42,45,48,53,58,74,75,79,86,89,91,92,94,109,110,115,120,129}
LAYOUT={52,72,84,93,95} # Relative row or one of several objects.
RELATIVE={2,12,38,39,54,80,85,114} # Local part coordinates may not match whole-frame coordinates.
ANATOMY={20,49,77,81,108,121,124,125,127,131} # Top or bottom could name a physical part.

def norm(t):
    return ' '.join(re.findall('[a-z]+',t.lower()))
def swap(t,axis):
    return ' '.join(SWAP[axis].get(w,w) for w in t.split())
def direction(s,axis):
    directions=[(-1 if w in ('left','top','upper') else 1) for w in s.split() if w in SWAP[axis]]
    return directions[0] if len(directions)==1 else 0
def band(z):
    return np.where(z<1/3,-1,np.where(z>2/3,1,0))
def menu(r,axis):
    answers=[norm(v) for v in r['options']]
    assert len(answers)==len(set(answers))==4
    mapping=[]
    for c in answers:
        t=swap(c,axis)
        assert swap(t,axis)==c
        mapping.append(answers.index(t) if t in answers else -1)
    assert all(v==-1 or mapping[v]==j for j,v in enumerate(mapping))
    return answers,mapping

def audit(r,axis):
    i=r['index']; correct=r['answer']
    a,m=menu(r,axis)
    gold=a[correct]
    frame=('frame' if i in FRAME else 'layout' if i in LAYOUT else 'relative' if i in RELATIVE
           else 'part' if i in ANATOMY else 'unresolved')
    dx,dy=(direction(gold,k) for k in ('X','Y'))
    composite=any(t in gold.split() for t in ('and','both','throughout','all'))
    signed=[(k,v) for k,v in zip('XY',(dx,dy)) if k in axis and v]
    directional=bool(signed) and not composite
    alt=m[correct]
    match=directional and alt>=0 and alt!=correct
    closed=min(m)>=0
    b=np.array(r['rects'])
    lo=b[:,:2]; hi=b[:,2:]
    c=(lo+hi)/2
    wh=hi-lo
    union=(lo.min(0)+hi.max(0))/2
    margin=np.ones(len(b))
    edge=np.ones(len(b))
    thirds=True
    mapped=True
    for k,v in signed:
        u='XY'.index(k)
        margin=np.minimum(margin,(c[:,u]-.5)*v)
        edge=np.minimum(edge,((lo if v==1 else hi)[:,u]-.5)*v)
        thirds&=bool(np.all(band(c[:,u])==v))
        mapped&=bool((union[u]-.5)*v>0)
        if match:
            assert direction(a[alt],k)==-v
            np.testing.assert_allclose(((1-c[:,u])-.5)*(-v),(c[:,u]-.5)*v,atol=1e-14)
    # Also check unchanged axes when a direction or center is explicitly mentioned.
    plane=True; full_thirds=True
    for u,v in enumerate([dx,dy]):
        if v:
            plane&=bool(np.all((c[:,u]-.5)*v>0))
            full_thirds&=bool(np.all(band(c[:,u])==v))
        elif 'center' in gold.split():
            full_thirds&=bool(np.all(band(c[:,u])==0))
    ok=match and min(margin)>0
    core=ok and min(margin)>=.05-1e-12 and frame in ('frame','layout')
    return dict(index=i,source=r['source'],axis=axis,kind=frame,boxes=len(b),answer=correct,alt=alt,
         dx=dx,dy=dy,directional=int(directional),word_pair=int(match),closed=int(closed),agree=int(ok),
         min_margin=min(margin) if directional else '',edge_margin=min(edge) if directional else '',
         union=int(match and mapped),same_half=int(match and plane),thirds=int(match and thirds),
         all_thirds=int(match and full_thirds),core=int(core),frame_core=int(core and frame=='frame'),
         clean=int(core and plane and min(edge)>=0),primary=int(core and plane),
         full_menu=int(core and plane and closed),single=int(core and plane and len(b)==1),
         grid=int(core and full_thirds),cx=union[0],cy=union[1],wmax=wh[:,0].max(),hmax=wh[:,1].max(),
         direction_order=''.join('ABCD'[v] if v>=0 else '-' for v in m))

def main():
    src=read(parents()[2],'questions.json')
    assert src==list(rows())
    allv=[audit(r,k) for r in src for k in SWAP]
    table('diagnostics.csv',allv)
    table('candidates.csv',[r for r in allv if r['word_pair']])
    out=[]
    for mode in ['X','Y','XY','either','any']:
        pool=[r for r in allv if r['axis']==mode or mode=='any' or (mode=='either' and r['axis'] in ('X','Y'))]
        for part in ['all',*SOURCES,*('frame','layout','relative','part','unresolved')]:
            s=[r for r in pool if part in ('all',r['source'],r['kind'])]
            if not s:continue
            out.append(dict(axis=mode,part=part,n=len(set(r['index'] for r in s)),
                     **{k:len(set(r['index'] for r in s if r[k])) for k in ('directional','word_pair','agree','union','same_half',
                         'thirds','all_thirds','core','frame_core','primary','clean','single','grid','full_menu')}))
    table('counts.csv',out)
    eligible=[r for r in allv if r['primary'] and r['axis']!='XY']
    save('summary.json',dict(inputs=parents(),n=len(src),primary=len(eligible),
                       indices=sorted(set(r['index'] for r in eligible)),axes=Counter(r['axis'] for r in eligible)))
if __name__=='__main__':main()
