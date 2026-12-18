"""P32. At each majority location replace B, leaving the gate and the other actions fixed."""
from argparse import ArgumentParser
from pathlib import Path
import sys, os
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'operations'))
import axis_summary as summary
from axis_summary import require, hashfile, pp, DS

LAYERS=('raw','all12','spare_iso_omit','drop_fp','drop_both')


def compute(t,ex,pop,registry,verify):
    _,manifest=ex.check()
    axes,lines=summary.factors('P32',t)
    hits=np.flatnonzero(pop.weak>1000)
    which=pop.axis[hits].astype(int)
    ln=pop.line[hits].astype(int)
    st=pop.state[hits].astype(int)
    choice=np.arange(len(t.BKG))
    target=ln[:,None]//16*16+2*choice+ln[:,None]%2
    def pack(a,l,s):
        return (a.astype('i8')*800+l)*16400+s
    key=pack(pop.axis,pop.line,pop.state)
    lookup=pack(which[:,None],target,st[:,None])
    candidate=np.searchsorted(key,lookup)
    present=(candidate<pop.n)&(key[np.minimum(candidate,pop.n-1)]==lookup)
    flags=np.zeros((*target.shape,len(LAYERS)),bool)
    for a in np.unique(which):
        data=ex.read(t.NAMES[a],manifest,['segments'])
        rows=which==a
        v=target[rows]*16400+st[rows,None]
        for j,k in enumerate(LAYERS):
            flags[rows,:,j]=ex.contains(data['segments'],16400,t.PANEL.index(k),v)
    require(np.array_equal(present,flags[:,:,2]),'all matched complete positions')
    own=ln%16//2
    require(np.array_equal(candidate[np.arange(len(hits)),own],hits)
            and np.all(present[np.arange(len(hits)),own]),'own matched ordering')
    weak=np.full(target.shape,-1,dtype=int)
    weak[present]=pop.weak[candidate[present]]
    rows=[]
    pairs=[]
    for i,p in enumerate(hits):
        act=lines[ln[i]]
        for b,alias in enumerate(t.BKG):
            j=candidate[i,b]
            x=lines[target[i,b]]
            require(x['other']==alias and all(act[k]==x[k]for k in ('side','low','upper')),'matched B change')
            y=dict(source=p,axis=axes[which[i]]['axis'],state=st[i],line=ln[i],type=act['type'],
                   B=act['other'],source_min=pop.weak[p],replace=alias,target_line=target[i,b],
                   **dict(zip(LAYERS,map(int,flags[i,b]),strict=True)))
            y.update(position=int(j)if present[i,b]else '',target_min=weak[i,b]if present[i,b]else '')
            for di,d in enumerate(DS):
                y[d]=pop.rates[j,di] if present[i,b]else ''
            pairs.append(y)
    for group in (['all','suppression','A5_side_3']+list(map(str,np.unique(ln)))):
        idx=np.arange(len(hits))if group=='all'else np.flatnonzero(
             ln==int(group)if group.isdigit()else np.array([lines[k]['type']==group for k in ln]))
        tags={'B=L':np.array([t.BKG.index(lines[i]['low'])for i in ln]),**{
              name:np.full(len(hits),j,int)for j,name in enumerate(t.BKG)}}
        for label,v in tags.items():
            sub=idx,v[idx]
            a=weak[sub]
            u=pop.weak[hits[idx]]
            rows.append(dict(group=group,B=label,n=len(idx),
                **dict(zip(LAYERS,flags[sub].sum(0),strict=True)),
                over_half=(a>1000).sum(),peak=a.max()if max(a)>=0 else '',
                higher=(a>u).sum(),tied=(a==u).sum(),
                lower_among_full=((a>=0)&(a<u)).sum(),not_full=(a<0).sum()))
    dest=t.OUT/'paired'
    pp.public(dest,'matched',rows,verify,registry)
    pp.public(dest,'replacements',pairs,verify,registry)
    print('signed',len(hits),len(pairs),len(rows),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU')
    t,ex,_,_=summary.ar.fold.binding('P32')
    t.install()
    import axis_draw as draw
    pop,_,source=summary.inputs('P32',t,ex,draw)
    registry={}
    compute(t,ex,pop,registry,args.verify)
    t.s.rs.fixed(t.ROOT/'matched.json',dict(script=hashfile(__file__),source=source,tables=registry),args.verify)
