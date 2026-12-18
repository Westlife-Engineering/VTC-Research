"""P63. Reconstruct every measured gate pair from the independent per-library score maps."""
from argparse import ArgumentParser
from itertools import product
import os
from pathlib import Path
import numpy as np

import sg_run as run
from sg_run import s,require,hashfile,load,DS,digest,ROOT,HERE,run_dir
import paired_panels as pp

OUT=HERE/'results'
RECT=(('A','A'),('A','B'),('B','A'),('B','B'),('all','all'),('center','center'))
PANELS=('primary','public')


def contract(block,lo,hi):
    lm,hm=block['low_map'],block['high_map']
    r,c=np.unique(lm[lo]),np.unique(hm[hi])
    ij=np.ix_(r,c)
    packed=block['bits'][ij]
    joined=np.bitwise_and.reduce(packed.reshape(-1,2,250),axis=0)
    # The nonempty Cartesian image is exactly the product of the two projected sets.
    y=block['main'][np.ix_(lm[lo],hm[hi])]
    require(np.array_equal(y[:,:,6:].min((0,1)),block['main'][ij][:,:,6:].min((0,1))),
            'compressed and expanded extrema disagree')
    return joined,y[:,:,4:].astype(np.int16),len(r)*len(c)


def read():
    s.lk_index.install()
    stamp=run.check()
    data={}
    refs=[]
    axis=None
    for d in DS:
        for g,(signal,t) in enumerate(s.CONTEXTS):
            for mode in s.modes(d):
                rec,b=run.read(d,g,stamp,mode)
                if axis is None:axis=b['axis']
                require(np.array_equal(axis,b['axis']) and
                        np.array_equal(b['state_ids'],np.arange(5394,6360)),'complete signed P58 axes')
                m=b['main']
                bits=b['bits']
                require(np.array_equal(pp.POPCOUNT[bits].sum(3),m[:,:,6:])
                        and (m[:,:,4]>=m[:,:,5]).all() and np.all((bits[:,:,1]&bits[:,:,0])==bits[:,:,1]),
                        'paired subset')
                if mode!='none':
                    require(rec['witnesses']==data[d,g,'none'][0]['witnesses'],'restore identity')
                else:
                    if d!=DS[0]:
                        require(np.array_equal(data[DS[0],g,mode][1]['p58_position'],b['p58_position']),'same witnesses')
                    for k,line,z in zip(s.KINDS,s.p58_lines(g),b['p58_position'],strict=True):
                        refs.append(dict(dataset=d,signal=signal,t=t,kind=k,line=line,states=len(z),
                                         paired=int((z>=0).sum()),unavailable=int((z<0).sum())))
                data[d,g,mode]=rec,b
    return stamp,axis,refs,data


def panels(axis,data):
    scopes=[(0,),(1,),(0,1)]
    idx={k:s.window_indices(axis,w)for k,w in s.WINDOWS.items()}
    for low,high in RECT:
        lo,hi=idx[low],idx[high]
        label=low+high if len(low)==1 else low
        pieces={k:contract(v[1],lo,hi)for k,v in data.items()}
        for mode in s.MODES:
            for scope in scopes:
                out=dict(rect=label,restore=mode,signal='+'.join(s.CONTEXTS[g][0] for g in scope),
                         low_first=int(lo[0]),low_last=int(lo[-1]),high_first=int(hi[0]),high_last=int(hi[-1]),
                         per_context=len(lo)*len(hi),positions=len(lo)*len(hi)*len(scope))
                eligible=np.ones((len(scope),len(lo),len(hi),2),bool)
                rate=np.full(eligible.shape,2000,np.int16)
                for d in DS:
                    seq=[pieces[d,g,mode if d==s.lk.M else 'none']for g in scope]
                    bits=np.bitwise_and.reduce([x[0]for x in seq],axis=0)
                    m=np.stack([x[1]for x in seq])
                    eligible&=m[:,:,:,:2].astype(bool)
                    rate=np.minimum(rate,m[:,:,:,2:])
                    out[d+'_cells']=sum(x[2]for x in seq)
                    for j,p in enumerate(PANELS):
                        out[d+'_'+p]=int(pp.POPCOUNT[bits[j]].sum())
                        require(out[d+'_'+p]<=m[:,:,:,j+2].min(),'intersection exceeds a constituent')
                for j,p in enumerate(PANELS):
                    ok=eligible[:,:,:,j]
                    v=rate[:,:,:,j]
                    yield dict(out,panel=p,observed=int(ok.sum()),over=int((v>1000).sum()),
                               observed_over=int(((v>1000)&ok).sum()),lowest=int(v.min()),highest=int(v.max()),
                               intersection=min(out[d+'_'+p]for d in DS))


def publish(verify):
    stamp,axis,refs,data=read()
    src=dict(protocol=stamp,program=hashfile(Path(__file__)),adapter=hashfile(HERE/'sg_dispatch.py'),
             **{d:hashfile(run_dir(run.tag(d))/'accepted.json') for d in DS})
    files={}
    v=list(panels(axis,data))
    require(len(v)==len(RECT)*len(s.MODES)*3*2,'P63 table coverage')
    conclusions=[]
    for mode in s.MODES:
        for p in PANELS:
            q={r['rect']:r['intersection']for r in v if r['restore']==mode and r['panel']==p
               and '+' in r['signal']}
            ref=max(q[k]for k in ('AA','BB','BA'))
            conclusions.append(dict(panel=p,restore=mode,**q,difference=q['AB']-ref,
                                    supports=int(q['AB']>max(1000,ref))))
    pp.public(OUT,'rectangles',v,verify,files)
    pp.public(OUT,'criterion',conclusions,verify,files)
    pp.public(OUT,'overlap',refs,verify,files)
    pp.public(OUT,'axis',(dict(offset=i,p58=i+5394,closed=x) for i,x in enumerate(axis)),verify,files)
    doc=dict(source=src,tables=files)
    s.draw.fixed(ROOT/'summary.json',dict(report=doc,stamp=digest(doc)),verify)
    print('accepted P63 report',verify,digest(doc),conclusions)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    publish(args.verify)
