"""P58 linked and separate concentration thresholds on the signed FP64 axis."""
from argparse import ArgumentParser
from pathlib import Path
import itertools
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'operations'))
import expanded_actions as ea
import action_inventory as inv
import action_statics as st
import action_slices as join
import paired_panels as pp
from common6 import hashfile,require

STAGE='P58'
ea.CROSSINGS[STAGE]=(HERE.name,'lk')
ea.install()


def coordinates(study,i):
    hit=inv.Study.name(study,i)
    row=study.labels[hit['line']]
    return dict(**hit,**{k:row[k]for k in ('signal','t','up_id','kind')})


def pairs(study):
    for base in range(0,study.l,6):
        for i,j in itertools.combinations(range(base,base+6),2):
            a=study.by_line.get(i,study.pop.pos[:0])
            b=study.by_line.get(j,study.pop.pos[:0])
            left,right=inv.matched(study.key[a],study.key[b])
            yield i,j,a,b,a[left],b[right]


class Study(ea.Expanded):
    def __init__(self):
        super().__init__(STAGE)
        self.sources['report']=hashfile(Path(__file__))

    name=coordinates

    def line_changes(self):
        p=self.pop
        for i,j,a,b,x,y in pairs(self):
            yield dict(left=i,right=j,states=self.s,left_only=len(a)-len(x),
                       right_only=len(b)-len(y),both=len(x),**inv.paired_difference(x,y,p,self.metric))


class View(join.View):
    def __init__(self):
        super().__init__(STAGE)
        self.src.update(linked=hashfile(Path(__file__)),slices=hashfile(Path(join.__file__)))
        self.study.name=coordinates.__get__(self.study)
        # In every setting the first three variants must agree at the central gate.
        p=self.pop
        c=int(np.searchsorted(self.study.axes[0],self.u.CENTER))
        pos=np.full(self.study.l,-1,np.int32)
        same=p.state==c
        pos[p.line[same]]=p.pos[same]
        for start in range(0,self.study.l,6):
            rows=pos[start:start+3]
            require((rows<0).all()or((rows>=0).all()and len(np.unique(p.shared[rows]))==1),
                    'linked and unilateral axes share the central point')
            idx=(start+np.arange(3))*self.study.s+c
            row=self.study.rows[0]
            idx=np.searchsorted(row['change'],idx,side='right')-1
            for field in ('conditions','decisions'):
                require(len(np.unique(row[field][idx]))==1,'center status')

    def groups(self):
        yield from super().groups()
        for name in ('signal','up_id','kind'):
            v=[r[name]for r in self.study.labels]
            vals=np.asarray(v)[self.pop.line]
            for label in dict.fromkeys(v):
                yield dict(scope='deployable',family=name,value=label,**self.summary(self.pop.pos[vals==label]))

    def probes(self):
        for preset,lo,hi in [('center',self.u.CENTER,self.u.CENTER),('narrow',.435,.44),
                             ('middle',.43,.45),('wide',.4,.47)]:
            yield from self.probe(preset,self.u.RISK,[0],lo,hi)

    def join_masks(self):
        for i,j,a,b,x,y in pairs(self.study):
            out=dict(left=i,right=j,both=len(x),left_only=len(a)-len(x),right_only=len(b)-len(y))
            for label,win,w in [('primary',self.pop.weak>1000,self.pop.weak),('public',self.strict,self.weak)]:
                out[label+'_left']=int(win[a].sum())
                out[label+'_right']=int(win[b].sum())
                out[label+'_shared_over']=int((win[x]&win[y]).sum())
                out[label+'_up']=int((w[y]>w[x]).sum())
                out[label+'_down']=int((w[y]<w[x]).sum())
                out[label+'_median']=float(np.median(w[y].astype(np.int32)-w[x]))if len(x)else ''
            yield out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('command',choices=('primary','common','summary'))
    p.add_argument('dataset',nargs='?',choices=pp.DS)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=a.workers<=8,'CPU only')
    if a.command=='primary':Study().export(a.verify)
    elif a.command=='common':st.run(STAGE,a.dataset,a.verify,a.workers)
    else:View().export(a.verify)
