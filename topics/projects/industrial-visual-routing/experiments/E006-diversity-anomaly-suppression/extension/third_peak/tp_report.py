"""P62. Match b=0 to every third-cell perturbation at fixed a,g,mask set and upper policy."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'operations'))
from common6 import hashfile, require
import policy_report as report
import policy_windows as windows
import paired_panels as pp

STAGE='P62'
report.STUDIES[STAGE]=('third_peak','tp')
windows.CUTS[STAGE]=(0,1,2)


class Study(report.Study):
    def __init__(self):
        super().__init__(STAGE)
        self.sources.update(report62=hashfile(Path(__file__)),dispatch=hashfile(HERE/'tp_dispatch.py'))


class Compare(report.Comparison):
    def __init__(self):
        super().__init__(STAGE)
        self.src['report62']=hashfile(Path(__file__))

    def groups(self):
        yield from super().groups()
        data=np.array([self.u.DESIGN[z]for z in self.u.RISK],float)
        require(data.shape==(225,3),'risk order')
        for key,ax in zip(('a','b','g'),data.T,strict=True):
            for v in np.unique(ax):
                j=self.pop.pos[ax[self.risk]==v]
                yield dict(scope='deployable',family=key,value=float(v),**self.summary(j))

    def probes(self):
        for risk in self.u.RISK:
            for lo,hi in ((1.24,1.30),(1.255,1.26)):
                yield from self.probe('common_t',(risk,),[0,1,2],lo,hi)

    def join_masks(self):
        p=self.pop
        by={v:i for i,v in enumerate(self.u.DESIGN[z]for z in self.u.RISK)}
        keep={(int(k),int(h)):ids for k,x in pp.groups(self.risk)
              for h,y in pp.groups(p.line[x]) for ids in (x[y],)}
        for i,z in enumerate(self.u.RISK):
            a,b,g=self.u.DESIGN[z]
            k=by[a,0.,g]
            for line in self.u.LINES:
                rec=dict(a=a,b=b,g=g,risk=z,parent=self.u.RISK[k],line=line)
                for label,j in (('parent',k),('new',i)):
                    ids=keep.get((j,line),p.pos[:0])
                    rec.update({label+'_'+name:v for name,v in self.summary(ids).items()})
                yield rec


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('command',choices=('primary','common','summary','breadth'))
    p.add_argument('dataset',nargs='?',choices=pp.DS)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=a.workers<=8,'CPU only')
    with report.source(STAGE):
        if a.command=='primary':Study().export(a.verify)
        elif a.command=='common':report.static.run(STAGE,a.dataset,a.verify,a.workers)
        elif a.command=='summary':Compare().export(a.verify)
        else:windows.run(STAGE,a.verify)
